import os
import sys
from pathlib import Path

# Allocate GPU memory as needed instead of grabbing 75% at startup. Windows apps share the GPU
# under WSL, so the up-front 4.5 GiB often isn't free, and JAX stalls retrying smaller sizes.
# Must be set before JAX creates its GPU client.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import wandb

wandb.init(mode="disabled")

# Make src/ and ../JaxMARL (for baselines/) importable regardless of the working directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "JaxMARL"))

import jax

# JaxMARL's transf_qmix.py still calls jax.tree_leaves, which current JAX has removed
if not hasattr(jax, "tree_leaves"):
    jax.tree_leaves = jax.tree.leaves

import jax.numpy as jnp
import numpy as np
from jaxmarl import make
from jaxmarl.environments.smax import map_name_to_scenario
from jaxmarl.wrappers.baselines import CTRolloutManager, SMAXLogWrapper
from jaxmarl.wrappers.transformers import TransformersCTRolloutManager

import replay_export
import run_dirs
from policy.policy import Policy
from policy.policy_config.policy_config import PolicyConfiguration
from simulation.simulation_config.simulation_config import SimulationConfiguration
from simulation.trainer import Trainer
from simulation.utils import demo_names, stack_demos
from teams.team import Ally, Enemy


class Simulation:
    """A battle on one SMAX map between the ally team and the enemy team.

    The settings come from three places: the simulation itself (SimulationConfiguration), each
    team (which side it plays and which policy controls it), and the policy hyperparameters
    (PolicyConfiguration, from the file for each team's ALG).

    The enemy is either the built-in heuristic (ALG=heuristic in .enemy_env; the jitted
    HeuristicEnemySMAX env) or a loaded policy (a trained network, or an FSM passed as
    enemy_fsm). A loaded enemy plays on the two-team SMAX env in a Python loop, which is fine for
    evaluating but not for training. The ally can likewise be an FSM (ally_fsm).

    run() trains the ally's policy and/or evaluates it, as SimulationConfiguration.TRAIN and
    EVALUATE say. Training is against the heuristic enemy only.
    """

    def __init__(
        self,
        sim_config: SimulationConfiguration | None = None,
        ally: Ally | None = None,
        enemy: Enemy | None = None,
        policy_config: PolicyConfiguration | None = None,
        enemy_policy_config: PolicyConfiguration | None = None,
        ally_fsm=None,
        enemy_fsm=None,
    ):
        self.sim_config = sim_config or SimulationConfiguration()
        self.ally = ally or Ally()
        self.enemy = enemy or Enemy()
        self.policy_config = policy_config or PolicyConfiguration.for_alg(self.ally.model_config.ALG)
        self.enemy_policy_config = enemy_policy_config
        self.ally_fsm = ally_fsm
        self.enemy_fsm = enemy_fsm
        self.trainer = Trainer(self)

    # -----------------------------------------------------------------------
    # Settings and environment
    # -----------------------------------------------------------------------

    def train_config(self) -> dict:
        """The ally policy's settings plus the simulation's, as JaxMARL's make_train reads them."""
        return self.policy_config.train_config(self.sim_config.model_dump())

    def enemy_train_config(self) -> dict:
        """The enemy policy's settings plus the simulation's (only for a trained-network enemy)."""
        if self.enemy_policy_config is None:
            self.enemy_policy_config = PolicyConfiguration.for_alg(self.enemy.model_config.ALG)
        return self.enemy_policy_config.train_config(self.sim_config.model_dump())

    def make_env(self):
        """The SMAX environment described by the simulation settings.

        With the heuristic enemy, ENV_NAME (HeuristicEnemySMAX), which hides the enemy team. With
        a loaded enemy, the two-team SMAX env, which exposes both teams; the heuristic-only
        ENV_KWARGS (attack_mode, enemy_shoots) are dropped there.
        """
        cfg = self.sim_config
        if not self.enemy.is_learned:
            return make(cfg.ENV_NAME, scenario=map_name_to_scenario(cfg.MAP_NAME), **cfg.ENV_KWARGS)
        kwargs = {k: v for k, v in cfg.ENV_KWARGS.items() if k not in ("attack_mode", "enemy_shoots")}
        return make("SMAX", scenario=map_name_to_scenario(cfg.MAP_NAME), **kwargs)

    def make_rollout_env(self, env):
        """Wrap env the way the ally's trainer did, so its policy sees the same observations as in training."""
        log_env = SMAXLogWrapper(env)
        alg = self.ally.model_config.ALG
        if alg == "ippo":
            # Raw SMAX observations
            return CTRolloutManager(log_env, batch_size=1, preprocess_obs=False)
        if alg == "transf_qmix":
            # One feature row per unit (allies, enemies, self)
            return TransformersCTRolloutManager(log_env, batch_size=1)
        # One-hot agent id appended; dead agents' observations zeroed
        return CTRolloutManager(log_env, batch_size=1)

    # -----------------------------------------------------------------------
    # Playing episodes
    # -----------------------------------------------------------------------

    def make_episode_runner(self, env, policy: Policy, enemy_policy: Policy | None = None):
        """Build a function that plays one episode of the ally's policy from a given PRNG key.

        Against the heuristic enemy (enemy_policy None), env is the HeuristicEnemySMAX env and
        the episode steps under jit. With an enemy_policy, env is the two-team SMAX env and both
        policies act in a Python loop.

        Returns:
            run_episode(rng, student=None, beta=1.0, record=None) -> (state_seq, won, ally_return, demos).
                demos holds one row per alive ally per step: "obs" (the observation the policy
                saw), "avail" (legal-action mask), "acts" (the policy's action), "hidden" (its
                recurrent state after this step), "agent" (which unit) and "step" (time step).

                For DAgger, pass student(obs_batch, avail_batch) -> actions (numpy in, numpy
                out): each unit then executes the policy's action with probability beta and the
                student's otherwise. "acts" is always the policy's action (the label), and the
                policy still runs every step so its hidden state follows the states visited.

                Pass record=[] to also get the episode as replay frames for the visualizer (see
                replay_export.py). A student with a "state" attribute (tree leaf / FSM state per
                unit) has it recorded.
        """
        if enemy_policy is not None:
            return self._make_two_team_runner(env, policy, enemy_policy)
        rollout_env = self.make_rollout_env(env)

        # Compile the per-step work once; the episode loop itself stays in Python
        reset = jax.jit(rollout_env.wrapped_reset)
        step = jax.jit(rollout_env.wrapped_step)
        avail_fn = jax.jit(env.get_avail_actions)
        final_step = jax.jit(lambda key, state, actions: env.step_env(key, state, actions)[1])

        def run_episode(rng, student=None, beta: float = 1.0, record: list | None = None):
            rng, key_reset = jax.random.split(rng)
            obs, log_state = reset(key_reset)
            policy.reset()
            done_batch = jnp.zeros((env.num_agents,), dtype=bool)

            state_seq = []
            demos = {"obs": [], "avail": [], "acts": [], "hidden": [], "agent": [], "step": []}
            ally_return = 0.0
            won = False
            for t in range(env.max_steps):
                rng, key_s, key_pi = jax.random.split(rng, 3)

                state = log_state.env_state
                avail = avail_fn(state)
                obs_batch = jnp.stack([obs[a] for a in env.agents])
                avail_batch = jnp.stack([avail[a] for a in env.agents])

                action = policy.act(obs_batch, done_batch, avail_batch, key_pi)

                # Record only agents still alive at this step; dead agents' actions are ignored by the env
                alive = ~np.asarray(done_batch)
                demos["obs"].append(np.asarray(obs_batch)[alive])
                demos["avail"].append(np.asarray(avail_batch)[alive])
                demos["acts"].append(np.asarray(action)[alive])
                # One hidden-state vector per agent, whatever the algorithm's carry layout
                hidden = np.zeros((env.num_agents, 0)) if policy.hstate is None else np.asarray(policy.hstate)
                demos["hidden"].append(hidden.reshape(env.num_agents, -1)[alive])
                demos["agent"].append(np.flatnonzero(alive).astype(np.int32))
                demos["step"].append(np.full(int(alive.sum()), t, dtype=np.int32))

                expert_action = np.asarray(action)
                if student is not None:
                    # DAgger: each agent follows the policy with probability beta, else the student
                    rng, key_mix = jax.random.split(rng)
                    use_expert = np.asarray(jax.random.uniform(key_mix, (env.num_agents,))) < beta
                    student_action = student(np.asarray(obs_batch), np.asarray(avail_batch))
                    action = np.where(use_expert, np.asarray(action), student_action)

                actions = {a: action[j] for j, a in enumerate(env.agents)}

                if record is not None:
                    student_state = getattr(student, "state", None)
                    record.append(replay_export.frame(
                        env, state.state, action, expert_action,
                        None if student_state is None else np.array(student_state),
                    ))

                state_seq.append((key_s, state, actions))
                obs, log_state, rewards, dones, _ = step(key_s, log_state, actions)
                done_batch = jnp.array([dones[a] for a in env.agents])
                ally_return += float(rewards[env.agents[0]])

                # Stop after one episode; the env auto-resets otherwise
                if dones["__all__"]:
                    # SMAX gives a reward of 1.0 or more on the final step only when the allies win
                    won = float(rewards[env.agents[0]]) >= 1.0
                    if record is not None:
                        # The returned state is already the next episode's; redo the step without
                        # the reset (same key split as MultiAgentEnv.step) to get the final state
                        final = final_step(jax.random.split(key_s)[0], state, actions)
                        record.append(replay_export.frame(env, final.state))
                    break

            demos = {k: np.concatenate(v) for k, v in demos.items()}
            return state_seq, won, ally_return, demos

        return run_episode

    def _make_two_team_runner(self, env, ally_policy: Policy, enemy_policy: Policy):
        """Episode runner for the two-team SMAX env: same interface as make_episode_runner.

        Each team's observations are formatted the way its algorithm was trained on
        (Team.obs_format): the unit's observation, plus its one-hot id within its team for the
        Q-learning algorithms, and zeros for dead units. SMAX decodes the enemy's actions in the
        enemy's own frame, so no action mirroring is needed here.
        """
        n_allies = env.num_allies
        allies, enemies = env.agents[:n_allies], env.agents[n_allies:]
        ally_fmt, enemy_fmt = self.ally.obs_format(), self.enemy.obs_format()

        reset = jax.jit(env.reset)
        step = jax.jit(env.step_env)
        avail_fn = jax.jit(env.get_avail_actions)

        def team_obs(obs, names, fmt, done):
            x = jnp.stack([jnp.ravel(obs[a]) for a in names])
            if fmt == "id":
                x = jnp.concatenate([x, jnp.eye(len(names))], axis=-1)
                x = jnp.where(done[:, None], 0.0, x)
            return x

        def run_episode(rng, student=None, beta: float = 1.0, record: list | None = None):
            rng, key_reset = jax.random.split(rng)
            obs, state = reset(key_reset)
            ally_policy.reset()
            enemy_policy.reset()
            ally_done = jnp.zeros((len(allies),), dtype=bool)
            enemy_done = jnp.zeros((len(enemies),), dtype=bool)

            state_seq = []
            demos = {"obs": [], "avail": [], "acts": [], "hidden": [], "agent": [], "step": []}
            ally_return = 0.0
            won = False
            for t in range(env.max_steps):
                rng, key_s, key_pi, key_enemy = jax.random.split(rng, 4)

                avail = avail_fn(state)
                ally_obs = team_obs(obs, allies, ally_fmt, ally_done)
                enemy_obs = team_obs(obs, enemies, enemy_fmt, enemy_done)
                ally_avail = jnp.stack([avail[a] for a in allies])
                enemy_avail = jnp.stack([avail[a] for a in enemies])

                action = ally_policy.act(ally_obs, ally_done, ally_avail, key_pi)
                enemy_action = enemy_policy.act(enemy_obs, enemy_done, enemy_avail, key_enemy)

                # Record only allies still alive at this step
                alive = ~np.asarray(ally_done)
                demos["obs"].append(np.asarray(ally_obs)[alive])
                demos["avail"].append(np.asarray(ally_avail)[alive])
                demos["acts"].append(np.asarray(action)[alive])
                hstate = ally_policy.hstate
                hidden = np.zeros((len(allies), 0)) if hstate is None else np.asarray(hstate)
                demos["hidden"].append(hidden.reshape(len(allies), -1)[alive])
                demos["agent"].append(np.flatnonzero(alive).astype(np.int32))
                demos["step"].append(np.full(int(alive.sum()), t, dtype=np.int32))

                expert_action = np.asarray(action)
                if student is not None:
                    rng, key_mix = jax.random.split(rng)
                    use_expert = np.asarray(jax.random.uniform(key_mix, (len(allies),))) < beta
                    student_action = student(np.asarray(ally_obs), np.asarray(ally_avail))
                    action = np.where(use_expert, np.asarray(action), student_action)

                actions = {a: action[j] for j, a in enumerate(allies)}
                actions.update({a: enemy_action[k] for k, a in enumerate(enemies)})

                if record is not None:
                    student_state = getattr(student, "state", None)
                    record.append(replay_export.frame(
                        env, state, action, expert_action,
                        None if student_state is None else np.array(student_state),
                    ))

                state_seq.append((key_s, state, actions))
                # step_env does not auto-reset, so the state after the last step is the final one
                obs, state, rewards, dones, _ = step(key_s, state, actions)
                ally_done = jnp.array([dones[a] for a in allies])
                enemy_done = jnp.array([dones[a] for a in enemies])
                ally_return += float(rewards[allies[0]])

                if dones["__all__"]:
                    won = not bool(np.asarray(state.unit_alive)[n_allies:].any())
                    if record is not None:
                        record.append(replay_export.frame(env, state))
                    break

            demos = {k: np.concatenate(v) for k, v in demos.items()}
            return state_seq, won, ally_return, demos

        return run_episode

    # -----------------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------------

    def evaluate(self, run_dir: Path):
        """Evaluate the ally's policy from run_dir, writing summary.json, demos and replays to
        <run>/eval (against the heuristic enemy) or <run>/eval_vs_<enemy ALG> (against a loaded one)."""
        cfg = self.sim_config
        alg = self.ally.model_config.ALG
        enemy_alg = self.enemy.model_config.ALG
        # The expert's own evaluation (against the heuristic) is what distillation reads from
        # <run>/eval; fights against a loaded enemy go in a folder of their own
        eval_dir = run_dir / ("eval" if not self.enemy.is_learned else f"eval_vs_{enemy_alg}")
        eval_dir.mkdir(parents=True, exist_ok=True)
        print(f"Evaluating run {run_dir} against the {enemy_alg} enemy")

        env = self.make_env()
        policy = self.ally.load_policy(
            env, self.train_config(), cfg.MAP_NAME, run_id=run_dir.name, greedy=cfg.GREEDY,
            fsm=self.ally_fsm,
        )
        enemy_policy = None
        if self.enemy.is_learned:
            enemy_policy = self.enemy.load_policy(
                env, self.enemy_train_config(), cfg.MAP_NAME,
                run_id=self.enemy.model_config.RUN_ID, greedy=cfg.GREEDY, fsm=self.enemy_fsm,
            )
        run_episode = self.make_episode_runner(env, policy, enemy_policy)
        print("Compiling the policy and environment; the first episode takes 10-30 s...")

        started = run_dirs.now()
        all_demos, all_won, returns, lengths = [], [], [], []
        for i, key in enumerate(jax.random.split(jax.random.PRNGKey(cfg.SEED), cfg.EPISODES)):
            # Replays of the first REPLAY_EPISODES episodes for the visualizer
            record = [] if i < cfg.REPLAY_EPISODES else None
            state_seq, won, ally_return, demos = run_episode(key, record=record)
            all_demos.append(demos)
            all_won.append(won)
            returns.append(ally_return)
            lengths.append(len(state_seq))
            if record:
                replay_export.save_replay(
                    eval_dir / f"expert_ep{i:03d}.json", env, record,
                    replay_export.env_info(env, getattr(state_seq[0][1], "state", state_seq[0][1])),
                    {"alg": alg, "map": cfg.MAP_NAME, "policy": "expert", "enemy": enemy_alg, "episode": i,
                     "seed": cfg.SEED, "won": bool(won), "return": round(ally_return, 3),
                     "run_id": run_dir.name},
                    replay_export.action_names(env),
                )

            print(
                f"episode {i + 1:4d} | steps {len(state_seq):3d} | {'won ' if won else 'lost'} "
                f"| return {ally_return:.3f} | win_rate so far {np.mean(all_won):.3f}"
            )

        wins = int(np.sum(all_won))
        print(f"\n{alg.upper()} on {cfg.MAP_NAME}: won {wins}/{cfg.EPISODES} ({wins / cfg.EPISODES:.3f})")

        summary = {
            "run_id": run_dir.name, "alg": alg, "enemy": enemy_alg, "map": cfg.MAP_NAME,
            "started": started, "finished": run_dirs.now(),
            "episodes": cfg.EPISODES, "seed": cfg.SEED, "greedy": cfg.GREEDY,
            "wins": wins, "win_rate": wins / cfg.EPISODES,
            "mean_return": float(np.mean(returns)), "mean_episode_length": float(np.mean(lengths)),
            "replays": min(cfg.REPLAY_EPISODES, cfg.EPISODES),
            "demos": bool(cfg.SAVE_DEMOS),
        }
        run_dirs.write_json(eval_dir / "summary.json", summary)
        print(f"Saved the evaluation summary to {eval_dir / 'summary.json'}")

        if cfg.SAVE_DEMOS:
            demos_path = eval_dir / Path(run_dirs.DEMOS).name  # demos.npz
            stacked = stack_demos(all_demos)
            stacked["episode_won"] = np.array(all_won)
            stacked.update(demo_names(env, stacked))
            np.savez_compressed(demos_path, **stacked)
            print(f"Saved {len(stacked['acts'])} expert (obs, action) pairs to {demos_path}")

    # -----------------------------------------------------------------------
    # Runs
    # -----------------------------------------------------------------------

    def resolve_run(self) -> Path:
        """The run folder to evaluate: RUN_ID, else the newest run with trained weights, else legacy
        weights imported into a new run."""
        cfg = self.sim_config
        alg = self.ally.model_config.ALG
        run_dir = run_dirs.find_run(cfg.MAP_NAME, alg, cfg.RUN_ID) or run_dirs.import_legacy_run(cfg.MAP_NAME, alg)
        if run_dir is None or not (run_dir / run_dirs.WEIGHTS).exists():
            where = run_dir or run_dirs.OUTPUT_DIR / cfg.MAP_NAME / alg
            raise FileNotFoundError(f"No trained weights for {alg} on {cfg.MAP_NAME} in {where}. Train them first (TRAIN=True).")
        return run_dir

    def train_run(self) -> Path:
        """Train the ally's policy in a new run folder.

        Writes output/<MAP_NAME>/<ALG>/<run_id>/run.json and train/{weights.safetensors, metrics.csv}.
        """
        if self.enemy.is_learned:
            raise NotImplementedError(
                "Training is against the heuristic enemy only; set ALG=heuristic in .enemy_env "
                "or TRAIN=False to evaluate against the loaded enemy"
            )
        cfg = self.sim_config
        alg = self.ally.model_config.ALG
        run_dir = run_dirs.create_run_directory(cfg.MAP_NAME, alg, cfg.RUN_LABEL)
        print(f"Run folder: {run_dir}")

        run_dirs.write_run_json(run_dir, {
            "map": cfg.MAP_NAME, "alg": alg, "label": cfg.RUN_LABEL, "status": "training",
            "started": run_dirs.now(), "jaxmarl_commit": run_dirs.jaxmarl_commit(),
            "config": self.train_config(),
        })
        try:
            _, final_win_rate = self.trainer.train_and_save(run_dir)
        except BaseException:
            run_dirs.write_run_json(run_dir, {"status": "failed", "finished": run_dirs.now()})
            raise
        run_dirs.write_run_json(run_dir, {
            "status": "trained", "finished": run_dirs.now(), "final_win_rate": final_win_rate,
        })
        return run_dir

    def run(self):
        """Train and/or evaluate the ally's policy, as TRAIN and EVALUATE in the simulation settings say."""
        run_dir = self.train_run() if self.sim_config.TRAIN else None
        if self.sim_config.EVALUATE:
            self.evaluate(run_dir or self.resolve_run())


if __name__ == "__main__":
    Simulation().run()
