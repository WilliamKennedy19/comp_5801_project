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
from policy.policy_config.policy_config import ENV_FILES
from simulation.fsm_ally_env import FSMAllySMAX, JaxMMNFSM
from simulation.simulation_config.simulation_config import SimulationConfiguration
from simulation.trainer import Trainer
from simulation.utils import demo_names, stack_demos
from teams.team import BlueTeam, RedTeam


# Algorithms the red team can learn against the blue FSM: their make_train takes the env, and their
# observations (raw + one-hot id) carry over to red's side unchanged
RED_TRAINABLE = ("iql", "vdn", "qmix")


class Simulation:
    """A battle on one SMAX map between the blue team (SMAX's "ally" units, .blue_env) and the red
    team (SMAX's "enemy" units, .red_env).

    The settings come from three places: the simulation itself (SimulationConfiguration), each
    team (which side it plays and which policy controls it), and the policy hyperparameters
    (PolicyConfiguration, from the file for each team's ALG).

    Red is either the built-in heuristic (ALG=heuristic in .red_env; the jitted
    HeuristicEnemySMAX env) or a loaded policy (a trained network, or an FSM object passed as
    red_fsm_controller). A loaded red team plays on the two-team SMAX env in a Python loop, which is
    fine for evaluating but not for training. Blue can likewise be an FSM object (blue_fsm_controller).

    run() trains the learning team's policy and/or evaluates it, as SimulationConfiguration.TRAIN
    and EVALUATE say. TRAIN_TEAM picks the learning team: blue (against the heuristic red team)
    or red (against blue played by the extracted FSM in FSM_PATH, on the jitted
    FSMAllySMAX env).
    """

    def __init__(
        self,
        sim_config: SimulationConfiguration | None = None,
        blue: BlueTeam | None = None,
        red: RedTeam | None = None,
        policy_config: PolicyConfiguration | None = None,
        red_policy_config: PolicyConfiguration | None = None,
        blue_fsm_controller=None,
        red_fsm_controller=None,
    ):
        self.sim_config = sim_config or SimulationConfiguration()
        self.blue = blue or BlueTeam()
        self.red = red or RedTeam()
        # The team whose policy is trained and evaluated
        self.learner = self.red if self.red_training else self.blue
        alg = self.learner.model_config.ALG
        self.policy_config = policy_config or (
            PolicyConfiguration.for_alg(alg) if alg in ENV_FILES else PolicyConfiguration()
        )
        self.red_policy_config = red_policy_config
        self.blue_fsm_controller = blue_fsm_controller
        self.red_fsm_controller = red_fsm_controller
        self._blue_fsm = None  # the JAX FSM for FSMAllySMAX, loaded once
        self.trainer = Trainer(self)

    # -----------------------------------------------------------------------
    # Settings and environment
    # -----------------------------------------------------------------------

    @property
    def red_training(self) -> bool:
        """Whether the red team learns, against blue played by an FSM (TRAIN_TEAM=red_team)."""
        return self.sim_config.TRAIN_TEAM == "red_team"

    @property
    def learner_team(self) -> str:
        """The learner's team folder under output/<MAP>/: blue (teachers) or red."""
        return "red" if self.red_training else "blue"

    def fsm_opponent(self) -> str:
        """The blue FSM red trains against, as named in red's run folder: blue-qmix-fsm-h5o4."""
        student_dir = run_dirs.student_dir_of(self.blue_fsm().path)
        if student_dir is None:
            raise ValueError(f"FSM_PATH {self.blue_fsm().path} is not inside a student folder "
                             "output/<MAP>/blue/<ALG>/<run>/students/<kind>/<student>")
        return run_dirs.fsm_opponent(student_dir)

    def train_config(self) -> dict:
        """The learner's policy settings plus the simulation's, as JaxMARL's make_train reads them."""
        return self.policy_config.train_config(self.sim_config.model_dump())

    def red_train_config(self) -> dict:
        """Red's policy settings plus the simulation's (only for a trained-network red team)."""
        if self.red_policy_config is None:
            self.red_policy_config = PolicyConfiguration.for_alg(self.red.model_config.ALG)
        return self.red_policy_config.train_config(self.sim_config.model_dump())

    def make_env(self, train: bool = False):
        """The SMAX environment described by the simulation settings.

        With the heuristic enemy, ENV_NAME (HeuristicEnemySMAX), which hides the enemy team. With
        a loaded enemy, the two-team SMAX env, which exposes both teams; the heuristic-only
        ENV_KWARGS (attack_mode, enemy_shoots) are dropped there.

        Args:
            train: the env the learner trains in. Only then does red, against the blue FSM, get
                RED_APPROACH_SHAPING; evaluation always plays the unshaped game.
        """
        cfg = self.sim_config
        kwargs = {k: v for k, v in cfg.ENV_KWARGS.items() if k not in ("attack_mode", "enemy_shoots")}
        if self.red_training and not self.blue_is_network:
            shaping = cfg.RED_APPROACH_SHAPING if train else 0.0
            gamma = self.train_config().get("GAMMA", 0.99)
            return FSMAllySMAX(self.blue_fsm(), shaping=shaping, gamma=gamma,
                               scenario=map_name_to_scenario(cfg.MAP_NAME), **kwargs)
        if self.red_training:  # red evaluated against a trained blue network
            return make("SMAX", scenario=map_name_to_scenario(cfg.MAP_NAME), **kwargs)
        if not self.red.is_learned:
            return make(cfg.ENV_NAME, scenario=map_name_to_scenario(cfg.MAP_NAME), **cfg.ENV_KWARGS)
        return make("SMAX", scenario=map_name_to_scenario(cfg.MAP_NAME), **kwargs)

    @property
    def blue_is_network(self) -> bool:
        """With TRAIN_TEAM=red_team: blue is a trained network (.blue_env ALG=vdn etc., its run from
        RUN_ID / RUN_TEAM in .blue_env) rather than the FSM. Red can only be evaluated then."""
        return self.blue.model_config.ALG not in ("fsm", "heuristic")

    def blue_fsm(self) -> JaxMMNFSM:
        """The FSM that plays blue when red learns: FSM_PATH in .blue_env, with ALG=fsm."""
        blue = self.blue.model_config
        if blue.ALG != "fsm" or not blue.FSM_PATH:
            raise ValueError(
                "TRAIN_TEAM=red_team trains red against an extracted FSM playing blue: set ALG=fsm "
                "and FSM_PATH=<student folder or _qbn.pt> in .blue_env"
            )
        if self._blue_fsm is None:
            self._blue_fsm = JaxMMNFSM(blue.FSM_PATH)
            print(f"Blue team: FSM {self._blue_fsm.path}")
        return self._blue_fsm

    def make_rollout_env(self, env):
        """Wrap env the way the learner's trainer did, so its policy sees the same observations as in training."""
        log_env = SMAXLogWrapper(env)
        alg = self.learner.model_config.ALG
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
                    # Replays label actions as blue's, so a red learner's actions are left out
                    shown = (None, None) if self.red_training else (action, expert_action)
                    record.append(replay_export.frame(
                        env, state.state, *shown,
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

    def _make_two_team_runner(self, env, ally_policy: Policy, enemy_policy: Policy, learner: str = "blue"):
        """Episode runner for the two-team SMAX env: same interface as make_episode_runner.

        Each team's observations are formatted the way its algorithm was trained on
        (Team.obs_format): the unit's observation, plus its one-hot id within its team for the
        Q-learning algorithms, and zeros for dead units. SMAX orders red's observations and attack
        targets from red's side but does not mirror positions or movement, so a network trained as
        blue sees unfamiliar situations when it plays red; networks trained as red are fine.

        learner: "blue" or "red", whose demos, return and win the episode reports. Replays record
        blue's actions either way, and "expert" actions only for a blue learner.
        """
        n_allies = env.num_allies
        allies, enemies = env.agents[:n_allies], env.agents[n_allies:]
        ally_fmt, enemy_fmt = self.blue.obs_format(), self.red.obs_format()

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

                # Record only the learner's units still alive at this step
                if learner == "red":
                    l_done, l_obs, l_avail, l_act, l_pol = enemy_done, enemy_obs, enemy_avail, enemy_action, enemy_policy
                else:
                    l_done, l_obs, l_avail, l_act, l_pol = ally_done, ally_obs, ally_avail, action, ally_policy
                alive = ~np.asarray(l_done)
                demos["obs"].append(np.asarray(l_obs)[alive])
                demos["avail"].append(np.asarray(l_avail)[alive])
                demos["acts"].append(np.asarray(l_act)[alive])
                hstate = l_pol.hstate
                hidden = np.zeros((len(alive), 0)) if hstate is None else np.asarray(hstate)
                demos["hidden"].append(hidden.reshape(len(alive), -1)[alive])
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
                        env, state, action, expert_action if learner == "blue" else None,
                        None if student_state is None else np.array(student_state),
                    ))

                state_seq.append((key_s, state, actions))
                # step_env does not auto-reset, so the state after the last step is the final one
                obs, state, rewards, dones, _ = step(key_s, state, actions)
                ally_done = jnp.array([dones[a] for a in allies])
                enemy_done = jnp.array([dones[a] for a in enemies])
                ally_return += float(rewards[(enemies if learner == "red" else allies)[0]])

                if dones["__all__"]:
                    alive_now = np.asarray(state.unit_alive)
                    if learner == "red":
                        won = not alive_now[:n_allies].any() and bool(alive_now[n_allies:].any())
                    else:
                        won = not bool(alive_now[n_allies:].any())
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
        """Evaluate the learner's policy from run_dir, writing summary.json, demos and replays to
        <run>/eval against the run's own opponent (blue: the heuristic; red: the blue FSM it
        trained against) or <run>/eval_vs_<opponent> against another (see run_dirs.py). Wins,
        returns and demos are the learner's."""
        cfg = self.sim_config
        alg = self.learner.model_config.ALG
        # Red evaluated against a trained blue network (two-team env), not the blue FSM
        blue_net = self.red_training and self.blue_is_network
        # Blue evaluated against a loaded red team instead of the heuristic
        loaded_enemy = self.red.is_learned and not self.red_training
        # The opponent, as recorded in the summary and replays and naming eval_vs_<opponent>:
        # blue-qmix (a teacher network), red-vdn (a network trained as red), blue-qmix-fsm-h5o4 (an FSM)
        red_cfg, blue_cfg = self.red.model_config, self.blue.model_config
        if blue_net:
            enemy_alg = run_dirs.network_opponent(blue_cfg.RUN_TEAM or "blue", blue_cfg.ALG)
        elif self.red_training:
            enemy_alg = self.fsm_opponent()
        elif loaded_enemy and red_cfg.ALG == "fsm":
            enemy_alg = run_dirs.fsm_opponent(run_dirs.student_dir_of(red_cfg.FSM_PATH)) \
                if red_cfg.FSM_PATH and run_dirs.student_dir_of(red_cfg.FSM_PATH) else "fsm"
        elif loaded_enemy:
            enemy_alg = run_dirs.network_opponent(red_cfg.RUN_TEAM or "blue", red_cfg.ALG)
        else:
            enemy_alg = "heuristic"
        # The run's own evaluation is what distillation (blue) and the viewer read from <run>/eval;
        # fights against another opponent go in a folder of their own
        eval_dir = run_dir / run_dirs.eval_folder(enemy_alg if loaded_enemy or blue_net else None)
        eval_dir.mkdir(parents=True, exist_ok=True)
        if blue_net:
            print(f"Evaluating red run {run_dir} against the blue {self.blue.model_config.ALG} network")
        elif self.red_training:
            print(f"Evaluating red run {run_dir} against the blue FSM")
        else:
            print(f"Evaluating run {run_dir} against the {enemy_alg} enemy")

        env = self.make_env()
        if self.red_training:
            # Red's trained network, on FSMAllySMAX (whose agents are the red units)
            policy = self.red.load_policy(
                env, self.train_config(), cfg.MAP_NAME, run_id=run_dir.name, greedy=cfg.GREEDY,
                run_team="red",
            )
        else:
            policy = self.blue.load_policy(
                env, self.train_config(), cfg.MAP_NAME, run_id=run_dir.name, greedy=cfg.GREEDY,
                fsm=self.blue_fsm_controller,
            )
        enemy_policy = None
        if loaded_enemy:
            enemy_policy = self.red.load_policy(
                env, self.red_train_config(), cfg.MAP_NAME,
                run_id=self.red.model_config.RUN_ID, greedy=cfg.GREEDY, fsm=self.red_fsm_controller,
            )
        if blue_net:
            # Blue's trained network: its run from RUN_ID / RUN_TEAM in .blue_env
            blue_policy_cfg = PolicyConfiguration.for_alg(blue_cfg.ALG).train_config(cfg.model_dump())
            blue_policy = self.blue.load_policy(
                env, blue_policy_cfg, cfg.MAP_NAME, run_id=blue_cfg.RUN_ID, greedy=cfg.GREEDY,
            )
            run_episode = self._make_two_team_runner(env, blue_policy, policy, learner="red")
        else:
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
                     "run_id": run_dir.name, "team": cfg.TRAIN_TEAM},
                    replay_export.action_names(env),
                )

            print(
                f"episode {i + 1:4d} | steps {len(state_seq):3d} | {'won ' if won else 'lost'} "
                f"| return {ally_return:.3f} | win_rate so far {np.mean(all_won):.3f}"
            )

        wins = int(np.sum(all_won))
        team = "red " if self.red_training else ""
        print(f"\n{team}{alg.upper()} on {cfg.MAP_NAME}: won {wins}/{cfg.EPISODES} ({wins / cfg.EPISODES:.3f})")

        summary = {
            "run_id": run_dir.name, "alg": alg, "team": cfg.TRAIN_TEAM, "enemy": enemy_alg,
            **({"blue_fsm": run_dirs.display_path(self.blue_fsm().path)} if self.red_training and not blue_net else {}),
            **({"enemy_run": run_dirs.display_path(self.red.run_dir)} if loaded_enemy and self.red.run_dir else {}),
            **({"opponent_run": run_dirs.display_path(self.blue.run_dir)} if blue_net else {}),
            "map": cfg.MAP_NAME,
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
        """The run folder to evaluate: RUN_ID, else the newest run with trained weights, else (blue
        only) legacy weights imported into a new run."""
        cfg = self.sim_config
        alg = self.learner.model_config.ALG
        run_dir = run_dirs.find_run(cfg.MAP_NAME, self.learner_team, alg, cfg.RUN_ID)
        if run_dir is None and not self.red_training:
            run_dir = run_dirs.import_legacy_run(cfg.MAP_NAME, alg)
        if run_dir is None or not (run_dir / run_dirs.WEIGHTS).exists():
            where = run_dir or run_dirs.alg_dir(cfg.MAP_NAME, self.learner_team, alg)
            raise FileNotFoundError(f"No trained weights for {alg} on {cfg.MAP_NAME} in {where}. Train them first (TRAIN=True).")
        return run_dir

    def train_run(self) -> Path:
        """Train the learner's policy in a new run folder.

        Writes <run>/run.json and train/{weights.safetensors, metrics.csv}, the run being
        output/<MAP>/blue/<ALG>/<time>[_<RUN_LABEL>] or, for red,
        output/<MAP>/red/<ALG>/vs-<blue FSM>/<time>[_<RUN_LABEL>] (see run_dirs.py).
        """
        if self.red_training:
            if self.blue_is_network:
                raise NotImplementedError(
                    "Red trains against the blue FSM only (ALG=fsm and FSM_PATH in .blue_env). With a "
                    "trained blue network in .blue_env, set TRAIN=False to evaluate red against it."
                )
            if self.red.model_config.ALG not in RED_TRAINABLE:
                raise NotImplementedError(
                    f"The red team can be trained with {', '.join(RED_TRAINABLE)} (ALG in .red_env), "
                    f"not {self.red.model_config.ALG}"
                )
        elif self.red.is_learned:
            raise NotImplementedError(
                "Blue trains against the heuristic red team only; set ALG=heuristic in .red_env, "
                "TRAIN=False to evaluate against the loaded red team, or TRAIN_TEAM=red_team to train red"
            )
        cfg = self.sim_config
        alg = self.learner.model_config.ALG
        run_dir = run_dirs.create_run_directory(
            cfg.MAP_NAME, self.learner_team, alg, cfg.RUN_LABEL,
            opponent=self.fsm_opponent() if self.red_training else None,
        )
        print(f"Run folder: {run_dir}")

        run_dirs.write_run_json(run_dir, {
            "map": cfg.MAP_NAME, "alg": alg, "team": cfg.TRAIN_TEAM, "label": cfg.RUN_LABEL,
            "status": "training", "started": run_dirs.now(), "jaxmarl_commit": run_dirs.jaxmarl_commit(),
            **({"blue_fsm": run_dirs.display_path(self.blue_fsm().path)} if self.red_training else {}),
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

    def run(self) -> Path | None:
        """Train and/or evaluate the learner's policy, as TRAIN and EVALUATE in the simulation settings say.

        Returns:
            The run folder trained and/or evaluated (None if neither TRAIN nor EVALUATE is set).
        """
        run_dir = self.train_run() if self.sim_config.TRAIN else None
        if self.sim_config.EVALUATE:
            run_dir = run_dir or self.resolve_run()
            self.evaluate(run_dir)
        return run_dir


if __name__ == "__main__":
    Simulation().run()
