import os
import sys
from pathlib import Path

# Allocate GPU memory on demand instead of reserving 75% at startup. Under WSL the GPU is shared
# with Windows applications, so a large up-front allocation often fails. Must be set before JAX
# initialises the GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import wandb

wandb.init(mode="disabled")

# Make src/ and ../JaxMARL (for baselines/) importable from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "JaxMARL"))

import jax

# JaxMARL's transf_qmix.py calls jax.tree_leaves, which has been removed from current JAX.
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
from policy.policy_config.policy_config import ALGORITHMS
from simulation.fsm_ally_env import FSMAllySMAX, HeuristicController, JaxMMNFSM, TeacherController
from simulation.simulation_config.simulation_config import SimulationConfiguration
from simulation.trainer import Trainer
from simulation.utils import death_causes, demo_names, stack_demos
from teams.team import BlueTeam, RedTeam


# Algorithms red can learn against a fixed blue: their make_train accepts the environment, and
# their observation format (observation plus one-hot ID) applies to red unchanged. The same
# algorithms can play blue as the teacher (red oracle baseline), since they share that format.
RED_TRAINABLE = ("iql", "vdn", "qmix")


class Simulation:
    """A battle on one SMAX map between the blue team (SMAX allies, .blue_env) and the red
    team (SMAX enemies, .red_env).

    Settings come from three sources: the simulation (SimulationConfiguration), each team (side
    and controlling policy) and the policy hyperparameters (PolicyConfiguration, from the file for
    each team's ALG).

    Red is either the built-in heuristic (ALG=heuristic; the compiled HeuristicEnemySMAX
    environment) or a loaded policy (a trained network, or an FSM object passed as
    red_fsm_controller). A loaded red team plays on the two-team SMAX environment in a Python loop,
    which supports evaluation but not training. Blue can likewise be an FSM object
    (blue_fsm_controller).

    run() trains and/or evaluates the learning team according to TRAIN and EVALUATE. TRAIN_TEAM
    selects the learner: blue (against the heuristic red team) or red, on the compiled FSMAllySMAX
    environment, against the blue selected by ALG in .blue_env: the FSM in FSM_PATH (ALG=fsm), the
    teacher network RUN_ID (ALG=iql, vdn or qmix; the oracle baseline) or SMAX's scripted policy
    (ALG=heuristic; the naive baseline). A red run trained against one blue can be evaluated against
    another with TRAIN=False.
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
        # Team whose policy is trained and evaluated.
        self.learner = self.red if self.red_training else self.blue
        alg = self.learner.model_config.ALG
        # The learning team's settings file (IQL, VDN and QMIX have one per team).
        self.policy_config = policy_config or (
            PolicyConfiguration.for_alg(alg, self.learner_team) if alg in ALGORITHMS else PolicyConfiguration()
        )
        self.red_policy_config = red_policy_config
        self.blue_fsm_controller = blue_fsm_controller
        self.red_fsm_controller = red_fsm_controller
        self._blue_fsm = None  # JAX FSM for FSMAllySMAX, loaded once.
        self._blue_controller = None  # blue's controller on FSMAllySMAX, built once.
        self.trainer = Trainer(self)

    # -----------------------------------------------------------------------
    # Settings and environment
    # -----------------------------------------------------------------------

    @property
    def red_training(self) -> bool:
        """True if the red team learns against the blue FSM (TRAIN_TEAM=red_team)."""
        return self.sim_config.TRAIN_TEAM == "red_team"

    @property
    def learner_team(self) -> str:
        """The learner's team folder under output/<MAP>/: blue (teachers) or red."""
        return "red" if self.red_training else "blue"

    @property
    def blue_kind(self) -> str:
        """What plays blue, from ALG in .blue_env: "fsm", "heuristic" or "network"."""
        alg = self.blue.model_config.ALG
        return alg if alg in ("fsm", "heuristic") else "network"

    def red_opponent(self) -> str:
        """Return the name of the blue that red plays (the vs-<opponent> of red run folders and the
        eval_vs_<opponent> of evaluations): blue-qmix-fsm-h5o4 (FSM), blue-qmix (teacher network) or
        blue-heuristic (scripted)."""
        blue = self.blue.model_config
        if self.blue_kind == "fsm":
            return self.fsm_opponent()
        if self.blue_kind == "heuristic":
            return run_dirs.network_opponent("blue", "heuristic")
        return run_dirs.network_opponent(blue.RUN_TEAM or "blue", blue.ALG)

    def blue_controller(self):
        """Return the controller that plays blue on FSMAllySMAX (see fsm_ally_env.py), built once:
        the FSM, the teacher network (run RUN_ID in .blue_env; newest if unset) or the heuristic."""
        if self._blue_controller is not None:
            return self._blue_controller
        cfg, blue = self.sim_config, self.blue.model_config
        if self.blue_kind == "fsm":
            controller = self.blue_fsm()
        elif self.blue_kind == "heuristic":
            controller = HeuristicController(attack_mode=cfg.ENV_KWARGS.get("attack_mode", "closest"),
                                             shoot=cfg.ENV_KWARGS.get("enemy_shoots", True))
            print("Blue team: SMAX's scripted policy (heuristic)")
        else:
            if blue.ALG not in RED_TRAINABLE or (blue.RUN_TEAM or "blue") != "blue":
                raise NotImplementedError(
                    f"Red can train against a blue teacher trained with {', '.join(RED_TRAINABLE)} "
                    f"(RUN_TEAM=blue), not {blue.ALG} trained as {blue.RUN_TEAM}"
                )
            # Built for the blue units of the plain SMAX environment on this map, as in evaluation.
            env = make("SMAX", scenario=map_name_to_scenario(cfg.MAP_NAME), **self._smax_kwargs())
            blue_policy_cfg = PolicyConfiguration.for_alg(blue.ALG, "blue").train_config(cfg.model_dump())
            policy = self.blue.load_policy(env, blue_policy_cfg, cfg.MAP_NAME, run_id=blue.RUN_ID,
                                           greedy=True, run_team="blue")
            controller = TeacherController(policy, self.blue.run_dir)
            print(f"Blue team: teacher network {self.blue.run_dir}")
        self._blue_controller = controller
        return controller

    def fsm_opponent(self) -> str:
        """Return the name of the blue FSM red trains against, e.g. blue-qmix-fsm-h5o4."""
        student_dir = run_dirs.student_dir_of(self.blue_fsm().path)
        if student_dir is None:
            raise ValueError(f"FSM_PATH {self.blue_fsm().path} is not inside a student folder "
                             "output/<MAP>/blue/<ALG>/<run>/students/<kind>/<student>")
        return run_dirs.fsm_opponent(student_dir)

    def train_config(self) -> dict:
        """Return the learner's policy settings merged with the simulation settings, as read by make_train."""
        return self.policy_config.train_config(self.sim_config.model_dump())

    def red_train_config(self) -> dict:
        """Return red's policy settings merged with the simulation settings (trained-network red team only)."""
        if self.red_policy_config is None:
            # Settings of the team the network was trained as (RUN_TEAM; default blue).
            red_cfg = self.red.model_config
            self.red_policy_config = PolicyConfiguration.for_alg(red_cfg.ALG, red_cfg.RUN_TEAM or "blue")
        return self.red_policy_config.train_config(self.sim_config.model_dump())

    def make_env(self, train: bool = False, evaluation: bool = False):
        """Return the SMAX environment described by the simulation settings.

        With the heuristic enemy, ENV_NAME (HeuristicEnemySMAX), which hides the enemy team. With a
        loaded enemy, the two-team SMAX environment; the heuristic-only ENV_KWARGS (attack_mode,
        enemy_shoots) are removed.

        Args:
            train: True for the learner's training environment. Only then does red, against the blue
                FSM, receive RED_APPROACH_SHAPING; evaluation always uses the unshaped game.
            evaluation: True for evaluate(); only then does EVAL_MAX_STEPS replace the time limit.
        """
        cfg = self.sim_config
        kwargs = self._smax_kwargs()
        env_kwargs = dict(cfg.ENV_KWARGS)
        if evaluation and cfg.EVAL_MAX_STEPS:
            kwargs["max_steps"] = env_kwargs["max_steps"] = cfg.EVAL_MAX_STEPS
        # Red trains against any blue on FSMAllySMAX. It is evaluated there against the FSM or the
        # heuristic; against a blue network, on the two-team environment (as before the oracle
        # baseline existed), so that every evaluation against a teacher uses the same runner.
        if self.red_training and (train or not self.blue_is_network):
            shaping = cfg.RED_APPROACH_SHAPING if train else 0.0
            gamma = self.train_config().get("GAMMA", 0.99)
            return FSMAllySMAX(self.blue_controller(), shaping=shaping, gamma=gamma,
                               scenario=map_name_to_scenario(cfg.MAP_NAME), **kwargs)
        if self.red_training:  # red evaluated against a trained blue network
            return make("SMAX", scenario=map_name_to_scenario(cfg.MAP_NAME), **kwargs)
        if not self.red.is_learned:
            return make(cfg.ENV_NAME, scenario=map_name_to_scenario(cfg.MAP_NAME), **env_kwargs)
        return make("SMAX", scenario=map_name_to_scenario(cfg.MAP_NAME), **kwargs)

    def _smax_kwargs(self) -> dict:
        """ENV_KWARGS for the two-team SMAX environment, without the heuristic-only settings."""
        return {k: v for k, v in self.sim_config.ENV_KWARGS.items() if k not in ("attack_mode", "enemy_shoots")}

    @property
    def blue_is_network(self) -> bool:
        """True if, with TRAIN_TEAM=red_team, blue is a trained network (.blue_env ALG=vdn etc., run
        from RUN_ID and RUN_TEAM) rather than the FSM or the heuristic."""
        return self.blue_kind == "network"

    def blue_fsm(self) -> JaxMMNFSM:
        """Return the FSM that plays blue when red learns (FSM_PATH in .blue_env, with ALG=fsm)."""
        blue = self.blue.model_config
        if blue.ALG != "fsm" or not blue.FSM_PATH:
            raise ValueError(
                "An FSM playing blue needs ALG=fsm and FSM_PATH=<student folder or _qbn.pt> in .blue_env"
            )
        if self._blue_fsm is None:
            self._blue_fsm = JaxMMNFSM(blue.FSM_PATH)
            print(f"Blue team: FSM {self._blue_fsm.path}")
        return self._blue_fsm

    def make_rollout_env(self, env):
        """Wrap env as the learner's trainer did, so the policy receives the same observations as in training."""
        log_env = SMAXLogWrapper(env)
        alg = self.learner.model_config.ALG
        if alg == "ippo":
            # Raw SMAX observations.
            return CTRolloutManager(log_env, batch_size=1, preprocess_obs=False)
        if alg == "transf_qmix":
            # One feature row per unit (allies, enemies, self).
            return TransformersCTRolloutManager(log_env, batch_size=1)
        # One-hot agent ID appended; dead agents' observations set to zero.
        return CTRolloutManager(log_env, batch_size=1)

    # -----------------------------------------------------------------------
    # Playing episodes
    # -----------------------------------------------------------------------

    def make_episode_runner(self, env, policy: Policy, enemy_policy: Policy | None = None):
        """Build a function that plays one episode of the ally policy from a PRNG key.

        Against the heuristic enemy (enemy_policy None), env is HeuristicEnemySMAX and each step is
        compiled. With an enemy_policy, env is the two-team SMAX environment and both policies act in
        a Python loop.

        Returns:
            run_episode(rng, student=None, beta=1.0, record=None) -> (state_seq, won, ally_return, demos).
                demos holds one row per surviving ally per step: "obs" (observation), "avail"
                (legal-action mask), "acts" (the policy's action), "hidden" (recurrent state after the
                step), "agent" (unit index) and "step" (time step).

                For DAgger, pass student(obs_batch, avail_batch) -> actions (NumPy arrays): each unit
                executes the policy's action with probability beta and the student's otherwise. "acts"
                always holds the policy's action (the label), and the policy runs every step so that its
                hidden state follows the visited states.

                Pass record=[] to also collect replay frames (see replay_export.py). If the student has a
                "state" attribute (tree leaf or FSM state per unit), it is recorded.

                Pass deaths=[] to append, when the episode ends (including at the time limit, where
                SMAX does not set done), each team's wall deaths, combat deaths and survivors
                (utils.death_causes).
        """
        if enemy_policy is not None:
            return self._make_two_team_runner(env, policy, enemy_policy)
        rollout_env = self.make_rollout_env(env)

        # Compile the per-step computation once; the episode loop remains in Python.
        reset = jax.jit(rollout_env.wrapped_reset)
        step = jax.jit(rollout_env.wrapped_step)
        avail_fn = jax.jit(env.get_avail_actions)
        final_step = jax.jit(lambda key, state, actions: env.step_env(key, state, actions)[1])

        def run_episode(rng, student=None, beta: float = 1.0, record: list | None = None,
                        deaths: list | None = None):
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

                # Record only surviving agents; the environment ignores dead agents' actions.
                alive = ~np.asarray(done_batch)
                demos["obs"].append(np.asarray(obs_batch)[alive])
                demos["avail"].append(np.asarray(avail_batch)[alive])
                demos["acts"].append(np.asarray(action)[alive])
                # One hidden-state vector per agent, regardless of the algorithm's carry layout.
                hidden = np.zeros((env.num_agents, 0)) if policy.hstate is None else np.asarray(policy.hstate)
                demos["hidden"].append(hidden.reshape(env.num_agents, -1)[alive])
                demos["agent"].append(np.flatnonzero(alive).astype(np.int32))
                demos["step"].append(np.full(int(alive.sum()), t, dtype=np.int32))

                expert_action = np.asarray(action)
                if student is not None:
                    # DAgger: each agent follows the policy with probability beta, otherwise the student.
                    rng, key_mix = jax.random.split(rng)
                    use_expert = np.asarray(jax.random.uniform(key_mix, (env.num_agents,))) < beta
                    student_action = student(np.asarray(obs_batch), np.asarray(avail_batch))
                    action = np.where(use_expert, np.asarray(action), student_action)

                actions = {a: action[j] for j, a in enumerate(env.agents)}

                if record is not None:
                    student_state = getattr(student, "state", None)
                    # Replays label actions as blue's, so a red learner's actions are omitted.
                    shown = (None, None) if self.red_training else (action, expert_action)
                    record.append(replay_export.frame(
                        env, state.state, *shown,
                        None if student_state is None else np.array(student_state),
                    ))

                state_seq.append((key_s, state, actions))
                obs, log_state, rewards, dones, _ = step(key_s, log_state, actions)
                done_batch = jnp.array([dones[a] for a in env.agents])
                ally_return += float(rewards[env.agents[0]])

                # Stop after one episode; otherwise the environment resets automatically.
                if dones["__all__"]:
                    # SMAX gives a final-step reward of at least 1.0 only when the allies win.
                    won = float(rewards[env.agents[0]]) >= 1.0
                    if record is not None or deaths is not None:
                        # The returned state belongs to the next episode; repeat the step without the
                        # reset (same key split as MultiAgentEnv.step) to obtain the final state.
                        final = final_step(jax.random.split(key_s)[0], state, actions)
                    if record is not None:
                        record.append(replay_export.frame(env, final.state))
                    if deaths is not None:
                        deaths.append(death_causes(env, final.state.unit_positions, final.state.unit_alive))
                    break
            else:
                # SMAX tests the time limit before advancing its step count, so a game that reaches
                # max_steps ends without done; the environment has not reset, so this state is final.
                if deaths is not None:
                    final = log_state.env_state.state
                    deaths.append(death_causes(env, final.unit_positions, final.unit_alive))

            demos = {k: np.concatenate(v) for k, v in demos.items()}
            return state_seq, won, ally_return, demos

        return run_episode

    def _make_two_team_runner(self, env, ally_policy: Policy, enemy_policy: Policy, learner: str = "blue"):
        """Episode runner for the two-team SMAX environment, with the interface of make_episode_runner.

        Each team's observations are formatted as its algorithm was trained (Team.obs_format): the
        unit's observation, with its one-hot ID within its team for the Q-learning algorithms, and
        zeros for dead units. SMAX orders red's observations and attack targets from red's side but
        does not mirror positions or movement, so a network trained as blue encounters unfamiliar
        situations when playing red; networks trained as red are unaffected.

        learner: "blue" or "red", the team whose demonstrations, return and result are reported.
        Replays record blue's actions in both cases, and teacher actions only for a blue learner.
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

        # Compiled path: when both teams are networks, the whole episode runs as one jitted
        # while_loop, with the same key splits as the loop below, instead of dozens of separate
        # device calls and host transfers per step. Used without a student and without replays.
        l_names = enemies if learner == "red" else allies
        l_policy = enemy_policy if learner == "red" else ally_policy
        compiled = (ally_policy.jittable and enemy_policy.jittable
                    and l_policy._init_hstate is not None)
        n_learner, max_steps = len(l_names), int(env.max_steps)

        def stacked(d, names):
            return jnp.stack([d[a] for a in names])

        def compiled_episode(rng):
            rng, key_reset = jax.random.split(rng)
            obs, state = env.reset(key_reset)
            ally_done = jnp.zeros((len(allies),), dtype=bool)
            enemy_done = jnp.zeros((len(enemies),), dtype=bool)
            # Per-step learner records, filled up to the episode's length.
            l_done0 = enemy_done if learner == "red" else ally_done
            l_obs0 = team_obs(obs, l_names, enemy_fmt if learner == "red" else ally_fmt, l_done0)
            l_avail0 = stacked(env.get_avail_actions(state), l_names)
            l_hidden0 = jnp.reshape(l_policy._init_hstate, (n_learner, -1))
            buf = {
                "obs": jnp.zeros((max_steps,) + l_obs0.shape, l_obs0.dtype),
                "avail": jnp.zeros((max_steps,) + l_avail0.shape, l_avail0.dtype),
                "acts": jnp.zeros((max_steps, n_learner), jnp.int32),
                "hidden": jnp.zeros((max_steps,) + l_hidden0.shape, l_hidden0.dtype),
                "alive": jnp.zeros((max_steps, n_learner), bool),
            }

            def body(c):
                t, rng, obs, state, ally_done, enemy_done, ally_h, enemy_h, ret, _, buf = c
                rng, key_s, key_pi, key_enemy = jax.random.split(rng, 4)
                avail = env.get_avail_actions(state)
                ally_obs = team_obs(obs, allies, ally_fmt, ally_done)
                enemy_obs = team_obs(obs, enemies, enemy_fmt, enemy_done)
                ally_avail, enemy_avail = stacked(avail, allies), stacked(avail, enemies)
                ally_h, action = ally_policy._act(ally_h, ally_obs, ally_done, ally_avail, key_pi)
                enemy_h, enemy_action = enemy_policy._act(enemy_h, enemy_obs, enemy_done, enemy_avail, key_enemy)

                if learner == "red":
                    l_done, l_obs, l_avail, l_act, l_h = enemy_done, enemy_obs, enemy_avail, enemy_action, enemy_h
                else:
                    l_done, l_obs, l_avail, l_act, l_h = ally_done, ally_obs, ally_avail, action, ally_h
                buf = {
                    "obs": buf["obs"].at[t].set(l_obs),
                    "avail": buf["avail"].at[t].set(l_avail),
                    "acts": buf["acts"].at[t].set(l_act.astype(jnp.int32)),
                    "hidden": buf["hidden"].at[t].set(jnp.reshape(l_h, (n_learner, -1))),
                    "alive": buf["alive"].at[t].set(~l_done),
                }

                actions = {a: action[j] for j, a in enumerate(allies)}
                actions.update({a: enemy_action[k] for k, a in enumerate(enemies)})
                obs, state, rewards, dones, _ = env.step_env(key_s, state, actions)
                return (t + 1, rng, obs, state, stacked(dones, allies), stacked(dones, enemies),
                        ally_h, enemy_h, ret + rewards[l_names[0]], dones["__all__"], buf)

            def cond(c):
                return (c[0] < max_steps) & ~c[9]

            init = (jnp.int32(0), rng, obs, state, ally_done, enemy_done, ally_policy._init_hstate,
                    enemy_policy._init_hstate, jnp.float32(0.0), jnp.bool_(False), buf)
            t, _, _, state, _, _, _, _, ret, over, buf = jax.lax.while_loop(cond, body, init)
            return t, ret, over, state.unit_alive, state.unit_positions, buf

        compiled_episode = jax.jit(compiled_episode)

        def run_compiled(rng, deaths: list | None = None):
            """run_episode on the compiled path. state_seq is returned as [None] * episode length
            (only its length is used when no replay is recorded)."""
            t, ret, over, alive_now, positions, buf = jax.device_get(compiled_episode(rng))
            if deaths is not None:
                deaths.append(death_causes(env, positions, alive_now))
            t = int(t)
            won = False
            if over:
                if learner == "red":
                    won = not alive_now[:n_allies].any() and bool(alive_now[n_allies:].any())
                else:
                    won = not bool(alive_now[n_allies:].any())
            # Rows of surviving learner units, step by step in agent order, as in the loop below.
            mask = buf["alive"][:t]
            steps, agents = np.nonzero(mask)
            demos = {
                "obs": buf["obs"][:t][mask], "avail": buf["avail"][:t][mask],
                "acts": buf["acts"][:t][mask], "hidden": buf["hidden"][:t][mask],
                "agent": agents.astype(np.int32), "step": steps.astype(np.int32),
            }
            return [None] * t, bool(won), float(ret), demos

        def run_episode(rng, student=None, beta: float = 1.0, record: list | None = None,
                        deaths: list | None = None):
            if compiled and student is None and record is None:
                return run_compiled(rng, deaths)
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

                # Record only the learner's surviving units.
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
                # step_env does not reset automatically, so the state after the last step is final.
                obs, state, rewards, dones, _ = step(key_s, state, actions)
                ally_done = jnp.array([dones[a] for a in allies])
                enemy_done = jnp.array([dones[a] for a in enemies])
                ally_return += float(rewards[(enemies if learner == "red" else allies)[0]])

                if dones["__all__"]:
                    alive_now = np.asarray(state.unit_alive)
                    if deaths is not None:
                        deaths.append(death_causes(env, state.unit_positions, alive_now))
                    if learner == "red":
                        won = not alive_now[:n_allies].any() and bool(alive_now[n_allies:].any())
                    else:
                        won = not bool(alive_now[n_allies:].any())
                    if record is not None:
                        record.append(replay_export.frame(env, state))
                    break
            else:
                # Time limit reached without done (SMAX tests the limit before advancing its step
                # count); step_env does not reset, so this state is final.
                if deaths is not None:
                    deaths.append(death_causes(env, state.unit_positions, state.unit_alive))

            demos = {k: np.concatenate(v) for k, v in demos.items()}
            return state_seq, won, ally_return, demos

        return run_episode

    # -----------------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------------

    def evaluate(self, run_dir: Path):
        """Evaluate the learner's policy from run_dir and write summary.json, demonstrations and
        replays to <run>/eval (against the run's own opponent: the heuristic for blue, the training FSM
        for red) or to <run>/eval_vs_<opponent> (see run_dirs.py). Wins, returns and demonstrations
        are the learner's."""
        cfg = self.sim_config
        alg = self.learner.model_config.ALG
        # Red evaluated against a trained blue network (two-team environment) instead of the FSM.
        blue_net = self.red_training and self.blue_is_network
        # Blue evaluated against a loaded red team instead of the heuristic.
        loaded_enemy = self.red.is_learned and not self.red_training
        # Opponent name, recorded in the summary and replays and used for eval_vs_<opponent>:
        # blue-qmix (teacher network), red-vdn (network trained as red), blue-qmix-fsm-h5o4 (FSM).
        red_cfg, blue_cfg = self.red.model_config, self.blue.model_config
        if self.red_training:
            enemy_alg = self.red_opponent()
        elif loaded_enemy and red_cfg.ALG == "fsm":
            enemy_alg = run_dirs.fsm_opponent(run_dirs.student_dir_of(red_cfg.FSM_PATH)) \
                if red_cfg.FSM_PATH and run_dirs.student_dir_of(red_cfg.FSM_PATH) else "fsm"
        elif loaded_enemy:
            enemy_alg = run_dirs.network_opponent(red_cfg.RUN_TEAM or "blue", red_cfg.ALG)
        else:
            enemy_alg = "heuristic"
        # <run>/eval holds the evaluation against the run's own opponent (read by distillation and the
        # viewer); evaluations against other opponents are stored separately. For red, the own
        # opponent is the vs-<opponent> of its folder (the FSM, the teacher or the heuristic).
        if self.red_training:
            other = run_dirs.parse_path(run_dir).get("opponent") != enemy_alg
        else:
            other = loaded_enemy
        eval_dir = run_dir / run_dirs.eval_folder(enemy_alg if other else None)
        if cfg.EVAL_MAX_STEPS:
            # A different time limit is a different game: kept apart from the default evaluation.
            eval_dir = eval_dir.with_name(f"{eval_dir.name}_steps{cfg.EVAL_MAX_STEPS}")
        eval_dir.mkdir(parents=True, exist_ok=True)
        if blue_net:
            print(f"Evaluating red run {run_dir} against the blue {self.blue.model_config.ALG} network "
                  f"(results in {eval_dir.name}/)")
        elif self.red_training:
            print(f"Evaluating red run {run_dir} against blue {enemy_alg} (results in {eval_dir.name}/)")
        else:
            print(f"Evaluating run {run_dir} against the {enemy_alg} enemy")

        env = self.make_env(evaluation=True)
        if self.red_training:
            # Red's trained network on FSMAllySMAX, whose agents are the red units.
            policy = self.red.load_policy(
                env, self.train_config(), cfg.MAP_NAME, run_id=run_dir.name, greedy=cfg.GREEDY,
                run_team="red",
            )
        else:
            policy = self.blue.load_policy(
                env, self.train_config(), cfg.MAP_NAME, run_id=run_dir.name, greedy=cfg.GREEDY,
                fsm=self.blue_fsm_controller, run_team="blue",
            )
        enemy_policy = None
        if loaded_enemy:
            enemy_policy = self.red.load_policy(
                env, self.red_train_config(), cfg.MAP_NAME,
                run_id=self.red.model_config.RUN_ID, greedy=cfg.GREEDY, fsm=self.red_fsm_controller,
            )
        if blue_net:
            # Blue's trained network, selected by RUN_ID and RUN_TEAM in .blue_env.
            blue_policy_cfg = PolicyConfiguration.for_alg(
                blue_cfg.ALG, blue_cfg.RUN_TEAM or "blue").train_config(cfg.model_dump())
            blue_policy = self.blue.load_policy(
                env, blue_policy_cfg, cfg.MAP_NAME, run_id=blue_cfg.RUN_ID, greedy=cfg.GREEDY,
            )
            run_episode = self._make_two_team_runner(env, blue_policy, policy, learner="red")
        else:
            run_episode = self.make_episode_runner(env, policy, enemy_policy)
        print("Compiling the policy and environment; the first episode takes 10-30 s...")

        started = run_dirs.now()
        all_demos, all_won, returns, lengths, all_deaths = [], [], [], [], []
        for i, key in enumerate(jax.random.split(jax.random.PRNGKey(cfg.SEED), cfg.EPISODES)):
            # Save the first REPLAY_EPISODES episodes as replays.
            record = [] if i < cfg.REPLAY_EPISODES else None
            deaths = []
            state_seq, won, ally_return, demos = run_episode(key, record=record, deaths=deaths)
            all_deaths.append(deaths[0])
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

            d = deaths[0]
            print(
                f"episode {i + 1:4d} | steps {len(state_seq):3d} | {'won ' if won else 'lost'} "
                f"| return {ally_return:.3f} | win_rate so far {np.mean(all_won):.3f} "
                f"| deaths wall/combat blue {d['blue']['wall']}/{d['blue']['combat']} "
                f"red {d['red']['wall']}/{d['red']['combat']}"
            )

        wins = int(np.sum(all_won))
        team = "red " if self.red_training else ""
        print(f"\n{team}{alg.upper()} on {cfg.MAP_NAME}: won {wins}/{cfg.EPISODES} ({wins / cfg.EPISODES:.3f})")

        summary = {
            "run_id": run_dir.name, "alg": alg, "team": cfg.TRAIN_TEAM, "enemy": enemy_alg,
            **({"blue_fsm": run_dirs.display_path(self.blue_fsm().path)} if self.red_training and self.blue_kind == "fsm" else {}),
            **({"enemy_run": run_dirs.display_path(self.red.run_dir)} if loaded_enemy and self.red.run_dir else {}),
            **({"opponent_run": run_dirs.display_path(self.blue.run_dir)} if blue_net else {}),
            "map": cfg.MAP_NAME,
            "started": started, "finished": run_dirs.now(),
            "episodes": cfg.EPISODES, "seed": cfg.SEED, "greedy": cfg.GREEDY,
            "max_steps": int(env.max_steps),
            "wins": wins, "win_rate": wins / cfg.EPISODES,
            "mean_return": float(np.mean(returns)), "mean_episode_length": float(np.mean(lengths)),
            # Games that reached the time limit with units alive on both sides (counted as losses).
            "games_at_step_limit": sum(d["blue"]["alive"] > 0 and d["red"]["alive"] > 0 for d in all_deaths),
            # How units died, summed over all games (blue = SMAX allies, red = enemies); see
            # utils.death_causes. Per-game counts are in demos.npz (episode_<team>_<cause>).
            "deaths": {
                team: {
                    **{cause: sum(d[team][cause] for d in all_deaths) for cause in ("wall", "combat", "alive")},
                    "games_with_wall_death": sum(d[team]["wall"] > 0 for d in all_deaths),
                }
                for team in ("blue", "red")
            },
            "replays": min(cfg.REPLAY_EPISODES, cfg.EPISODES),
            "demos": bool(cfg.SAVE_DEMOS),
        }
        run_dirs.write_json(eval_dir / "summary.json", summary)
        print(f"Saved the evaluation summary to {eval_dir / 'summary.json'}")

        if cfg.SAVE_DEMOS:
            demos_path = eval_dir / Path(run_dirs.DEMOS).name  # demos.npz
            stacked = stack_demos(all_demos)
            stacked["episode_won"] = np.array(all_won)
            for team in ("blue", "red"):
                for cause in ("wall", "combat", "alive"):
                    stacked[f"episode_{team}_{cause}"] = np.array([d[team][cause] for d in all_deaths], dtype=np.int32)
            stacked.update(demo_names(env, stacked))
            np.savez_compressed(demos_path, **stacked)
            print(f"Saved {len(stacked['acts'])} expert (obs, action) pairs to {demos_path}")

    # -----------------------------------------------------------------------
    # Runs
    # -----------------------------------------------------------------------

    def resolve_run(self) -> Path:
        """Return the run folder to evaluate: RUN_ID; otherwise the newest run with trained weights
        (for red against the blue FSM, the newest run against that FSM); otherwise, for blue only,
        legacy weights imported into a new run."""
        cfg = self.sim_config
        alg = self.learner.model_config.ALG
        # Against a blue network, the newest red run against any opponent (unless RUN_ID is set).
        opponent = self.red_opponent() if self.red_training and not self.blue_is_network else None
        run_dir = run_dirs.find_run(cfg.MAP_NAME, self.learner_team, alg, cfg.RUN_ID, opponent=opponent)
        if run_dir is None and not self.red_training:
            run_dir = run_dirs.import_legacy_run(cfg.MAP_NAME, alg)
        if run_dir is None or not (run_dir / run_dirs.WEIGHTS).exists():
            where = run_dir or run_dirs.alg_dir(cfg.MAP_NAME, self.learner_team, alg)
            raise FileNotFoundError(f"No trained weights for {alg} on {cfg.MAP_NAME} in {where}. Train them first (TRAIN=True).")
        return run_dir

    def train_run(self) -> Path:
        """Train the learner's policy in a new run folder.

        Writes <run>/run.json and train/{weights.safetensors, metrics.csv}, where the run is
        output/<MAP>/blue/<ALG>/<time>[_<RUN_LABEL>] or, for red,
        output/<MAP>/red/<ALG>/vs-<blue>/<time>[_<RUN_LABEL>], where <blue> is the FSM, the teacher
        or the heuristic (see red_opponent and run_dirs.py).
        """
        if self.red_training:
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
        if self.red_training:
            self.blue_controller()  # load blue (and, for a teacher, its run folder) before the run starts
        run_dir = run_dirs.create_run_directory(
            cfg.MAP_NAME, self.learner_team, alg, cfg.RUN_LABEL,
            opponent=self.red_opponent() if self.red_training else None,
        )
        print(f"Run folder: {run_dir}")

        run_dirs.write_run_json(run_dir, {
            "map": cfg.MAP_NAME, "alg": alg, "team": cfg.TRAIN_TEAM, "label": cfg.RUN_LABEL,
            "status": "training", "started": run_dirs.now(), "jaxmarl_commit": run_dirs.jaxmarl_commit(),
            **({"blue_opponent": self.red_opponent()} if self.red_training else {}),
            **({"blue_fsm": run_dirs.display_path(self.blue_fsm().path)}
               if self.red_training and self.blue_kind == "fsm" else {}),
            **({"blue_run": run_dirs.display_path(self.blue.run_dir)}
               if self.red_training and self.blue_kind == "network" else {}),
            # Policy settings file the run was trained with (e.g. policy/policy_config/envs/vdn/.red_vdn_env).
            **({"policy_env_file": run_dirs.display_path(self.policy_config.source)} if self.policy_config.source else {}),
            "config": self.train_config(),
        })
        try:
            _, final_win_rate = self.trainer.train_and_save(run_dir)
        except BaseException:
            run_dirs.write_run_json(run_dir, {"status": "failed", "finished": run_dirs.now()})
            raise
        run_dirs.write_run_json(run_dir, {
            "status": "trained", "finished": run_dirs.now(), "final_win_rate": final_win_rate,
            **(self.trainer.best or {}),
        })
        return run_dir

    def run(self) -> Path | None:
        """Train and/or evaluate the learner's policy according to TRAIN and EVALUATE.

        Returns:
            The run folder trained or evaluated (None if neither TRAIN nor EVALUATE is set)."""
        run_dir = self.train_run() if self.sim_config.TRAIN else None
        if self.sim_config.EVALUATE:
            run_dir = run_dir or self.resolve_run()
            self.evaluate(run_dir)
        return run_dir


if __name__ == "__main__":
    Simulation().run()
