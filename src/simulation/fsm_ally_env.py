"""SMAX with the blue team controlled by a fixed policy, for training the red team against it.

The blue team (SMAX allies) is controlled by one of three controllers, all compiled into the
training loop:

    JaxMMNFSM            an FSM extracted with METHOD=qbn and QBN_MMN=True (fsm_distillation/mmn.py)
    TeacherController    the trained teacher network itself (red "oracle" baseline)
    HeuristicController  SMAX's scripted policy, playing blue (red "naive" baseline): attack the
                         closest enemy in range, otherwise advance

The red team (SMAX enemies) is exposed as the environment's agents, so JaxMARL's trainers learn red
exactly as they learn blue against the heuristic.

The FSM runs as its Moore machine network (MMN), ported to JAX so that it can be part of the
compiled training loop. This is the same machine as the extracted table, which only lists the
transitions observed on the training data (MMNPolicy computes missing ones with the MMN).
Each step, for each blue unit:

    symbol = obs QBN encoder(obs)                 next state = hidden QBN encoder(GRU(h, ô))
    h      = hidden QBN decoder(current state)    action     = best legal action of the expert's
    ô      = obs QBN decoder(symbol)                           Q head on hidden decoder(next state)

Blue must remain SMAX's ally side, on which the FSM was trained: SMAX gives the second team its own
observation order but does not mirror movement, so the FSM would move in the wrong directions as red.
"""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
from flax.struct import dataclass
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.environments.smax.heuristic_enemy import create_heuristic_policy, get_heuristic_policy_initial_state
from jaxmarl.environments.smax.smax_env import SMAX
from jaxmarl.wrappers.baselines import SMAXLogEnvState, SMAXLogWrapper

import run_dirs


def find_fsm_file(path: str | Path) -> Path:
    """Return the _qbn.pt file of an extracted FSM. path is the file or its student folder, absolute
    or relative to src/ or rl_fsm/ (e.g. output/3m/blue/vdn/<run>/students/qbn-h5o4/<student>)."""
    p = run_dirs.resolve_run_path(path)
    if p.is_dir():
        found = sorted(p.glob("*_qbn.pt"))
        if len(found) != 1:
            raise FileNotFoundError(f"Expected one *_qbn.pt in {p}, found {len(found)}")
        p = found[0]
    if not p.exists():
        raise FileNotFoundError(f"No FSM at {p}")
    return p


class JaxMMNFSM:
    """An extracted FSM (its fine-tuned MMN from <student>/<...>_qbn.pt) as pure JAX functions."""

    def __init__(self, path: str | Path):
        import torch  # only to read the checkpoint

        self.path = find_fsm_file(path)
        saved = torch.load(self.path, map_location="cpu", weights_only=False)
        if "mmn" not in saved:
            raise ValueError(
                f"{self.path} is a table-method FSM (QBN_MMN=False). Only MMN FSMs can be run in JAX; "
                "extract one with QBN_MMN=True."
            )
        # Checkpoints saved before QBN_QUANTISER existed use tanh.
        self.quantiser = saved.get("quantiser", "tanh")
        if self.quantiser not in ("tanh", "koul"):
            raise ValueError(f"{self.path} uses an unknown quantiser {self.quantiser!r}")
        # What the observation QBN quantises; checkpoints saved before QBN_OBS_INPUT existed use raw.
        self.obs_input = saved.get("obs_input", "raw")
        if self.obs_input not in ("raw", "features"):
            raise ValueError(f"{self.path} uses an unknown observation input {self.obs_input!r}")
        sd = {k: v.detach().cpu().numpy() for k, v in saved["mmn"].items()}

        def dense(name):  # torch Linear (out, in) -> x @ W + b
            return jnp.asarray(sd[f"{name}.weight"].T), jnp.asarray(sd[f"{name}.bias"])

        self.params = {
            "embed": dense("expert.embed"),
            "gate_i": dense("expert.gate_i"),
            "gate_h": dense("expert.gate_h"),
            "head": dense("expert.head"),
            "h_enc0": dense("hidden_qbn.encoder.0"), "h_enc2": dense("hidden_qbn.encoder.2"),
            "h_dec0": dense("hidden_qbn.decoder.0"), "h_dec2": dense("hidden_qbn.decoder.2"),
            "o_enc0": dense("obs_qbn.encoder.0"), "o_enc2": dense("obs_qbn.encoder.2"),
            "o_dec0": dense("obs_qbn.decoder.0"), "o_dec2": dense("obs_qbn.decoder.2"),
        }
        self.obs_dim = sd["expert.embed.weight"].shape[1]
        self.hidden_dim = sd["expert.embed.weight"].shape[0]
        self.n_actions = sd["expert.head.weight"].shape[0]

    # The MMN, as in mmn.MMN, TorchRNNQ and qbn_fsm.QBN.

    def _dense(self, name, x):
        w, b = self.params[name]
        return x @ w + b

    def _encode(self, prefix, x):
        # qbn_fsm.ternary without its straight-through gradient.
        x = self._dense(f"{prefix}_enc2", jnp.tanh(self._dense(f"{prefix}_enc0", x)))
        soft = jnp.tanh(x)
        if self.quantiser == "koul":
            soft = 1.5 * soft + 0.5 * jnp.tanh(-3 * x)
        return jnp.round(soft)

    def _decode_hidden(self, code):
        return jnp.tanh(self._dense("h_dec2", jnp.tanh(self._dense("h_dec0", code))))

    def _decode_obs(self, code):
        return self._dense("o_dec2", jnp.tanh(self._dense("o_dec0", code)))

    def _features(self, obs):
        return jax.nn.relu(self._dense("embed", obs))

    def _gru(self, h, features):
        """Flax GRUCell, as ported in TorchRNNQ.gru (the hr and hz biases in gate_h are zero)."""
        ir, iz, in_ = jnp.split(self._dense("gate_i", features), 3, axis=-1)
        hr, hz, hn = jnp.split(self._dense("gate_h", h), 3, axis=-1)
        r, z = jax.nn.sigmoid(ir + hr), jax.nn.sigmoid(iz + hz)
        n = jnp.tanh(in_ + r * hn)
        return (1 - z) * n + z * h

    # Blue controller interface (see FSMAllySMAX): needs_key, bind, initial_state, act.
    needs_key = False

    def bind(self, smax: SMAX):
        """Called once by FSMAllySMAX with its SMAX environment; the FSM needs nothing from it."""

    def initial_state(self, n_units: int) -> jax.Array:
        """Return each unit's start state, the code of the teacher's zero memory: (n_units, latent)."""
        return self._encode("h", jnp.zeros((n_units, self.hidden_dim)))

    def act(self, env: "FSMAllySMAX", state, smax_state, key):
        """Return (next FSM states, actions) for the blue units in smax_state."""
        x, avail, _ = env.teacher_inputs(smax_state)
        return self.step(state, x, avail)

    def step(self, state, obs, avail):
        """Advance the FSM by one step for every unit.

        Args:
            obs: (n, obs_dim) in the teacher's format (observation plus one-hot unit ID; zeros for
                dead units).
            avail: (n, n_actions) legal-action mask.

        Returns:
            tuple: (next state codes, actions), each unit's highest-Q legal action in its next state.
        """
        # As in mmn.MMN.encode_obs and step_codes.
        if self.obs_input == "features":
            features = self._decode_obs(self._encode("o", self._features(obs)))
        else:
            features = self._features(self._decode_obs(self._encode("o", obs)))
        nxt = self._encode("h", self._gru(self._decode_hidden(state), features))
        q = self._dense("head", self._decode_hidden(nxt))
        q = jnp.where(avail.astype(bool), q, -1e9)
        return nxt, jnp.argmax(q, axis=-1).astype(jnp.int32)


class TeacherController:
    """Blue controlled by its trained teacher network (iql, vdn or qmix), for the red oracle
    baseline. policy is the teacher's policy.RNNQPolicy, built for the blue units of an SMAX
    environment on the same map; its state is the GRU memory of each unit."""

    needs_key = False

    def __init__(self, policy, run_dir):
        self.policy = policy
        self.run_dir = run_dir

    def bind(self, smax: SMAX):
        pass

    def initial_state(self, n_units: int):
        return self.policy._init_hstate

    def act(self, env: "FSMAllySMAX", state, smax_state, key):
        x, avail, alive = env.teacher_inputs(smax_state)
        # As in training and in the two-team evaluation: a dead unit's done flag is set, which
        # resets its memory; its action is ignored by SMAX.
        state, actions = self.policy._act(state, x, ~alive, avail, key)
        return state, actions.astype(jnp.int32)


class HeuristicController:
    """Blue controlled by SMAX's scripted policy (heuristic_enemy.create_heuristic_policy with
    team 0), for the red naive baseline: each unit attacks an enemy in range (the closest, with
    attack_mode="closest"), and otherwise moves towards a visible enemy or the enemy's half."""

    needs_key = True

    def __init__(self, attack_mode: str = "closest", shoot: bool = True):
        self.attack_mode = attack_mode
        self.shoot = shoot
        self.policy = None

    def bind(self, smax: SMAX):
        self.policy = create_heuristic_policy(smax, 0, shoot=self.shoot, attack_mode=self.attack_mode)

    def initial_state(self, n_units: int):
        return jax.tree.map(lambda *xs: jnp.stack(xs), *([get_heuristic_policy_initial_state()] * n_units))

    def act(self, env: "FSMAllySMAX", state, smax_state, key):
        # The heuristic reads the unit-list observation, as HeuristicEnemySMAX gives the red team.
        obs = env._env.get_obs_unit_list(smax_state)
        x = jnp.stack([obs[a] for a in env.ally_agents])
        actions, state = jax.vmap(self.policy)(jax.random.split(key, env.num_allies), state, x)
        return state, actions.astype(jnp.int32)


@dataclass
class State:
    state: ...        # SMAX state
    blue_state: ...   # the blue controller's state: FSM state codes, GRU memory or heuristic state


class FSMAllySMAX(MultiAgentEnv):
    """SMAX in which a fixed controller (an FSM, the teacher or the heuristic; see the module
    docstring) plays blue (allies) and the agents are red (enemies).

    Same interface as HeuristicEnemySMAX with the roles reversed: observations, actions, rewards
    and dones belong to the red units. "SMAX" in the class name makes JaxMARL's CTRolloutManager
    apply its SMAX handling (world_state, available actions). infos["red_won"] indicates whether
    red won on this step; use RedWinLogWrapper rather than SMAXLogWrapper, which infers wins from
    rewards >= 1.

    Approach shaping (shaping > 0, training only): each red unit's reward receives the
    potential-based term F = gamma * phi(s') - phi(s), where phi(s) = -shaping * (mean distance from
    surviving red units to the nearest surviving blue unit) / map width, and phi = 0 at episode end.
    The terms telescope to -phi(s_0), so all returns shift by the same constant and the optimal
    policy is unchanged (Ng, Harada & Russell, 1999). gamma must equal the learner's discount factor.
    """

    def __init__(self, blue, shaping: float = 0.0, gamma: float = 0.99, **env_kwargs):
        self._env = SMAX(**env_kwargs)
        self.blue = blue
        blue.bind(self._env)
        self.shaping = float(shaping)
        self.gamma = float(gamma)
        self.num_allies = self._env.num_allies
        self.num_enemies = self._env.num_enemies
        self.num_agents = self.num_enemies
        self.ally_agents = [f"ally_{i}" for i in range(self.num_allies)]
        self.agents = [f"enemy_{i}" for i in range(self.num_enemies)]
        self.enemy_agents = self.agents
        self.all_agents = self.ally_agents + self.agents
        self.observation_spaces = {a: self._env.observation_spaces[a] for a in self.agents}
        self.action_spaces = {a: self._env.action_spaces[a] for a in self.agents}

        # The FSM expects its teacher's input format: the observation plus a one-hot unit ID.
        expected = self._env.observation_spaces[self.ally_agents[0]].shape[0] + self.num_allies
        if isinstance(blue, JaxMMNFSM) and (
                blue.obs_dim != expected or blue.n_actions != self._env.action_spaces[self.ally_agents[0]].n):
            raise ValueError(
                f"The FSM {blue.path} expects observations of size {blue.obs_dim} and {blue.n_actions} "
                f"actions, but blue's are {expected} and {self._env.action_spaces[self.ally_agents[0]].n} "
                "on this map. Use the map (and ENV_KWARGS) the FSM was extracted on."
            )
        self._ally_ids = jnp.eye(self.num_allies)

    def __getattr__(self, name: str):
        return getattr(self._env, name)

    def _red_obs(self, obs):
        out = {a: obs[a] for a in self.agents}
        out["world_state"] = obs["world_state"]
        return out

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        obs, state = self._env.reset(key)
        return self._red_obs(obs), State(state=state, blue_state=self.blue.initial_state(self.num_allies))

    def teacher_inputs(self, smax_state):
        """Return the blue units' inputs in the teacher's format: (observations plus one-hot unit
        ID, zeros for dead units, as in CTRolloutManager during training; legal-action masks;
        alive flags)."""
        obs = self._env.get_obs(smax_state)
        avail = self._env.get_avail_actions(smax_state)
        alive = smax_state.unit_alive[: self.num_allies]
        x = jnp.stack([obs[a].ravel() for a in self.ally_agents])
        x = jnp.concatenate([x, self._ally_ids], axis=-1)
        x = jnp.where(alive[:, None], x, 0.0)
        return x, jnp.stack([avail[a] for a in self.ally_agents]), alive

    def blue_actions(self, state: State, key=None):
        """Return the blue controller's step in this state: (next controller state, actions)."""
        return self.blue.act(self, state.blue_state, state.state, key)

    def potential(self, smax_state) -> jax.Array:
        """Return the shaping potential phi(s): -shaping * mean distance (surviving red to nearest
        surviving blue) / map width, or 0 if either side has no units left."""
        nb = self.num_allies
        pos, alive = smax_state.unit_positions, smax_state.unit_alive
        blue_alive, red_alive = alive[:nb], alive[nb:]
        dist = jnp.linalg.norm(pos[nb:, None] - pos[None, :nb], axis=-1)
        nearest = jnp.where(blue_alive[None], dist, jnp.inf).min(axis=-1)
        mean = jnp.sum(jnp.where(red_alive, nearest, 0.0)) / jnp.maximum(red_alive.sum(), 1)
        some = blue_alive.any() & red_alive.any()
        return jnp.where(some, -self.shaping * mean / self._env.map_width, 0.0)

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key, state: State, actions):
        key_blue = None
        if self.blue.needs_key:
            # Only the heuristic is stochastic; the FSM and the teacher leave the key unchanged.
            key, key_blue = jax.random.split(key)
        blue_state, blue = self.blue_actions(state, key_blue)
        red = jnp.array([actions[a] for a in self.agents]).astype(jnp.int32)
        movement, attack = self._env._decode_discrete_actions(jnp.concatenate([blue, red]))
        obs, smax_state, rewards, dones, infos = self._env.step_env_no_decode(
            key, state.state, (movement, attack)
        )
        done = dones["__all__"]
        alive = smax_state.unit_alive
        red_won = done & ~alive[: self.num_allies].any() & alive[self.num_allies :].any()
        red_rewards = {a: rewards[a] for a in self.agents}
        if self.shaping:
            # phi = 0 at episode end, so the terms telescope exactly.
            bonus = self.gamma * jnp.where(done, 0.0, self.potential(smax_state)) - self.potential(state.state)
            red_rewards = {a: r + bonus for a, r in red_rewards.items()}
        red_dones = {a: dones[a] for a in self.agents}
        red_dones["__all__"] = done
        infos = {**infos, "red_won": jnp.full((self.num_agents,), red_won, dtype=jnp.float32)}
        return (
            self._red_obs(obs),
            State(state=smax_state, blue_state=blue_state),
            red_rewards,
            red_dones,
            infos,
        )

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: State):
        avail = self._env.get_avail_actions(state.state)
        return {a: avail[a] for a in self.agents}

    def get_obs(self, state: State):
        obs = self._env.get_obs(state.state)
        return {a: obs[a] for a in self.agents}

    def get_world_state(self, state: State):
        return self._env.get_world_state(state.state)

    def is_terminal(self, state: State):
        return self._env.is_terminal(state.state)


class RedWinLogWrapper(SMAXLogWrapper):
    """SMAXLogWrapper for FSMAllySMAX: an episode is won when red wins it (infos["red_won"], from
    surviving units) rather than when the final reward is >= 1, which shaping can alter."""

    @partial(jax.jit, static_argnums=(0,))
    def step(self, key, state: SMAXLogEnvState, action):
        obs, env_state, reward, done, info = self._env.step(key, state.env_state, action)
        ep_done = done["__all__"]
        new_episode_return = state.episode_returns + self.stack_agent_values(reward)
        new_episode_length = state.episode_lengths + 1
        new_won_episode = info["red_won"]
        state = SMAXLogEnvState(
            env_state=env_state,
            won_episode=new_won_episode * (1 - ep_done),
            episode_returns=new_episode_return * (1 - ep_done),
            episode_lengths=new_episode_length * (1 - ep_done),
            returned_episode_returns=state.returned_episode_returns * (1 - ep_done) + new_episode_return * ep_done,
            returned_episode_lengths=state.returned_episode_lengths * (1 - ep_done) + new_episode_length * ep_done,
            returned_won_episode=state.returned_won_episode * (1 - ep_done) + new_won_episode * ep_done,
        )
        if self.replace_info:
            info = {}
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["returned_won_episode"] = state.returned_won_episode
        info["returned_episode"] = jnp.full((self._env.num_agents,), ep_done)
        return obs, state, reward, done, info
