import jax
import numpy as np

from baselines.IPPO.ippo_rnn_smax import ActorCriticRNN, ScannedRNN
from baselines.QLearning import iql_rnn, pqn_vdn_rnn, shaq, transf_qmix

from simulation.utils import masked_argmax


class Policy:
    """A controller for one team: maps the team's observations to one action per unit.

    Subclasses implement build(), which returns (initial hidden state, act function) with
    act(hstate, obs_batch, done_batch, avail_batch, key) -> (hstate, actions). The act function
    is pure, so it can be jitted. This class keeps the hidden state between calls.

    Arguments shared by every subclass:
        cfg: the algorithm's settings with the prefix stripped (HIDDEN_SIZE, not QL_HIDDEN_SIZE),
            as SimulationConfiguration.train_config() produces them.
        env: the SMAX environment.
        params: the trained network parameters (see PARAM_GETTERS in utils.py).
        greedy: take the most likely action instead of sampling. Only IPPO samples; the
            Q-learning policies are always greedy.
        agents: the names of the units this policy controls. Defaults to env.agents; pass the
            enemy team's names to drive that side. The action count is read from the first one.
    """

    # False for policies that run in numpy and can't be jitted (the FSM)
    jittable = True

    def __init__(self, cfg: dict, env, params: dict, greedy: bool = True, agents: list[str] | None = None):
        agents = list(env.agents if agents is None else agents)
        self.agents = agents
        self._init_hstate, act = self.build(cfg, env, params, greedy, agents)
        self._act = jax.jit(act) if self.jittable else act
        self.reset()

    def build(self, cfg: dict, env, params: dict, greedy: bool, agents: list[str]):
        """Returns (initial hidden state, act function)."""
        raise NotImplementedError

    def reset(self):
        """Start a new episode: return every unit to the initial hidden state."""
        self.hstate = self._init_hstate

    def act(self, obs_batch, done_batch, avail_batch, key):
        """One action per unit. obs_batch, done_batch and avail_batch are stacked in agent order."""
        self.hstate, action = self._act(self.hstate, obs_batch, done_batch, avail_batch, key)
        return action


class RNNQPolicy(Policy):
    """IQL, VDN and QMIX, which share the same RNNQNetwork agent."""

    def build(self, cfg: dict, env, params: dict, greedy: bool, agents: list[str]):
        network = iql_rnn.RNNQNetwork(
            action_dim=env.action_space(agents[0]).n, hidden_dim=cfg["HIDDEN_SIZE"]
        )
        hstate = iql_rnn.ScannedRNN.initialize_carry(cfg["HIDDEN_SIZE"], len(agents), 1)  # (agents, 1, hs)

        def act(hstate, obs_batch, done_batch, avail_batch, key):
            # Applied per agent as in training: (agents, time=1, batch=1, ...)
            hstate, q_vals = jax.vmap(network.apply, in_axes=(None, 0, 0, 0))(
                params, hstate, obs_batch[:, None, None], done_batch[:, None, None]
            )
            return hstate, masked_argmax(q_vals[:, 0, 0], avail_batch)

        return hstate, act


class IPPOPolicy(Policy):
    """The trained IPPO ActorCriticRNN."""

    def build(self, cfg: dict, env, params: dict, greedy: bool, agents: list[str]):
        network = ActorCriticRNN(env.action_space(agents[0]).n, config=cfg)
        hstate = ScannedRNN.initialize_carry(len(agents), cfg["GRU_HIDDEN_DIM"])

        def act(hstate, obs_batch, done_batch, avail_batch, key):
            # Time axis of 1 as in training: (1, num_agents, ...)
            hstate, pi, _ = network.apply(
                params, hstate, (obs_batch[None], done_batch[None], avail_batch)
            )
            action = pi.mode()[0] if greedy else pi.sample(seed=key)[0]
            return hstate, action

        return hstate, act


class TransfQMIXPolicy(Policy):
    """TransfQMIX's transformer agent. params holds "params" and "batch_stats"."""

    def build(self, cfg: dict, env, params: dict, greedy: bool, agents: list[str]):
        agent = transf_qmix.TransformerAgentSmax(
            action_dim=env.action_space(agents[0]).n,
            hidden_dim=cfg["AGENT_HIDDEN_DIM"],
            init_scale_emb=cfg["AGENT_INIT_SCALE"],
            init_scale_transf=cfg["AGENT_INIT_SCALE"],
            init_scale_q=cfg["AGENT_INIT_SCALE"],
            transf_num_layers=cfg["AGENT_TRANSF_NUM_LAYERS"],
            transf_num_heads=cfg["AGENT_TRANSF_NUM_HEADS"],
            transf_dim_feedforward=cfg["AGENT_TRANSF_DIM_FF"],
            use_fast_attention=cfg["USE_FAST_ATTENTION"],
            scale_inputs=cfg["SCALE_INPUTS"],
            relu_emb=cfg["EMBEDDER_USE_RELU"],
            transf_dropout_prob=0.0,
            deterministic=True,
        )
        hstate = transf_qmix.ScannedTransformer.initialize_carry(
            cfg["AGENT_HIDDEN_DIM"], len(agents), 1
        )  # (agents, 1, hs)

        def act(hstate, obs_batch, done_batch, avail_batch, key):
            # Agents batched together as in training: obs (time=1, agents, entities, features)
            hstate, q_vals = agent.apply(
                params, hstate, (obs_batch[None], done_batch[None]), train=False
            )  # q_vals: (time=1, agents, 1, n_actions)
            return hstate, masked_argmax(q_vals[0, :, 0], avail_batch)

        return hstate, act


class SHAQPolicy(Policy):
    """SHAQ's AgentRNN, with or without parameter sharing."""

    def build(self, cfg: dict, env, params: dict, greedy: bool, agents: list[str]):
        agent = shaq.AgentRNN(
            action_dim=env.action_space(agents[0]).n,
            hidden_dim=cfg["AGENT_HIDDEN_DIM"],
            init_scale=cfg["AGENT_INIT_SCALE"],
        )

        if cfg["PARAMETERS_SHARING"]:
            hstate = shaq.ScannedRNN.initialize_carry(cfg["AGENT_HIDDEN_DIM"], len(agents))

            def act(hstate, obs_batch, done_batch, avail_batch, key):
                # One network with agents batched together: (time=1, agents, ...)
                hstate, q_vals = agent.apply(params, hstate, (obs_batch[None], done_batch[None]))
                return hstate, masked_argmax(q_vals[0], avail_batch)

        else:
            hstate = shaq.ScannedRNN.initialize_carry(cfg["AGENT_HIDDEN_DIM"], len(agents), 1)

            def act(hstate, obs_batch, done_batch, avail_batch, key):
                # Separate params per agent, vmapped: (agents, time=1, batch=1, ...)
                hstate, q_vals = jax.vmap(agent.apply)(
                    params, hstate, (obs_batch[:, None, None], done_batch[:, None, None])
                )
                return hstate, masked_argmax(q_vals[:, 0, 0], avail_batch)

        return hstate, act


class PQNVDNPolicy(Policy):
    """PQN-VDN's QNetwork. params holds both "params" and "batch_stats"."""

    def build(self, cfg: dict, env, params: dict, greedy: bool, agents: list[str]):
        network = pqn_vdn_rnn.QNetwork(
            action_dim=env.action_space(agents[0]).n,
            hidden_size=cfg["HIDDEN_SIZE"],
            num_layers=cfg["NUM_LAYERS"],
            norm_input=cfg["NORM_INPUT"],
            norm_type=cfg["NORM_TYPE"],
        )
        hstate = pqn_vdn_rnn.ScannedRNN.initialize_carry(cfg["HIDDEN_SIZE"], len(agents), 1)

        def act(hstate, obs_batch, done_batch, avail_batch, key):
            # Applied per agent, with batch norm in inference mode (train=False)
            hstate, q_vals = jax.vmap(network.apply, in_axes=(None, 0, 0, 0, None))(
                params, hstate, obs_batch[:, None, None], done_batch[:, None, None], False
            )
            return hstate, masked_argmax(q_vals[:, 0, 0], avail_batch)

        return hstate, act


class FSMControllerPolicy(Policy):
    """Adapts an extracted FSM (fsm_distillation.qbn_fsm.FSMPolicy, or any object with reset()
    and __call__(obs_batch, avail_batch) -> actions) to the Policy interface.

    The FSM keeps its own per-unit state, so there is no hidden state here (hstate is None) and
    it runs in numpy, not under jit. The done flags and the key are not used: a dead unit's
    action is ignored by the environment.
    """

    jittable = False

    def __init__(self, fsm):
        self.fsm = fsm
        self._init_hstate = None
        self._act = self._fsm_act
        self.reset()

    def _fsm_act(self, hstate, obs_batch, done_batch, avail_batch, key):
        return None, self.fsm(np.asarray(obs_batch), np.asarray(avail_batch))

    def reset(self):
        super().reset()
        self.fsm.reset()


POLICY_CLASSES = {
    "ippo": IPPOPolicy,
    "iql": RNNQPolicy,
    "vdn": RNNQPolicy,
    "qmix": RNNQPolicy,
    "pqn_vdn": PQNVDNPolicy,
    "transf_qmix": TransfQMIXPolicy,
    "shaq": SHAQPolicy,
}


def make_policy(policy_type: str, cfg: dict, env, params, greedy: bool = True,
                agents: list[str] | None = None) -> Policy:
    """Build the policy for policy_type: an algorithm name from POLICY_CLASSES, or "fsm".

    For "fsm", params is the FSM object itself, and cfg, env, greedy and agents are not used.
    """
    if policy_type == "fsm":
        return FSMControllerPolicy(params)
    return POLICY_CLASSES[policy_type](cfg, env, params, greedy, agents)
