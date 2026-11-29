
import sys
from pathlib import Path

# Make comp_5801_project/src and JaxMARL/baselines importable regardless of the working directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "JaxMARL"))

import jax
import jax.numpy as jnp
from baselines.IPPO.ippo_rnn_smax import ActorCriticRNN, ScannedRNN, make_train
from baselines.QLearning import iql_rnn, pqn_vdn_rnn, qmix_rnn, shaq, transf_qmix, vdn_rnn
from config.blue_team_policy.blue_team_policy_config import SimulationConfiguration
from jaxmarl import make
from jaxmarl.environments.smax import map_name_to_scenario
from jaxmarl.wrappers.baselines import CTRolloutManager, SMAXLogWrapper, save_params
from jaxmarl.wrappers.transformers import TransformersCTRolloutManager

# transf_qmix.py still calls jax.tree_leaves, which this JAX version has removed
if not hasattr(jax, "tree_leaves"):
    jax.tree_leaves = jax.tree.leaves

# Run folders: output/<MAP_NAME>/<ALG>/<run_id>/{run.json,train,eval,students}; see run_dirs.py
import run_dirs

# Q-learning baselines; each provides make_train(config, env)
Q_LEARNING_MODULES = {
    "iql": iql_rnn,
    "vdn": vdn_rnn,
    "qmix": qmix_rnn,
    "pqn_vdn": pqn_vdn_rnn,
    "transf_qmix": transf_qmix,
    "shaq": shaq,
}

# Where each trainer keeps the agent network's weights in output["runner_state"]. Only the agent
# network is needed to act; the mixers (QMIX, TransfQMIX, SHAQ) are only used in training.
PARAM_GETTERS = {
    "ippo": lambda rs: rs[0][0].params,  # ((train_state, ...), update_steps)
    "iql": lambda rs: rs[0].params,  # (train_state, buffer_state, test_state, rng)
    "vdn": lambda rs: rs[0].params,
    "qmix": lambda rs: rs[0].params["agent"],  # params = {"agent", "mixer"}
    "pqn_vdn": lambda rs: {"params": rs[0].params, "batch_stats": rs[0].batch_stats},
    "transf_qmix": lambda rs: {
        "params": rs[0].params["agent"],
        "batch_stats": rs[0].batch_stats["agent"],
    },
    "shaq": lambda rs: rs[0].params,  # (train_state_agent, train_state_mixer, ...)
}


def train_alg(cfg: dict) -> tuple[dict, list[dict]]:
    """Train blue (allies) with cfg["ALG"] against the heuristic red team, printing win_rate per update.

    win_rate is IPPO's training win rate, or for the Q-learning algorithms their greedy test win
    rate (refreshed every TEST_INTERVAL); train_win_rate is the win rate while exploring.

    Args:
        cfg (dict): make_train config, from SimulationConfiguration.train_config().

    Returns:
        tuple: (trained agent network params, list of per-update metrics).
    """
    alg = cfg["ALG"]
    history = []

    def log_metrics(metrics: dict, **kwargs):  # PQN-VDN also passes step=
        row = {k: float(v) for k, v in metrics.items()}
        row.setdefault("env_step", row.get("timestep"))  # SHAQ calls it timestep
        if "test_returned_won_episode" in row:
            row["win_rate"] = row["test_returned_won_episode"]
        history.append(row)

        line = [
            f"update {len(history):5d}",
            f"env_step {int(row['env_step']):>11,}",
            f"win_rate {row['win_rate']:.3f}",
        ]
        for name, k in (
            ("train_win_rate", "returned_won_episode"),
            ("returns", "returns"),
            ("loss", "loss"),
            ("entropy", "entropy"),
        ):
            if k in row:
                line.append(f"{name} {row[k]:.3f}")
        print(" | ".join(line))

    # Every trainer sends its per-update metrics to wandb.log from inside the jitted loop (the
    # Q-learning ones only when WANDB_MODE isn't "disabled" or WANDB_ONLINE_REPORT is set);
    # enable that path and capture the metrics here instead
    train_cfg = {**cfg, "WANDB_MODE": "capture", "WANDB_ONLINE_REPORT": True}
    wandb_log = wandb.log
    wandb.log = log_metrics
    try:
        if alg == "ippo":
            train_fn = make_train(train_cfg)
        else:
            env = SMAXLogWrapper(make_smax_env(cfg))
            train_fn = Q_LEARNING_MODULES[alg].make_train(train_cfg, env)
        output = jax.jit(train_fn)(jax.random.PRNGKey(cfg["SEED"]))
        jax.block_until_ready(output)
    finally:
        wandb.log = wandb_log

    history.sort(key=lambda row: row["env_step"])
    return PARAM_GETTERS[alg](output["runner_state"]), history


def train_and_save(cfg: dict, run_dir: Path) -> tuple[dict, float]:
    """Train cfg["ALG"], saving the params and per-update metrics in run_dir/train.

    Returns:
        tuple: (trained agent network params for cfg["ALG"], final training win rate).
    """
    print(f"Training {cfg['ALG'].upper()} on {cfg['MAP_NAME']} for {cfg['TOTAL_TIMESTEPS']} steps...")
    params, history = train_alg(cfg)

    params_path = run_dir / run_dirs.WEIGHTS
    save_params(params, params_path)
    print(f"Saved params to {params_path}")

    metrics_path = run_dir / run_dirs.TRAIN_METRICS
    save_metrics(history, metrics_path)
    final_win_rate = history[-1]["win_rate"]
    print(f"Final win_rate: {final_win_rate:.3f}. Saved metrics to {metrics_path}")
    return params, final_win_rate


def make_ippo_policy(cfg: dict, env, params: dict, greedy: bool):
    """Policy for the trained IPPO ActorCriticRNN.

    Returns:
        tuple: (initial hidden state, act function).
    """
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=cfg)
    hstate = ScannedRNN.initialize_carry(env.num_agents, cfg["GRU_HIDDEN_DIM"])

    def act(hstate, obs_batch, done_batch, avail_batch, key):
        # Time axis of 1 as in training: (1, num_agents, ...)
        hstate, pi, _ = network.apply(
            params, hstate, (obs_batch[None], done_batch[None], avail_batch)
        )
        action = pi.mode()[0] if greedy else pi.sample(seed=key)[0]
        return hstate, action

    return hstate, act


def masked_argmax(q_vals, avail_batch):
    """Greedy action per agent among the legal actions. q_vals, avail_batch: (num_agents, n_actions)."""
    return jnp.argmax(q_vals - (1 - avail_batch) * 1e10, axis=-1)


def make_rnn_q_policy(cfg: dict, env, params: dict, greedy: bool):
    """Greedy policy for IQL, VDN and QMIX, which share the same RNNQNetwork agent.

    Returns:
        tuple: (initial hidden state, act function).
    """
    network = iql_rnn.RNNQNetwork(
        action_dim=env.action_space(env.agents[0]).n, hidden_dim=cfg["HIDDEN_SIZE"]
    )
    hstate = iql_rnn.ScannedRNN.initialize_carry(cfg["HIDDEN_SIZE"], env.num_agents, 1)  # (agents, 1, hs)

    def act(hstate, obs_batch, done_batch, avail_batch, key):
        # Applied per agent as in training: (agents, time=1, batch=1, ...)
        hstate, q_vals = jax.vmap(network.apply, in_axes=(None, 0, 0, 0))(
            params, hstate, obs_batch[:, None, None], done_batch[:, None, None]
        )
        return hstate, masked_argmax(q_vals[:, 0, 0], avail_batch)

    return hstate, act


def make_pqn_policy(cfg: dict, env, params: dict, greedy: bool):
    """Greedy policy for PQN-VDN's QNetwork. params holds both "params" and "batch_stats".

    Returns:
        tuple: (initial hidden state, act function).
    """
    network = pqn_vdn_rnn.QNetwork(
        action_dim=env.action_space(env.agents[0]).n,
        hidden_size=cfg["HIDDEN_SIZE"],
        num_layers=cfg["NUM_LAYERS"],
        norm_input=cfg["NORM_INPUT"],
        norm_type=cfg["NORM_TYPE"],
    )
    hstate = pqn_vdn_rnn.ScannedRNN.initialize_carry(cfg["HIDDEN_SIZE"], env.num_agents, 1)

    def act(hstate, obs_batch, done_batch, avail_batch, key):
        # Applied per agent, with batch norm in inference mode (train=False)
        hstate, q_vals = jax.vmap(network.apply, in_axes=(None, 0, 0, 0, None))(
            params, hstate, obs_batch[:, None, None], done_batch[:, None, None], False
        )
        return hstate, masked_argmax(q_vals[:, 0, 0], avail_batch)

    return hstate, act


def make_transf_qmix_policy(cfg: dict, env, params: dict, greedy: bool):
    """Greedy policy for TransfQMIX's transformer agent. params holds "params" and "batch_stats".

    Returns:
        tuple: (initial hidden state, act function).
    """
    agent = transf_qmix.TransformerAgentSmax(
        action_dim=env.action_space(env.agents[0]).n,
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
        cfg["AGENT_HIDDEN_DIM"], env.num_agents, 1
    )  # (agents, 1, hs)

    def act(hstate, obs_batch, done_batch, avail_batch, key):
        # Agents batched together as in training: obs (time=1, agents, entities, features)
        hstate, q_vals = agent.apply(
            params, hstate, (obs_batch[None], done_batch[None]), train=False
        )  # q_vals: (time=1, agents, 1, n_actions)
        return hstate, masked_argmax(q_vals[0, :, 0], avail_batch)

    return hstate, act


def make_shaq_policy(cfg: dict, env, params: dict, greedy: bool):
    """Greedy policy for SHAQ's AgentRNN, with or without parameter sharing.

    Returns:
        tuple: (initial hidden state, act function).
    """
    agent = shaq.AgentRNN(
        action_dim=env.action_space(env.agents[0]).n,
        hidden_dim=cfg["AGENT_HIDDEN_DIM"],
        init_scale=cfg["AGENT_INIT_SCALE"],
    )

    if cfg["PARAMETERS_SHARING"]:
        hstate = shaq.ScannedRNN.initialize_carry(cfg["AGENT_HIDDEN_DIM"], env.num_agents)

        def act(hstate, obs_batch, done_batch, avail_batch, key):
            # One network with agents batched together: (time=1, agents, ...)
            hstate, q_vals = agent.apply(params, hstate, (obs_batch[None], done_batch[None]))
            return hstate, masked_argmax(q_vals[0], avail_batch)

    else:
        hstate = shaq.ScannedRNN.initialize_carry(cfg["AGENT_HIDDEN_DIM"], env.num_agents, 1)

        def act(hstate, obs_batch, done_batch, avail_batch, key):
            # Separate params per agent, vmapped: (agents, time=1, batch=1, ...)
            hstate, q_vals = jax.vmap(agent.apply)(
                params, hstate, (obs_batch[:, None, None], done_batch[:, None, None])
            )
            return hstate, masked_argmax(q_vals[:, 0, 0], avail_batch)

    return hstate, act


POLICY_FNS = {
    "ippo": make_ippo_policy,
    "iql": make_rnn_q_policy,
    "vdn": make_rnn_q_policy,
    "qmix": make_rnn_q_policy,
    "pqn_vdn": make_pqn_policy,
    "transf_qmix": make_transf_qmix_policy,
    "shaq": make_shaq_policy,
}


def make_rollout_env(cfg: dict, env):
    """Wrap env the way cfg["ALG"]'s trainer did, so the policy sees the same observations as in training."""
    log_env = SMAXLogWrapper(env)
    if cfg["ALG"] == "ippo":
        # Raw SMAX observations
        return CTRolloutManager(log_env, batch_size=1, preprocess_obs=False)
    if cfg["ALG"] == "transf_qmix":
        # One feature row per unit (allies, enemies, self)
        return TransformersCTRolloutManager(log_env, batch_size=1)
    # One-hot agent id appended; dead agents' observations zeroed
    return CTRolloutManager(log_env, batch_size=1)


if __name__ == "__main__":
    run_sim()
