from pathlib import Path

import numpy as np

import csv
import jax.numpy as jnp

from baselines.QLearning import iql_rnn, pqn_vdn_rnn, qmix_rnn, shaq, transf_qmix, vdn_rnn

import run_dirs

# Q-learning baselines; each provides make_train(config, env)
LEARNING_MODULES = {
    "iql": iql_rnn,
    "vdn": vdn_rnn,
    "qmix": qmix_rnn,
    "pqn_vdn": pqn_vdn_rnn,
    "transf_qmix": transf_qmix,
    "shaq": shaq,
}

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

def log_metrics(history:list, metrics: dict):
    row = {k: float(v) for k, v in metrics.items()}
    row.setdefault("env_step", row.get("timestep"))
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


def save_metrics(history: list[dict], path: Path):
    """Save per-update training metrics (from train_alg) to a CSV for plotting."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def stack_demos(episodes: list[dict]) -> dict[str, np.ndarray]:
    """Concatenate per-episode demos, adding "episode" (N,): the episode each row came from.

    Rows from one episode are highly correlated, so a validation split should hold out whole
    episodes rather than random rows.
    """
    stacked = {k: np.concatenate([d[k] for d in episodes]) for k in episodes[0]}
    stacked["episode"] = np.concatenate(
        [np.full(len(d["acts"]), i, dtype=np.int32) for i, d in enumerate(episodes)]
    )
    return stacked


def demo_names(env, demos: dict) -> dict[str, np.ndarray]:
    """Readable names for the observation features and actions, saved alongside the demos.

    The decision-tree rules and the extracted FSM use them instead of column numbers.

    Observation layout (SMAX "unit_list"): for each other ally (in index order, skipping the
    observing unit), then each enemy, the unit's features relative to the observer; then the
    observer's own features; then (Q-learning algorithms only) a one-hot agent id. Names fall
    back to obs_<i> if the layout doesn't match, e.g. for TransfQMIX's per-unit matrices.
    """
    smax = getattr(env, "_env", env)  # the HeuristicEnemySMAX wrapper holds the SMAX env
    type_names = list(smax.unit_type_names)

    def readable(feature: str) -> str:
        # unit_type_bit(s)_<i> -> is_<unit type>
        if feature.startswith("unit_type_bit"):
            return f"is_{type_names[int(feature.rsplit('_', 1)[1])]}"
        return feature

    unit = [readable(f) for f in smax.unit_features]
    own = [readable(f) for f in smax.own_features]
    base = (
        [f"ally{k}_{f}" for k in range(1, smax.num_allies) for f in unit]
        + [f"enemy{e}_{f}" for e in range(smax.num_enemies) for f in unit]
        + [f"own_{f}" for f in own]
    )
    obs_dim = int(np.prod(demos["obs"].shape[1:]))
    with_ids = base + [f"is_agent_{i}" for i in range(smax.num_allies)]
    feature_names = next(
        (names for names in (with_ids, base) if len(names) == obs_dim),
        [f"obs_{i}" for i in range(obs_dim)],
    )

    n_actions = demos["avail"].shape[1]
    n_moves = smax.num_movement_actions - 1  # the last movement action is stop
    action_names = (
        [f"move_{i}" for i in range(n_moves)]
        + ["stop"]
        + [f"attack_enemy{e}" for e in range(n_actions - n_moves - 1)]
    )
    return {"feature_names": np.array(feature_names), "action_names": np.array(action_names)}


# Policy helper functions

def masked_argmax(q_vals, avail_batch):
    """Greedy action per agent among the legal actions. q_vals, avail_batch: (num_agents, n_actions)."""
    return jnp.argmax(q_vals - (1 - avail_batch) * 1e10, axis=-1)

def match_network_sizes(cfg: dict, params: dict) -> dict:
    """Take the layer sizes from the saved weights, so a later .env change doesn't break loading.

    cfg is the algorithm's prefix-stripped settings and must include "ALG". Only IPPO, IQL, VDN
    and QMIX store their sizes in the weights; for the others the sizes in cfg must match training.
    """
    p = params["params"]
    if cfg["ALG"] == "ippo":
        return {
            **cfg,
            "FC_DIM_SIZE": p["Dense_0"]["kernel"].shape[1],
            "GRU_HIDDEN_DIM": p["ScannedRNN_0"]["GRUCell_1"]["hn"]["kernel"].shape[1],
        }
    if cfg["ALG"] in ("iql", "vdn", "qmix"):
        return {**cfg, "HIDDEN_SIZE": p["Dense_0"]["kernel"].shape[1]}
    return cfg
