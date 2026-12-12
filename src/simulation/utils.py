from pathlib import Path

import numpy as np

import csv
import jax.numpy as jnp

from baselines.QLearning import iql_rnn, pqn_vdn_rnn, qmix_rnn, shaq, transf_qmix, vdn_rnn

import run_dirs

# Q-learning baselines; each provides make_train(config, env).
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
    """Append one update's metrics to history and print a summary line."""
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
    """Save per-update training metrics to a CSV file."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def stack_demos(episodes: list[dict]) -> dict[str, np.ndarray]:
    """Concatenate per-episode demonstrations and add "episode" (N,), each row's episode index.

    Rows within an episode are strongly correlated, so validation splits should hold out whole
    episodes.
    """
    stacked = {k: np.concatenate([d[k] for d in episodes]) for k in episodes[0]}
    stacked["episode"] = np.concatenate(
        [np.full(len(d["acts"]), i, dtype=np.int32) for i, d in enumerate(episodes)]
    )
    return stacked


def death_causes(env, unit_positions, unit_alive) -> dict[str, dict[str, int]]:
    """Return each team's wall deaths, combat deaths and survivors from a game's final SMAX state.

    SMAX clips movement to the map, kills every unit on the map edge when walls_cause_death is set,
    and leaves dead units where they died. A dead unit on the edge therefore died at a wall; any
    other dead unit was killed in combat. A unit killed by an attack in the same world step in which
    it reached the edge counts as a wall death.

    env: any of the SMAX environments (wrappers store SMAX as env._env).
    Returns {"blue": {"wall", "combat", "alive"}, "red": {...}}; blue is SMAX's allies.
    """
    smax = getattr(env, "_env", env)
    pos, alive = np.asarray(unit_positions), np.asarray(unit_alive, dtype=bool)
    at_edge = (pos <= 0.0).any(-1) | (pos >= np.array([smax.map_width, smax.map_height])).any(-1)
    at_edge &= bool(smax.walls_cause_death)
    n = int(smax.num_allies)
    causes = {}
    for team, units in (("blue", slice(0, n)), ("red", slice(n, None))):
        dead, wall = ~alive[units], ~alive[units] & at_edge[units]
        causes[team] = {"wall": int(wall.sum()), "combat": int((dead & ~wall).sum()),
                        "alive": int(alive[units].sum())}
    return causes


def demo_names(env, demos: dict) -> dict[str, np.ndarray]:
    """Return readable names for the observation features and actions, saved with the demos.

    Decision-tree rules and extracted FSMs use these names instead of column indices.

    Observation layout (SMAX "unit_list"): the features of each other ally (in index order,
    excluding the observer) and each enemy, relative to the observer; the observer's own
    features; and, for the Q-learning algorithms, a one-hot agent ID. If the layout does not
    match (e.g. TransfQMIX's per-unit matrices), names default to obs_<i>.
    """
    smax = getattr(env, "_env", env)  # HeuristicEnemySMAX wraps the SMAX environment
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


# Policy helpers

def masked_argmax(q_vals, avail_batch):
    """Return each agent's greedy legal action. q_vals, avail_batch: (num_agents, n_actions)."""
    return jnp.argmax(q_vals - (1 - avail_batch) * 1e10, axis=-1)

def match_network_sizes(cfg: dict, params: dict) -> dict:
    """Override layer sizes in cfg with those stored in the weights, so that later changes to the
    env files do not prevent loading.

    cfg holds the algorithm's unprefixed settings and must include "ALG". Sizes can be read from
    the weights for IPPO, IQL, VDN and QMIX only; for the others, cfg must match training.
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
