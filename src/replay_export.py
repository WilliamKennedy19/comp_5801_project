"""Replay files for the viewer (viz/).

A replay is one episode stored as JSON: the map; each unit's position, health and alive flag per
step; the attacks made; blue's executed and teacher actions; and, for tree and FSM students, each
blue unit's tree leaf or FSM state. Depends only on NumPy, so distillation can use it without JAX.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

# Run folders are defined in run_dirs.py; re-exported for existing callers.
from run_dirs import OUTPUT_DIR, RUN_FOLDERS, create_run_directory  # noqa: F401


def _smax(env):
    """Return the underlying SMAX environment (HeuristicEnemySMAX stores it as env._env)."""
    return getattr(env, "_env", env)


def env_info(env, smax_state) -> dict:
    """Return static episode information: map size and each unit's type, radius and ranges."""
    smax = _smax(env)
    types = np.asarray(smax_state.unit_types)
    return {
        "width": float(smax.map_width),
        "height": float(smax.map_height),
        "num_allies": int(smax.num_allies),
        "num_enemies": int(smax.num_enemies),
        "unit_type": [str(smax.unit_type_names[t]) for t in types],
        "unit_short": [str(smax.unit_type_shorthands[t]) for t in types],
        "radius": [float(smax.unit_type_radiuses[t]) for t in types],
        "attack_range": [float(smax.unit_type_attack_ranges[t]) for t in types],
        "sight_range": [float(smax.unit_type_sight_ranges[t]) for t in types],
        "max_health": [float(smax.unit_type_health[t]) for t in types],
    }


def frame(env, smax_state, actions=None, expert_actions=None, student_state=None) -> dict:
    """Return one replay frame.

    Args:
        smax_state: the SMAX state (for HeuristicEnemySMAX, env_state.state).
        actions, expert_actions: blue's executed and teacher actions this step, shape (num_allies,).
        student_state: each blue unit's tree leaf or FSM state this step, shape (num_allies,).

    "target" is the unit each unit attacked on the step leading to this frame (-1 = none).
    """
    smax = _smax(env)
    n_allies, n_move = int(smax.num_allies), int(smax.num_movement_actions)
    types = np.asarray(smax_state.unit_types)
    health = np.asarray(smax_state.unit_health)
    max_health = np.asarray(smax.unit_type_health)[types]
    attacks = np.asarray(smax_state.prev_attack_actions)

    target = []
    for i, a in enumerate(attacks):
        if a < n_move:
            target.append(-1)
        elif i < n_allies:
            target.append(int(a - n_move + n_allies))
        else:
            target.append(int(n_allies - 1 - (a - n_move)))

    out = {
        # Convert to float64 before rounding so that the JSON stores 6.23, not 6.230000019.
        "pos": np.round(np.asarray(smax_state.unit_positions, dtype=np.float64), 2).tolist(),
        "hp": np.round(np.asarray(health / max_health, dtype=np.float64), 3).tolist(),
        "alive": np.asarray(smax_state.unit_alive).astype(int).tolist(),
        "target": target,
    }
    if actions is not None:
        out["act"] = np.asarray(actions).astype(int).tolist()
    if expert_actions is not None:
        out["expert"] = np.asarray(expert_actions).astype(int).tolist()
    if student_state is not None:
        out["sstate"] = np.asarray(student_state).astype(int).tolist()
    return out


def save_replay(path: Path, env, frames: list[dict], info: dict, meta: dict, action_names: list[str]):
    """Write one episode as JSON. meta holds alg, map, policy, episode, won, return, etc."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "meta": {**meta, "steps": len(frames), "created": datetime.now().isoformat(timespec="seconds")},
        "env": info,
        "action_names": list(action_names),
        "frames": frames,
    }, separators=(",", ":")))


def action_names(env) -> list[str]:
    """Return the action names in SMAX order: move_0..move_3, stop, attack_enemy0, ..."""
    smax = _smax(env)
    n_moves = int(smax.num_movement_actions) - 1
    return [f"move_{i}" for i in range(n_moves)] + ["stop"] + [
        f"attack_enemy{e}" for e in range(int(smax.num_enemies))
    ]
