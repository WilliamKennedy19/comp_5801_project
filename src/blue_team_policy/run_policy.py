"""Evaluate a trained blue-team policy against the heuristic red team, without training.

Uses a run folder output/<MAP_NAME>/<ALG>/<run_id>/ (RUN_ID in .bt_policy_env, or the newest run
with trained weights), plays EPISODES episodes with train/weights.safetensors and writes the run's
eval/ folder:
    summary.json        win rate, returns, episode lengths
    demos.npz           expert demonstrations for fsm_distillation.py (SAVE_DEMOS)
    expert_ep<i>.json   replays of the first REPLAY_EPISODES episodes for the visualizer
A new evaluation of the same run overwrites these.

Weights trained before run folders existed (results/models/<ALG>_<MAP_NAME>.safetensors) are
imported into a new run labelled "imported" the first time they are needed.

Usage (from rl_fsm/):
    comp_5801_project/.venv/bin/python comp_5801_project/src/blue_team_policy/run_policy.py

IPPO and IQL/VDN/QMIX take their layer sizes from the saved weights; for the other algorithms the
network settings in .bt_policy_env must match the ones the weights were trained with.
"""

import os
import sys
from pathlib import Path

# Allocate GPU memory as needed instead of grabbing 75% at startup. Windows apps share the GPU
# under WSL, so the up-front 4.5 GiB often isn't free, and JAX stalls retrying smaller sizes.
# Must be set before jax is imported.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

# Make smax_sim and config/ importable (smax_sim adds JaxMARL/baselines itself)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.wrappers.baselines import load_params

import replay_export
import run_dirs
from config.blue_team_policy.blue_team_policy_config import SimulationConfiguration
from smax_sim import POLICY_FNS, make_rollout_env, make_smax_env


def resolve_run(cfg: dict) -> Path:
    """The run folder to use: cfg["RUN_ID"], else the newest run with trained weights, else legacy
    results/models weights imported into a new run. Exits if there are no trained weights."""
    run_dir = run_dirs.find_run(cfg["MAP_NAME"], cfg["ALG"], cfg.get("RUN_ID"))
    if run_dir is None:
        run_dir = run_dirs.import_legacy_run(cfg["MAP_NAME"], cfg["ALG"])
    if run_dir is None or not (run_dir / run_dirs.WEIGHTS).exists():
        where = run_dir or run_dirs.OUTPUT_DIR / cfg["MAP_NAME"] / cfg["ALG"]
        sys.exit(f"No trained weights for {cfg['ALG']} on {cfg['MAP_NAME']} in {where}. "
                 "Train them first with smax_sim.py.")
    return run_dir


def load_trained_params(cfg: dict) -> dict:
    """Load the trained params of the run resolve_run(cfg) picks; never trains."""
    params_path = resolve_run(cfg) / run_dirs.WEIGHTS
    print(f"Loading params from {params_path}")
    return load_params(params_path)


def match_network_sizes(cfg: dict, params: dict) -> dict:
    """Take the layer sizes from the saved weights, so a later .env change doesn't break loading."""
    p = params["params"]
    if cfg["ALG"] == "ippo":
        return {
            **cfg,
            "FC_DIM_SIZE": p["Dense_0"]["kernel"].shape[1],
            "GRU_HIDDEN_DIM": p["ScannedRNN_0"]["GRUCell_1"]["hn"]["kernel"].shape[1],
        }
    if cfg["ALG"] in ("iql", "vdn", "qmix"):
        return {**cfg, "HIDDEN_SIZE": p["Dense_0"]["kernel"].shape[1]}
    # Other algorithms: sizes come from .env and must match training
    return cfg


def make_episode_runner(cfg: dict, params: dict, greedy: bool=False):
    """Build a function that plays one episode from a given PRNG key.

    Returns:
        tuple: (env, run_episode), where
            run_episode(rng, student=None, beta=1.0) -> (state_seq, won, blue_return, demos).
            demos holds one row per alive blue agent per step: "obs" (the observation the expert
            saw), "avail" (legal-action mask), "acts" (the expert's action), "hidden" (the expert's
            recurrent state after this step, from which it chose "acts"), "agent" (which blue
            unit) and "step" (time step in the episode).

            For DAgger, pass student(obs_batch, avail_batch) -> actions (numpy in, numpy out):
            each agent then executes the expert's action with probability beta and the student's
            otherwise. "acts" is always the expert's action (the label), and the expert still runs
            every step so its hidden state follows the states actually visited.

            Pass record=[] to also get the episode as replay frames for the visualizer (see
            replay_export.py): it is filled with one frame per step plus the final state. A
            student with a "state" attribute (tree leaf / FSM state per unit) has it recorded.
    """
    env = make_smax_env(cfg)
    rollout_env = make_rollout_env(cfg, env)
    init_hstate, act = POLICY_FNS[cfg["ALG"]](cfg, env, params, greedy)

    # Compile the per-step work once; the episode loop itself stays in Python
    act = jax.jit(act)
    reset = jax.jit(rollout_env.wrapped_reset)
    step = jax.jit(rollout_env.wrapped_step)
    avail_fn = jax.jit(env.get_avail_actions)
    final_step = jax.jit(lambda key, state, actions: env.step_env(key, state, actions)[1])

    def run_episode(rng, student=None, beta: float = 1.0, record: list | None = None):
        rng, key_reset = jax.random.split(rng)
        obs, log_state = reset(key_reset)
        hstate = init_hstate
        done_batch = jnp.zeros((env.num_agents,), dtype=bool)

        state_seq = []
        demos = {"obs": [], "avail": [], "acts": [], "hidden": [], "agent": [], "step": []}
        blue_return = 0.0
        won = False
        for t in range(env.max_steps):
            rng, key_s, key_pi = jax.random.split(rng, 3)

            state = log_state.env_state
            avail = avail_fn(state)
            obs_batch = jnp.stack([obs[a] for a in env.agents])
            avail_batch = jnp.stack([avail[a] for a in env.agents])

            hstate, action = act(hstate, obs_batch, done_batch, avail_batch, key_pi)

            # Record only agents still alive at this step; dead agents' actions are ignored by the env
            alive = ~np.asarray(done_batch)
            demos["obs"].append(np.asarray(obs_batch)[alive])
            demos["avail"].append(np.asarray(avail_batch)[alive])
            demos["acts"].append(np.asarray(action)[alive])
            # One hidden-state vector per agent, whatever the algorithm's carry layout
            demos["hidden"].append(np.asarray(hstate).reshape(env.num_agents, -1)[alive])
            demos["agent"].append(np.flatnonzero(alive).astype(np.int32))
            demos["step"].append(np.full(int(alive.sum()), t, dtype=np.int32))

            expert_action = np.asarray(action)
            if student is not None:
                # DAgger: each agent follows the expert with probability beta, else the student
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
            blue_return += float(rewards[env.agents[0]])

            # Stop after one episode; the env auto-resets otherwise
            if dones["__all__"]:
                # SMAX gives a reward of 1.0 or more on the final step only when blue wins
                won = float(rewards[env.agents[0]]) >= 1.0
                if record is not None:
                    # The returned state is already the next episode's; redo the step without
                    # the reset (same key split as MultiAgentEnv.step) to get the final state
                    final = final_step(jax.random.split(key_s)[0], state, actions)
                    record.append(replay_export.frame(env, final.state))
                break

        demos = {k: np.concatenate(v) for k, v in demos.items()}
        return state_seq, won, blue_return, demos

    return env, run_episode


def collect_expert_demos(
    cfg: dict, params: dict, n_episodes: int, seed: int = 0, greedy: bool = True
) -> dict[str, np.ndarray]:
    """Play n_episodes with the trained policy and stack its (observation, action) pairs.

    Each alive blue agent at each step is one row, so a single shared student policy can be
    cloned from all units. Feed the result to imitation as types.Transitions for bc.BC.

    cfg:
        cfg (dict): config with ALG and MAP_NAME, from SimulationConfiguration.train_config().
        params (dict): trained agent params, from load_trained_params.
        n_episodes (int): episodes to record.
        seed (int, optional): PRNG seed for the episodes. Defaults to 0.
        greedy (bool, optional): IPPO only: take the most likely action. Defaults to True.

    Returns:
        dict: "obs" (N, obs_dim), "avail" (N, n_actions), "acts" (N,), "episode" (N,) and
            "episode_won" (n_episodes,) for checking the expert's quality.
    """
    cfg = match_network_sizes(cfg, params)
    env, run_episode = make_episode_runner(cfg, params, greedy)

    episodes, wins = [], []
    for key in jax.random.split(jax.random.PRNGKey(seed), n_episodes):
        _, won, _, demos = run_episode(key)
        episodes.append(demos)
        wins.append(won)

    stacked = stack_demos(episodes)
    stacked["episode_won"] = np.array(wins)
    stacked.update(demo_names(env, stacked))
    return stacked


def demo_names(env, demos: dict) -> dict[str, np.ndarray]:
    """Readable names for the observation features and actions, saved alongside the demos.

    The decision-tree rules and the extracted FSM use them instead of column numbers.

    Observation layout (SMAX "unit_list"): for each other ally (in index order, skipping the
    observing unit), then each enemy, the unit's features relative to the observer; then the
    observer's own features; then (Q-learning algorithms only) a one-hot agent id. Names fall
    back to obs_<i> if the layout doesn't match, e.g. for TransfQMIX's per-unit matrices.
    """
    smax = env._env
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
    with_ids = base + [f"is_agent_{i}" for i in range(env.num_agents)]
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


def run_policy():
    """Evaluate the run's expert, writing summary.json, demos, replays and a GIF to <run>/eval."""
    cfg = SimulationConfiguration().train_config()

    run_dir = resolve_run(cfg)
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating run {run_dir}")

    params = load_params(run_dir / run_dirs.WEIGHTS)
    cfg = match_network_sizes(cfg, params)
    env, run_episode = make_episode_runner(cfg, params, cfg["GREEDY"])
    print("Compiling the policy and environment; the first episode takes 10-30 s...")

    started = run_dirs.now()
    all_demos, all_won, returns, lengths = [], [], [], []
    for i, key in enumerate(jax.random.split(jax.random.PRNGKey(cfg["SEED"]), cfg["EPISODES"])):
        # Replays of the first REPLAY_EPISODES episodes for the visualizer
        record = [] if i < cfg["REPLAY_EPISODES"] else None
        state_seq, won, blue_return, demos = run_episode(key, record=record)
        all_demos.append(demos)
        all_won.append(won)
        returns.append(blue_return)
        lengths.append(len(state_seq))
        if record:
            replay_export.save_replay(
                eval_dir / f"expert_ep{i:03d}.json", env, record,
                replay_export.env_info(env, state_seq[0][1].state),
                {"alg": cfg["ALG"], "map": cfg["MAP_NAME"], "policy": "expert", "episode": i,
                 "seed": cfg["SEED"], "won": bool(won), "return": round(blue_return, 3),
                 "run_id": run_dir.name},
                replay_export.action_names(env),
            )

        print(
            f"episode {i + 1:4d} | steps {len(state_seq):3d} | {'won ' if won else 'lost'} "
            f"| return {blue_return:.3f} | win_rate so far {np.mean(all_won):.3f}"
        )

    wins = int(np.sum(all_won))
    print(f"\n{cfg['ALG'].upper()} on {cfg['MAP_NAME']}: won {wins}/{cfg['EPISODES']} ({wins / cfg['EPISODES']:.3f})")

    summary = {
        "run_id": run_dir.name, "alg": cfg["ALG"], "map": cfg["MAP_NAME"],
        "started": started, "finished": run_dirs.now(),
        "episodes": cfg["EPISODES"], "seed": cfg["SEED"], "greedy": cfg["GREEDY"],
        "wins": wins, "win_rate": wins / cfg["EPISODES"],
        "mean_return": float(np.mean(returns)), "mean_episode_length": float(np.mean(lengths)),
        "replays": min(cfg["REPLAY_EPISODES"], cfg["EPISODES"]),
        "demos": bool(cfg["SAVE_DEMOS"]),
    }
    run_dirs.write_json(eval_dir / "summary.json", summary)
    print(f"Saved the evaluation summary to {eval_dir / 'summary.json'}")

    if cfg["SAVE_DEMOS"]:
        demos_path = run_dir / run_dirs.DEMOS
        stacked = stack_demos(all_demos)
        stacked["episode_won"] = np.array(all_won)
        stacked.update(demo_names(env, stacked))
        np.savez_compressed(demos_path, **stacked)
        print(f"Saved {len(stacked['acts'])} expert (obs, action) pairs to {demos_path}")


if __name__ == "__main__":
    run_policy()
