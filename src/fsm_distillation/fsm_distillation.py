"""Distil a trained blue-team policy into a smaller, more interpretable student.

Demonstrations come from simulation/simulation.py (EVALUATE=True), which saves one row per
surviving blue unit per step: "obs", "avail" (legal-action mask), "acts", the teacher's recurrent
state "hidden", and the "agent", "step" and "episode" indices. Each unit is one sample, so a single
shared student is learned for all units.

METHOD (config/fsm_distill/.fsm_env) selects the student:
  bc      feed-forward network, behaviour cloning on the saved demonstrations
  dagger  feed-forward network, BC followed by DAgger rounds: the student plays in SMAX, the
          teacher labels the states reached, and the student is retrained on all collected data
  tree    decision tree trained with the same DAgger loop (VIPER-style; tree_policy.py)
  qbn     finite-state machine extracted from the teacher's recurrent memory with quantised
          bottleneck networks (Koul et al., 2019; qbn_fsm.py, mmn.py)

The teacher is the run folder EXPERT_RUN (output/<MAP>/blue/<ALG>/<run>), or the newest blue run
with weights and demonstrations. Its map, algorithm and environment are read from the folder and
its run.json; no other env files (.sim_env, .blue_env, .red_env) are read.

imitation's DAggerTrainer requires a single-agent gymnasium environment, so the DAgger rounds are
implemented here on top of the simulation's episode runner, reusing imitation's bc.BC and
LinearBetaSchedule.

Usage (from rl_fsm/):
    python src/simulation/simulation.py
    python src/fsm_distillation/fsm_distillation.py
"""

import json
import os
import sys
from pathlib import Path

# Allocate GPU memory on demand (see simulation.py); must be set before JAX is loaded.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

# Make src/ and this folder's modules importable from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym
import numpy as np
import replay_export
import run_dirs
import torch as th
from config.fsm_distill.fsm_distill_config import FSMDistillationConfiguration
from imitation.algorithms import bc, dagger
from imitation.data import types
from stable_baselines3.common.policies import ActorCriticPolicy

# Demonstrations and students are stored in the teacher's run folder (output/<MAP>/blue/<ALG>/<run>/).

# Per-row demonstration arrays; the others (episode_won, feature_names, action_names) are per file.
ROW_KEYS = ("obs", "avail", "acts", "episode", "hidden", "agent", "step")

fsm_distill_config = FSMDistillationConfiguration()

# Metrics saved to <stem>_metrics.json for the viewer: "bc" (one row per epoch), "dagger" (one row
# per round), "qbn_dagger" (one row per QBN DAgger round), "history" (one row per epoch of the other
# phases: hidden_qbn, obs_qbn, finetune, qbn_dagger_finetune) and "final". The file is rewritten
# after every row, so runs in progress or interrupted runs can be viewed.
RESULTS: dict = {"bc": [], "dagger": [], "history": [], "final": {}}
METRICS_FILE: dict = {"path": None, "cfg": None}


def save_metrics():
    """Write RESULTS to <stem>_metrics.json (once run_fsm_distillation has set the path)."""
    path, cfg = METRICS_FILE["path"], METRICS_FILE["cfg"]
    if path is None:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"method": cfg.METHOD, "alg": cfg.ALG, "map": cfg.MAP_NAME,
                               "settings": cfg.model_dump(mode="json"), **RESULTS}, indent=1))
    tmp.replace(path)  # atomic replace, so the viewer never reads a partially written file


def log_history(phase: str, offset: int = 0):
    """on_epoch callback: record one row of a training phase in RESULTS["history"] and save.
    offset shifts the epoch number (QBN DAgger numbers its fine-tuning epochs across rounds)."""
    def on_epoch(epoch: int, metrics: dict):
        RESULTS["history"].append({"phase": phase, "epoch": epoch + offset, **metrics})
        save_metrics()
    return on_epoch


def resolve_expert(cfg: FSMDistillationConfiguration, expert_run: Path | str | None = None
                   ) -> FSMDistillationConfiguration:
    """Select the teacher run and set ALG and MAP_NAME from it.

    Args:
        cfg: the .fsm_env settings.
        expert_run: run folder overriding EXPERT_RUN (pipeline.py passes the run it trained).

    Returns:
        cfg with EXPERT_RUN set to the run folder (relative to src/ when inside it), and ALG and
        MAP_NAME taken from its position in output/<MAP>/blue/<ALG>/<run>.
    """
    chosen = expert_run or cfg.EXPERT_RUN
    if chosen:
        run_dir = run_dirs.resolve_run_path(chosen)
    else:
        run_dir = run_dirs.newest_expert_run()
        if run_dir is None:
            sys.exit(f"No blue run with trained weights and demos in {run_dirs.OUTPUT_DIR}. Train and "
                     "evaluate one with simulation/simulation.py, or set EXPERT_RUN in .fsm_env.")
    if not run_dir.is_dir():
        sys.exit(f"EXPERT_RUN {chosen}: no such run folder ({run_dir}).")
    where = run_dirs.parse_path(run_dir)
    if not run_dirs.is_run_dir(run_dir) or not where:
        sys.exit(f"EXPERT_RUN {chosen} is not a run folder output/<MAP>/blue/<ALG>/<run> in {run_dirs.OUTPUT_DIR}.")
    map_name, alg = where["map"], where["alg"]

    info = run_dirs.read_run_json(run_dir)
    recorded = info.get("config", {})
    if where["team"] == "red" or info.get("team") == "red_team":
        sys.exit(f"{run_dir} is a red-team run. Distillation needs a teacher (output/<MAP>/blue/<ALG>/<run>).")
    if alg in ("fsm", "heuristic"):
        sys.exit(f"{run_dir}: ALG={alg} is not a trained expert to distil.")
    for key, value in (("MAP_NAME", map_name), ("ALG", alg)):
        if recorded.get(key) not in (None, value):
            sys.exit(f"{run_dir} is in the folder for {key}={value}, but its run.json records {recorded[key]}.")
    return cfg.model_copy(update={"EXPERT_RUN": run_dirs.display_path(run_dir), "ALG": alg, "MAP_NAME": map_name})


def expert_run_dir(cfg: FSMDistillationConfiguration) -> Path:
    """Return the teacher's run folder (cfg must have passed through resolve_expert). Its
    demonstrations, weights and students all belong to this run."""
    return run_dirs.resolve_run_path(cfg.EXPERT_RUN)


# Settings taken from the source student with QBN_MMN_INIT: the split, the MMN's architecture and
# the settings of the phases that are skipped, so that the saved settings describe the student.
INIT_SETTINGS = ("SEED", "VAL_FRACTION", "QBN_HIDDEN_LATENT", "QBN_OBS_LATENT", "QBN_QUANTISER",
                 "QBN_OBS_INPUT", "QBN_WIDTH", "QBN_EPOCHS", "QBN_BATCH_SIZE", "QBN_LR",
                 "QBN_USE_ACTION_LOSS", "QBN_ACTION_WEIGHT", "QBN_FINETUNE_EPOCHS")


def load_mmn_init(cfg: FSMDistillationConfiguration) -> tuple[FSMDistillationConfiguration, dict | None]:
    """QBN_MMN_INIT: load the source student's MMN checkpoint and adopt its settings.

    A folder uses its <stem>_finetuned.pt if present, otherwise its final <stem>_qbn.pt; a file is
    used as given. The source must be an MMN student of the same teacher.

    Returns:
        (cfg with INIT_SETTINGS taken from the source, init), where init holds "dir" (source folder),
        "file", "saved" (the checkpoint), "metrics" (the source's metrics file) and "rounds_done"
        (QBN DAgger rounds already in the checkpoint: 0 for a fine-tuned MMN). init is None without
        QBN_MMN_INIT.
    """
    if not cfg.QBN_MMN_INIT:
        return cfg, None
    if cfg.METHOD != "qbn" or not cfg.QBN_MMN:
        sys.exit("QBN_MMN_INIT requires METHOD=qbn and QBN_MMN=True.")
    path = run_dirs.resolve_run_path(cfg.QBN_MMN_INIT)
    if path.is_dir():
        found = sorted(path.glob("*_finetuned.pt")) or sorted(path.glob("*_qbn.pt"))
        if len(found) != 1:
            sys.exit(f"QBN_MMN_INIT: expected one *_finetuned.pt or *_qbn.pt in {path}, found {len(found)}.")
        path = found[0]
    if not path.is_file():
        sys.exit(f"QBN_MMN_INIT: no checkpoint at {path}.")
    metrics_files = sorted(path.parent.glob("*_metrics.json"))
    if len(metrics_files) != 1:
        sys.exit(f"QBN_MMN_INIT: expected one *_metrics.json beside {path.name}, found {len(metrics_files)}.")
    metrics = json.loads(metrics_files[0].read_text())
    settings = metrics.get("settings", {})

    source_teacher = settings.get("EXPERT_RUN")
    if not source_teacher or run_dirs.resolve_run_path(source_teacher) != expert_run_dir(cfg):
        sys.exit(f"QBN_MMN_INIT: the source was distilled from {source_teacher}, not EXPERT_RUN {cfg.EXPERT_RUN}.")
    saved = th.load(path, map_location="cpu", weights_only=False)
    if "mmn" not in saved:
        sys.exit(f"QBN_MMN_INIT: {path} is not an MMN checkpoint (QBN_MMN=False).")

    if path.name.endswith("_finetuned.pt"):
        rounds_done = 0
    else:
        rounds = [r["round"] for r in metrics.get("qbn_dagger") or []]
        rounds_done = saved.get("dagger", {}).get("rounds_done", max(rounds, default=0))

    update = {k: settings[k] for k in INIT_SETTINGS if k in settings}
    for k, v in update.items():
        if getattr(cfg, k) != v:
            print(f"QBN_MMN_INIT: {k}={v} from the source (.fsm_env: {getattr(cfg, k)})")
    if settings.get("QBN_Q_TEMPERATURE", 0) != cfg.QBN_Q_TEMPERATURE:
        print(f"QBN_MMN_INIT: the source was fine-tuned with QBN_Q_TEMPERATURE="
              f"{settings.get('QBN_Q_TEMPERATURE', 0)}; DAgger uses {cfg.QBN_Q_TEMPERATURE}.")
    print(f"QBN_MMN_INIT: starting from {run_dirs.display_path(path)} "
          f"({'fine-tuned MMN' if rounds_done == 0 else f'after {rounds_done} QBN DAgger rounds'})")
    return cfg.model_copy(update=update), {"dir": path.parent, "file": path, "saved": saved,
                                           "metrics": metrics, "rounds_done": int(rounds_done)}


def mmn_from_checkpoint(expert, saved: dict, device):
    """Rebuild a saved MMN around expert (whose weights it replaces with the saved fine-tuned ones).
    Layer sizes are read from the saved weights."""
    import mmn as m
    import qbn_fsm as q

    sd = saved["mmn"]

    def qbn(name: str, bounded: bool):
        first, last = sd[f"{name}.encoder.0.weight"], sd[f"{name}.encoder.2.weight"]
        return q.QBN(first.shape[1], last.shape[0], first.shape[0], bounded_output=bounded,
                     quantiser=saved.get("quantiser", "tanh"))

    mmn = m.MMN(expert, qbn("hidden_qbn", True), qbn("obs_qbn", False), saved.get("obs_input", "raw"))
    mmn.load_state_dict(sd)
    return mmn.to(device).eval()


def save_mmn_checkpoint(mmn, cfg: FSMDistillationConfiguration, path: Path, **extra):
    """Save the MMN's weights and architecture settings (loadable with QBN_MMN_INIT)."""
    th.save({"mmn": mmn.state_dict(), "hidden_latent": cfg.QBN_HIDDEN_LATENT,
             "obs_latent": cfg.QBN_OBS_LATENT, "width": cfg.QBN_WIDTH, "quantiser": cfg.QBN_QUANTISER,
             "obs_input": cfg.QBN_OBS_INPUT, "seed": cfg.SEED, **extra}, path)


def load_demos(cfg: FSMDistillationConfiguration) -> dict[str, np.ndarray]:
    """Load the teacher's demonstrations from <EXPERT_RUN>/eval/demos.npz."""
    path = expert_run_dir(cfg) / run_dirs.DEMOS
    if not path.exists():
        sys.exit(f"No demonstrations at {path}. Save them first with simulation/simulation.py on that "
                 "run (TRAIN=False, EVALUATE=True, SAVE_DEMOS=True, RUN_ID in .sim_env).")
    with np.load(path) as f:
        demos = {k: f[k] for k in f.files}
    print(f"Loaded {len(demos['acts'])} expert (obs, action) pairs from {path}")
    return demos


def split_demos(demos: dict, val_fraction: float, rng: np.random.Generator) -> tuple[dict, dict]:
    """Split into training and validation sets by holding out whole episodes.

    Consecutive steps of an episode are similar, so splitting random rows would validate the student
    on near-copies of its training data.
    """
    if "episode" not in demos:
        sys.exit("Demos have no episode ids. Re-save them with simulation/simulation.py (TRAIN=False).")

    episodes = rng.permutation(np.unique(demos["episode"]))
    n_val = max(1, int(len(episodes) * val_fraction))
    if n_val >= len(episodes):
        sys.exit(f"Need more than {len(episodes)} episodes to hold out {val_fraction:.0%} for validation.")
    is_val = np.isin(demos["episode"], episodes[:n_val])

    keys = [k for k in ROW_KEYS if k in demos]
    train = {k: demos[k][~is_val] for k in keys}
    val = {k: demos[k][is_val] for k in keys}
    print(f"Training on {len(episodes) - n_val} episodes ({len(train['acts'])} rows), "
          f"validating on {n_val} ({len(val['acts'])} rows)")
    return train, val


def names(demos: dict, key: str) -> list[str] | None:
    """Return the feature or action names saved with the demonstrations (None for older files)."""
    return [str(n) for n in demos[key]] if key in demos else None


# ---------------------------------------------------------------------------
# Agreement with the teacher (any student with predict(obs, avail=None) -> actions)
# ---------------------------------------------------------------------------


def evaluate_agreement(predict, demos: dict) -> dict[str, float]:
    """Measure how often the student selects the teacher's action.

    Returns:
        dict: "accuracy" (unrestricted argmax), "masked_accuracy" (argmax over legal actions, as the
            student acts in SMAX) and "illegal_rate" (fraction of unrestricted choices that are illegal).
    """
    raw = predict(demos["obs"])
    masked = predict(demos["obs"], demos["avail"])
    illegal = demos["avail"][np.arange(len(raw)), raw] == 0
    return {
        "accuracy": float((raw == demos["acts"]).mean()),
        "masked_accuracy": float((masked == demos["acts"]).mean()),
        "illegal_rate": float(illegal.mean()),
    }


def format_agreement(predict, val_demos: dict) -> str:
    m = evaluate_agreement(predict, val_demos)
    return (
        f"val accuracy {m['accuracy']:.3f} | masked {m['masked_accuracy']:.3f} "
        f"| illegal {m['illegal_rate']:.3f}"
    )


# ---------------------------------------------------------------------------
# Network student (METHOD=bc / dagger)
# ---------------------------------------------------------------------------


def make_transitions(demos: dict) -> types.Transitions:
    """Wrap (obs, acts) as imitation Transitions; BC uses only obs and acts, the rest are placeholders."""
    obs = demos["obs"].astype(np.float32)
    n = len(obs)
    return types.Transitions(
        obs=obs,
        acts=demos["acts"],
        infos=np.array([{}] * n),
        next_obs=np.zeros_like(obs),
        dones=np.zeros(n, dtype=bool),
    )


def make_bc_trainer(
    cfg: FSMDistillationConfiguration, demos: dict, rng: np.random.Generator
) -> bc.BC:
    """Return a BC trainer for a feed-forward student with the teacher's observation and action sizes."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (demos["obs"].shape[1],), np.float32)
    action_space = gym.spaces.Discrete(demos["avail"].shape[1])
    policy = ActorCriticPolicy(
        observation_space=observation_space,
        action_space=action_space,
        # BC creates its own optimiser from optimizer_kwargs; this schedule is not used.
        lr_schedule=lambda _: cfg.BC_LR,
        net_arch=cfg.BC_HIDDEN_SIZES,
    )
    return bc.BC(
        observation_space=observation_space,
        action_space=action_space,
        policy=policy,
        demonstrations=make_transitions(demos),
        rng=rng,
        batch_size=cfg.BC_BATCH_SIZE,
        optimizer_kwargs={"lr": cfg.BC_LR},
        ent_weight=cfg.BC_ENT_WEIGHT,
        l2_weight=cfg.BC_L2_WEIGHT,
    )


def predict_actions(policy: ActorCriticPolicy, obs: np.ndarray, avail: np.ndarray | None = None) -> np.ndarray:
    """Return the student's most likely action per row, restricted to legal actions when avail is given."""
    with th.no_grad():
        obs_t = th.as_tensor(obs, dtype=th.float32, device=policy.device)
        logits = policy.get_distribution(obs_t).distribution.logits.cpu().numpy()
    if avail is not None:
        logits = np.where(avail.astype(bool), logits, -np.inf)
    return logits.argmax(axis=-1)


class NetworkStudent:
    """The BC network, with the same interface as TreeStudent for the DAgger loop."""

    def __init__(self, bc_trainer: bc.BC, epochs_per_round: int):
        self.bc_trainer = bc_trainer
        self.epochs_per_round = epochs_per_round

    def predict(self, obs: np.ndarray, avail: np.ndarray | None = None) -> np.ndarray:
        return predict_actions(self.bc_trainer.policy, obs, avail)

    def fit(self, data: dict):
        """Continue training on all rows collected so far."""
        self.bc_trainer.set_demonstrations(make_transitions(data))
        self.bc_trainer.train(n_epochs=self.epochs_per_round, progress_bar=False)

    def describe(self) -> str:
        return ""

    def save(self, stem: Path):
        path = stem.with_suffix(".zip")
        self.bc_trainer.policy.save(path)
        print(f"Saved student policy to {path}. Reload it as shown in this folder's README "
              "(ActorCriticPolicy.load fails under PyTorch's weights_only default).")


def train_bc(cfg: FSMDistillationConfiguration, train_demos: dict, val_demos: dict) -> NetworkStudent:
    """Clone the demonstrations into a feed-forward student, printing validation agreement each epoch."""
    bc_trainer = make_bc_trainer(cfg, train_demos, np.random.default_rng(cfg.SEED))
    student = NetworkStudent(bc_trainer, cfg.DAGGER_EPOCHS_PER_ROUND)

    epoch = 0

    def on_epoch_end():
        nonlocal epoch
        epoch += 1
        m = evaluate_agreement(student.predict, val_demos)
        RESULTS["bc"].append({"epoch": epoch, **m})
        save_metrics()
        print(f"epoch {epoch:3d} | val accuracy {m['accuracy']:.3f} | masked {m['masked_accuracy']:.3f} "
              f"| illegal {m['illegal_rate']:.3f}")

    bc_trainer.train(n_epochs=cfg.BC_EPOCHS, on_epoch_end=on_epoch_end, progress_bar=False)
    return student


# ---------------------------------------------------------------------------
# DAgger (METHOD=dagger / tree)
# ---------------------------------------------------------------------------


def make_expert_runner(cfg: FSMDistillationConfiguration):
    """Return the teacher's episode runner: Simulation.make_episode_runner on the teacher run,
    always against the heuristic red team and acting greedily.

    All simulation inputs are passed explicitly: the environment (ENV_NAME, ENV_KWARGS) and the
    teacher's policy settings come from the run's run.json, so the simulation and team env files are
    not read. Imported locally so that METHOD=bc does not load JAX or SMAX.

    Returns:
        tuple: (env, run_episode), with run_episode(rng, student=None, beta=1.0, record=None)
            -> (state_seq, won, blue_return, demos).
    """
    from simulation.simulation import Simulation
    from simulation.simulation_config.simulation_config import SimulationConfiguration
    from teams.team import BlueTeam, RedTeam
    from teams.teams_config.team_config import BlueTeamConfiguration, RedTeamConfiguration

    run_dir = expert_run_dir(cfg)
    if not (run_dir / run_dirs.WEIGHTS).exists():
        sys.exit(f"No trained weights at {run_dir / run_dirs.WEIGHTS}.")
    recorded = run_dirs.read_run_json(run_dir).get("config", {})
    env_settings = {k: recorded[k] for k in ("ENV_NAME", "ENV_KWARGS") if k in recorded}
    # _env_file=None: only the values given here and the class defaults; no env files are read.
    sim = Simulation(
        SimulationConfiguration(_env_file=None, MAP_NAME=cfg.MAP_NAME, TRAIN=False, TRAIN_TEAM="blue_team",
                                RUN_ID=run_dir.name, SEED=cfg.SEED, **env_settings),
        blue=BlueTeam(BlueTeamConfiguration(_env_file=None, ALG=cfg.ALG)),
        red=RedTeam(RedTeamConfiguration(_env_file=None, ALG="heuristic")),
    )
    env = sim.make_env()
    # Settings the teacher was trained with (layer sizes are read from the weights). Runs imported
    # before run.json recorded them use the policy module's defaults.
    policy_cfg = {**sim.train_config(), **recorded}
    policy = sim.blue.load_policy(env, policy_cfg, cfg.MAP_NAME, run_id=run_dir.name, greedy=True)
    print(f"Expert: {run_dir / run_dirs.WEIGHTS}")
    return env, sim.make_episode_runner(env, policy)


def play_episodes(run_episode, keys, student, beta: float, replay: dict | None = None
                  ) -> tuple[list[dict], float]:
    """Play one episode per key and return (the teacher-labelled demonstrations, win rate).

    replay: {"env", "dir", "n", "meta"} to save the first n episodes as replays.
    """
    episodes, wins = [], 0
    for i, key in enumerate(keys):
        if hasattr(student, "reset"):  # stateful students (the FSM) start each episode from the initial state
            student.reset()
        record = [] if replay and i < replay["n"] else None
        state_seq, won, blue_return, demos = run_episode(key, student=student, beta=beta, record=record)
        episodes.append(demos)
        wins += won
        if record:
            env, meta = replay["env"], replay["meta"]
            replay_export.save_replay(
                replay["dir"] / f"{meta['policy']}_ep{i:03d}.json", env, record,
                replay_export.env_info(env, state_seq[0][1].state),
                {**meta, "episode": i, "won": bool(won), "return": round(blue_return, 3)},
                replay_export.action_names(env),
            )
    return episodes, wins / len(keys)


def student_replay(cfg: FSMDistillationConfiguration, env, stem: Path, kind: str | None) -> dict | None:
    """Return replay settings for the final solo episodes (None when REPLAY_EPISODES=0).

    kind: "tree" or "fsm" when the replays record each unit's tree leaf or FSM state.
    """
    if cfg.REPLAY_EPISODES <= 0:
        return None
    # Stored with the student's files (<run>/students/<kind>/<student>/).
    print(f"Saving {cfg.REPLAY_EPISODES} replays of the student to {stem.parent}")
    return {
        "env": env,
        "dir": stem.parent,
        "n": cfg.REPLAY_EPISODES,
        "meta": {"alg": cfg.ALG, "map": cfg.MAP_NAME, "policy": cfg.METHOD, "seed": cfg.SEED,
                 "student_kind": kind, "model": stem.name, "student": stem.parent.name},
    }


def run_dagger(cfg: FSMDistillationConfiguration, student, train_demos: dict, val_demos: dict,
               stem: Path, kind: str | None = None) -> float:
    """Run DAgger from a student already fitted to train_demos. Each round the student plays
    (mixed with the teacher with probability beta), the teacher labels every state reached, and the
    student is refitted on all data. val_demos remain fixed so that agreement is comparable across
    rounds.

    Returns:
        float: the final student's solo win rate.
    """
    import jax

    env, run_episode = make_expert_runner(cfg)

    def act(obs_batch: np.ndarray, avail_batch: np.ndarray) -> np.ndarray:
        return student.predict(obs_batch, avail_batch).astype(np.int32)

    if cfg.DAGGER_BETA_RAMPDOWN > 0:
        beta_schedule = dagger.LinearBetaSchedule(cfg.DAGGER_BETA_RAMPDOWN)
    else:
        beta_schedule = lambda _: 0.0  # student acts from the first round

    data = {k: train_demos[k] for k in ("obs", "avail", "acts")}
    key = jax.random.PRNGKey(cfg.SEED)
    for round_num in range(1, cfg.DAGGER_ROUNDS + 1):
        beta = beta_schedule(round_num)
        key, *keys = jax.random.split(key, cfg.DAGGER_EPISODES_PER_ROUND + 1)
        episodes, win_rate = play_episodes(run_episode, keys, act, beta)

        # Aggregate: the new states, labelled with the teacher's actions.
        data = {k: np.concatenate([data[k]] + [d[k] for d in episodes]) for k in data}
        student.fit(data)

        extra = student.describe()
        RESULTS["dagger"].append({
            "round": round_num, "beta": float(beta), "rollout_win_rate": win_rate,
            "rows": int(len(data["acts"])), **evaluate_agreement(student.predict, val_demos),
        })
        save_metrics()
        print(
            f"round {round_num:3d} | beta {beta:.2f} | rollout win_rate {win_rate:.3f} "
            f"| rows {len(data['acts']):6d} | {format_agreement(student.predict, val_demos)}"
            + (f" | {extra}" if extra else "")
        )

    return evaluate_alone(cfg, student, val_demos, stem, cfg.DAGGER_EVAL_EPISODES, kind,
                          runner=(env, run_episode), key=key)


def evaluate_alone(cfg: FSMDistillationConfiguration, student, val_demos: dict, stem: Path,
                   n_episodes: int, kind: str | None = None, runner=None, key=None) -> float:
    """Play n_episodes with the student alone (beta = 0), save the first REPLAY_EPISODES as
    replays, and record the win rate and validation agreement in RESULTS["final"].

    Args:
        runner: (env, run_episode) from make_expert_runner, if already built.
        key: PRNG key from which the episodes are split (default: from SEED).

    Returns:
        float: the student's win rate.
    """
    import jax

    env, run_episode = runner or make_expert_runner(cfg)

    def act(obs_batch: np.ndarray, avail_batch: np.ndarray) -> np.ndarray:
        return student.predict(obs_batch, avail_batch).astype(np.int32)

    # The tree is called directly so that its leaves (self.state) are recorded in the replays.
    final_student = student if callable(student) else act
    key = jax.random.PRNGKey(cfg.SEED) if key is None else key
    _, *keys = jax.random.split(key, n_episodes + 1)
    _, win_rate = play_episodes(run_episode, keys, final_student, beta=0.0,
                                replay=student_replay(cfg, env, stem, kind))
    RESULTS["final"].update({"win_rate": win_rate, "eval_episodes": n_episodes,
                             **evaluate_agreement(student.predict, val_demos)})
    print(f"Student alone: win_rate {win_rate:.3f} over {n_episodes} episodes")
    return win_rate


def run_tree(cfg: FSMDistillationConfiguration, demos: dict, train_demos: dict, val_demos: dict,
             stem: Path):
    """METHOD=tree: fit a decision tree to the demonstrations, refine it with DAgger and return it."""
    from tree_policy import TreeStudent

    student = TreeStudent(
        n_actions=train_demos["avail"].shape[1],
        max_depth=cfg.TREE_MAX_DEPTH,
        min_samples_leaf=cfg.TREE_MIN_SAMPLES_LEAF,
        seed=cfg.SEED,
        feature_names=names(demos, "feature_names"),
        action_names=names(demos, "action_names"),
    )
    student.fit(train_demos)
    print(f"tree on demos | {format_agreement(student.predict, val_demos)} | {student.describe()}")
    run_dagger(cfg, student, train_demos, val_demos, stem, kind="tree")
    return student


# ---------------------------------------------------------------------------
# FSM from the teacher's memory (METHOD=qbn)
# ---------------------------------------------------------------------------


@th.no_grad()
def feature_rows(expert, obs: np.ndarray, device) -> np.ndarray:
    """Return the teacher's features f_t (mmn.TorchRNNQ.features) for flat observation rows."""
    rows = th.tensor(obs, dtype=th.float32).split(65536)
    return np.concatenate([expert.features(x.to(device)).cpu().numpy() for x in rows])


def run_qbn_fsm(cfg: FSMDistillationConfiguration, demos: dict, train: dict, val: dict, stem: Path,
                init: dict | None = None):
    """METHOD=qbn: quantise the teacher's hidden states and observations, extract and minimise
    the FSM, evaluate it offline (held-out episodes) and online (playing SMAX), and save it.
    init (load_mmn_init): start from a saved MMN instead of training the QBNs and fine-tuning."""
    import qbn_fsm as q

    if "hidden" not in train:
        sys.exit("Demos have no hidden states. Re-save them with simulation/simulation.py (TRAIN=False).")

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    flat = lambda x: x.reshape(len(x), -1).astype(np.float32)
    action_names = names(demos, "action_names") or [f"action_{a}" for a in range(train["avail"].shape[1])]
    n_actions = len(action_names)

    if cfg.QBN_OBS_INPUT == "features" and not cfg.QBN_MMN:
        sys.exit("QBN_OBS_INPUT=features requires QBN_MMN=True. Set QBN_OBS_INPUT=raw for the table method.")
    use_q = cfg.QBN_Q_TEMPERATURE > 0
    expert_q = None
    if cfg.QBN_MMN or use_q:
        # Verify that the teacher runs in PyTorch before training the QBNs.
        import mmn as m

        run_dir = expert_run_dir(cfg)
        if cfg.ALG not in m.RNN_Q_ALGS or not (run_dir / run_dirs.WEIGHTS).exists():
            sys.exit(f"QBN_MMN and QBN_Q_TEMPERATURE need the trained weights of an {'/'.join(m.RNN_Q_ALGS)} "
                     f"expert in a run folder (got ALG={cfg.ALG}, run {run_dir}). Set QBN_MMN=False and "
                     f"QBN_Q_TEMPERATURE=0 for the table method with hard action labels.")
        expert = m.TorchRNNQ(run_dir / run_dirs.WEIGHTS).to(device)
        train_seqs, val_seqs = m.sequences(train, device), m.sequences(val, device)
        port = m.check_port(expert, val_seqs, val)
        print(f"PyTorch expert reproduces the recorded actions on {port:.3f} of validation rows")
        if port < 0.95:
            sys.exit("The PyTorch copy of the expert doesn't match its demos (were they saved with "
                     "GREEDY=False, or by a different run?). Re-save greedy demos, or set QBN_MMN=False "
                     "and QBN_Q_TEMPERATURE=0.")
        if use_q:
            # Q-weighted targets from a frozen copy of the teacher, taken before fine-tuning.
            expert_q = m.ExpertQ(expert, train_seqs)
            expert_q.attach(train_seqs)
            expert_q.attach(val_seqs)
            print(f"Q-weighted loss | temperature {cfg.QBN_Q_TEMPERATURE} x typical Q gap "
                  f"{expert_q.scale:.4f} (median best - second-best legal Q)")

    if init is not None:
        # QBN_MMN_INIT: the source's MMN replaces QBN training and fine-tuning. Their history and
        # metrics are copied from the source. expert_q was taken from the original teacher above.
        source = init["metrics"]
        RESULTS["history"] = [{**r, "copied": True} for r in source.get("history", [])
                              if r.get("phase") != "qbn_dagger_finetune" or init["rounds_done"] > 0]
        qbn_metrics = {k: v for k, v in source.get("final", {}).items()
                       if k.startswith(("hidden_", "obs_val_", "mmn_accuracy_before", "mmn_q_regret_before"))}
        if expert_q is not None:
            qbn_metrics["q_scale"] = expert_q.scale
        return run_mmn(cfg, mmn_from_checkpoint(expert, init["saved"], device), train_seqs, val_seqs, val,
                       action_names, qbn_metrics, stem, device,
                       traj_episode=train["episode"][train_seqs["rows"][:, 0]], train=train,
                       expert_q=expert_q, init=init)

    # 1. Quantised bottleneck networks for the hidden state and the observation.
    qbn_args = {"width": cfg.QBN_WIDTH, "epochs": cfg.QBN_EPOCHS, "batch_size": cfg.QBN_BATCH_SIZE,
                "lr": cfg.QBN_LR, "device": device, "quantiser": cfg.QBN_QUANTISER}
    # With QBN_ACTION_WEIGHT > 0 the hidden QBN also learns to predict the teacher's action, so
    # memories leading to different actions receive different states. With QBN_Q_TEMPERATURE > 0,
    # only memories whose actions differ substantially in Q-value must be distinguished.
    q_targets = None
    if expert_q is not None and cfg.QBN_ACTION_WEIGHT > 0:
        q_targets = (expert_q.rows(train["hidden"], device), expert_q.rows(val["hidden"], device))
    hidden_qbn, hidden_mse, action_head, head_metrics = q.train_qbn(
        "hidden", flat(train["hidden"]), flat(val["hidden"]), cfg.QBN_HIDDEN_LATENT,
        bounded_output=True, actions=(train, val), action_weight=cfg.QBN_ACTION_WEIGHT,
        on_epoch=log_history("hidden_qbn"), q_targets=q_targets, temperature=cfg.QBN_Q_TEMPERATURE,
        **qbn_args
    )
    # The observation QBN reconstructs the teacher's features f_t or the raw observation o_t.
    obs_train, obs_val = flat(train["obs"]), flat(val["obs"])
    if cfg.QBN_OBS_INPUT == "features":
        obs_train, obs_val = (feature_rows(expert, x, device) for x in (obs_train, obs_val))
    obs_qbn, obs_mse, _, _ = q.train_qbn("obs", obs_train, obs_val,
                                         cfg.QBN_OBS_LATENT, bounded_output=False,
                                         on_epoch=log_history("obs_qbn"), **qbn_args)
    qbn_metrics = {"hidden_val_mse": hidden_mse,
                   "hidden_code_action_accuracy": head_metrics.get("val_action_acc"),
                   "obs_val_mse": obs_mse}
    if "val_q_regret" in head_metrics:
        qbn_metrics["hidden_code_q_regret"] = head_metrics["val_q_regret"]
    if expert_q is not None:
        qbn_metrics["q_scale"] = expert_q.scale

    if cfg.QBN_MMN:
        return run_mmn(cfg, m.MMN(expert, hidden_qbn, obs_qbn, cfg.QBN_OBS_INPUT), train_seqs, val_seqs, val,
                       action_names, qbn_metrics, stem, device,
                       traj_episode=train["episode"][train_seqs["rows"][:, 0]], train=train,
                       expert_q=expert_q)

    # 2. Discrete states (hidden codes) and input symbols (observation codes).
    hidden_dim = flat(train["hidden"]).shape[1]
    start_code = q.encode(hidden_qbn, np.zeros((1, hidden_dim), np.float32), device)
    train_h = q.encode(hidden_qbn, flat(train["hidden"]), device)
    state_book = q.CodeBook(np.concatenate([start_code, train_h]))  # the teacher starts with zero memory
    start = state_book.index[start_code[0].tobytes()]
    state_ids, _ = state_book.lookup(train_h)

    train_o = q.encode(obs_qbn, flat(train["obs"]), device)
    obs_book = q.CodeBook(train_o)
    obs_ids, _ = obs_book.lookup(train_o)

    # 3. Transitions and per-state actions from the teacher's trajectories, then minimisation.
    table, visits, action_counts, determinism = q.build_fsm(
        state_ids, obs_ids, train["acts"], q.trajectories(train), start, len(state_book), n_actions
    )
    trajs = q.trajectories(train)
    events = np.array([(i, prev, obs_ids[r], state_ids[r]) for i, rows in enumerate(trajs)
                       for prev, r in zip([start, *state_ids[rows[:-1]]], rows)], dtype=np.int64)
    RESULTS["discovery"] = discovery_curve(events, np.array([train["episode"][r[0]] for r in trajs]))
    print(f"Discovery | after {RESULTS['discovery'][-1]['episodes']} episodes: "
          f"{RESULTS['discovery'][-1]['states']} states, {RESULTS['discovery'][-1]['symbols']} symbols")
    if cfg.QBN_MINIMISE:
        outputs = action_counts.argmax(axis=1)
        outputs[action_counts.sum(axis=1) == 0] = -1  # the start state never acts
        block = q.minimise(table, outputs)
    else:
        block = np.arange(len(state_book))
    n_states = int(block.max()) + 1
    merged_table, merged_visits = {}, {}
    for (s, o), nxt in table.items():
        key = (int(block[s]), int(o))
        merged_table[key] = int(block[nxt])
        merged_visits[key] = merged_visits.get(key, 0) + visits[(s, o)]
    merged_counts = np.zeros((n_states, n_actions), dtype=np.int64)
    np.add.at(merged_counts, block, action_counts)
    policy = q.FSMPolicy(merged_table, merged_counts, int(block[start]), obs_qbn, obs_book, device)

    print(
        f"FSM | states {len(state_book)} -> {n_states} after minimisation | obs symbols {len(obs_book)} "
        f"| transitions {len(merged_table)} | determinism {determinism:.3f}"
    )
    print_states(merged_counts, action_names)

    # 4. Offline evaluation on the held-out episodes.
    val_state_ids, unseen_states = state_book.lookup(q.encode(hidden_qbn, flat(val["hidden"]), device))
    val_o = q.encode(obs_qbn, flat(val["obs"]), device)
    val_obs_ids, unseen_obs = obs_book.lookup(val_o)
    metrics = q.evaluate_offline(policy, val, block[val_state_ids], val_obs_ids, val_o)
    metrics.update({
        **qbn_metrics,
        "raw_states": len(state_book),
        "states": n_states,
        "obs_symbols": len(obs_book),
        "transitions": len(merged_table),
        "determinism": determinism,
        "unseen_state_rate": float(unseen_states.mean()),
        "unseen_obs_rate": float(unseen_obs.mean()),
    })
    print(
        f"val | teacher-forced accuracy {metrics['teacher_forced_accuracy']:.3f} "
        f"| closed-loop accuracy {metrics['closed_loop_accuracy']:.3f} "
        f"| fallback {metrics['fallback_rate']:.3f} | unseen states {metrics['unseen_state_rate']:.3f} "
        f"| unseen obs {metrics['unseen_obs_rate']:.3f}"
    )

    # 5. Online evaluation: the FSM plays SMAX alone.
    if cfg.FSM_EVAL_EPISODES > 0:
        import jax

        env, run_episode = make_expert_runner(cfg)
        keys = jax.random.split(jax.random.PRNGKey(cfg.SEED), cfg.FSM_EVAL_EPISODES)
        policy.steps = policy.fallbacks = 0
        _, win_rate = play_episodes(run_episode, keys, policy, beta=0.0,
                                    replay=student_replay(cfg, env, stem, kind="fsm"))
        metrics["win_rate"] = win_rate
        metrics["online_fallback_rate"] = policy.fallbacks / max(policy.steps, 1)
        print(f"FSM alone: win_rate {win_rate:.3f} over {cfg.FSM_EVAL_EPISODES} episodes "
              f"| fallback {metrics['online_fallback_rate']:.3f}")

    RESULTS["final"].update(metrics)
    save_fsm(cfg, stem, policy.start, merged_table, merged_visits, merged_counts, action_names,
             obs_book.codes, metrics)
    th.save(
        {
            "hidden_qbn": hidden_qbn.state_dict(),
            "action_head": action_head.state_dict() if action_head is not None else None,
            "action_weight": cfg.QBN_ACTION_WEIGHT,
            "obs_qbn": obs_qbn.state_dict(),
            "hidden_dim": hidden_dim,
            "obs_dim": flat(train["obs"]).shape[1],
            "hidden_latent": cfg.QBN_HIDDEN_LATENT,
            "obs_latent": cfg.QBN_OBS_LATENT,
            "width": cfg.QBN_WIDTH,
            "quantiser": cfg.QBN_QUANTISER,
            "obs_input": cfg.QBN_OBS_INPUT,
            "state_codes": state_book.codes,
            "state_block": block,
            "obs_codes": obs_book.codes,
        },
        stem.with_name(f"{stem.name}_qbn.pt"),
    )
    print(f"Saved the QBNs and codebooks to {stem.name}_qbn.pt")


def run_mmn(cfg: FSMDistillationConfiguration, mmn, train_seqs: dict, val_seqs: dict, val: dict,
            action_names: list[str], qbn_metrics: dict, stem: Path, device, traj_episode,
            train: dict, expert_q=None, init: dict | None = None):
    """QBN_MMN: insert the trained QBNs into the teacher's GRU (a Moore machine network),
    optionally fine-tune it (on the demonstrations, then with DAgger), extract and minimise its FSM,
    and evaluate and save it. expert_q (mmn.ExpertQ, QBN_Q_TEMPERATURE > 0) enables Q-weighted
    fine-tuning and Q-regret metrics. init (load_mmn_init): mmn is a loaded checkpoint, so
    fine-tuning is skipped and DAgger starts, or continues, from it.

    Saves <stem>_finetuned.pt (the MMN after fine-tuning, before DAgger) and <stem>_qbn.pt (the
    final MMN, the FSM's codebooks and, after DAgger, the state needed to continue it)."""
    import mmn as m
    import qbn_fsm as q

    # 2. The MMN, before and after fine-tuning.
    mmn.eval()
    finetuned_path = stem.with_name(f"{stem.name}_finetuned.pt")
    if init is None:
        start = m.val_metrics(mmn, val_seqs)
        before = start["val_mmn_accuracy"]
        print(f"MMN (QBNs inserted, no fine-tuning) | val accuracy {before:.3f}"
              + (f" | val Q regret {start['val_q_regret']:.3f}" if "val_q_regret" in start else ""))
        if cfg.QBN_FINETUNE_EPOCHS > 0:
            RESULTS["history"].append({"phase": "finetune", "epoch": 0, **start})
            m.finetune(mmn, train_seqs, val_seqs, cfg.QBN_FINETUNE_EPOCHS, cfg.QBN_FINETUNE_BATCH_SIZE,
                       cfg.QBN_FINETUNE_LR, on_epoch=log_history("finetune"),
                       temperature=cfg.QBN_Q_TEMPERATURE, max_grad_norm=cfg.QBN_MAX_GRAD_NORM)
        mmn.eval()
    else:
        source = init["metrics"].get("final", {})
        before = source.get("mmn_accuracy_before_finetune")
        start = ({"val_q_regret": source["mmn_q_regret_before_finetune"]}
                 if "mmn_q_regret_before_finetune" in source else {})
        loaded = m.val_metrics(mmn, val_seqs)
        RESULTS["init_from"] = {"source": run_dirs.display_path(init["dir"]), "file": init["file"].name,
                                "rounds_done": init["rounds_done"],
                                "val_mmn_accuracy": loaded["val_mmn_accuracy"]}
        print(f"Loaded MMN | val accuracy {loaded['val_mmn_accuracy']:.3f}"
              + (f" | val Q regret {loaded['val_q_regret']:.3f}" if "val_q_regret" in loaded else "")
              + " (QBN training and fine-tuning skipped)")
    if init is None or init["rounds_done"] == 0:
        save_mmn_checkpoint(mmn, cfg, finetuned_path)
        print(f"Saved the fine-tuned MMN to {finetuned_path.name}")

    # 2b. DAgger: the MMN plays, the teacher labels the states reached, and the MMN is fine-tuned on
    # all data. The FSM is then extracted from the demonstrations and the DAgger games.
    runner, dagger_state = None, None
    if cfg.QBN_DAGGER_ROUNDS > 0:
        runner, train_seqs, traj_episode, dagger_state = run_qbn_dagger(
            cfg, mmn, train, train_seqs, val_seqs, device, expert_q=expert_q, init=init)
    elif init is not None and init["rounds_done"] > 0:
        dagger_state = init["saved"].get("dagger")  # kept, so the student can be continued again
        RESULTS["qbn_dagger"] = [{**r, "copied": True} for r in init["metrics"].get("qbn_dagger") or []]

    # 3. FSM: every state, symbol and transition the MMN visits on the training trajectories.
    fsm = m.extract(mmn, train_seqs, len(action_names))
    RESULTS["discovery"] = discovery_curve(fsm["events"], traj_episode)
    last = RESULTS["discovery"][-1]
    print(f"Discovery | after {last['episodes']} episodes: {last['states']} states, "
          f"{last['symbols']} symbols, {last['transitions']} transitions")
    if cfg.QBN_MINIMISE:
        # Equivalent states rank actions identically (so they act alike under any legal-action mask)
        # and have equivalent transitions.
        _, outputs = np.unique(np.argsort(-fsm["q"], axis=1, kind="stable"), axis=0, return_inverse=True)
        block = q.minimise(fsm["table"], outputs.ravel())
    else:
        block = np.arange(len(fsm["state_codes"]))
    n_states = int(block.max()) + 1
    merged_table, merged_visits = {}, {}
    for (s, o), nxt in fsm["table"].items():
        k = (int(block[s]), int(o))
        merged_table[k] = int(block[nxt])
        merged_visits[k] = merged_visits.get(k, 0) + fsm["visits"][(s, o)]
    merged_counts = np.zeros((n_states, len(action_names)), dtype=np.int64)
    np.add.at(merged_counts, block, fsm["action_counts"])
    print(f"FSM | states {len(fsm['state_codes'])} -> {n_states} after minimisation "
          f"| obs symbols {len(fsm['obs_codes'])} | transitions {len(merged_table)} "
          f"| determinism {fsm['determinism']:.3f}")
    print_states(merged_counts, action_names)

    # 4. Offline evaluation on the held-out episodes.
    policy = m.MMNPolicy(mmn, fsm, block, device)
    metrics = m.evaluate_offline(policy, mmn, val_seqs, val)
    # Q regret needs the teacher's Q-values (QBN_Q_TEMPERATURE > 0 in this run). The value before
    # fine-tuning may instead come from a QBN_MMN_INIT source that used Q-weighting, so each is
    # recorded only when available.
    now = m.val_metrics(mmn, val_seqs)
    metrics.update({
        **qbn_metrics,
        "mmn_accuracy_before_finetune": before,
        **({"mmn_q_regret_before_finetune": start["val_q_regret"]} if "val_q_regret" in start else {}),
        **({"mmn_q_regret": now["val_q_regret"]} if "val_q_regret" in now else {}),
        "raw_states": len(fsm["state_codes"]),
        "states": n_states,
        "obs_symbols": len(fsm["obs_codes"]),
        "transitions": len(merged_table),
        "determinism": fsm["determinism"],
    })
    print(f"val | teacher-forced accuracy {metrics['teacher_forced_accuracy']:.3f} "
          f"| closed-loop accuracy {metrics['closed_loop_accuracy']:.3f} "
          f"| table misses {metrics['table_miss_rate']:.3f}")

    # 5. Online evaluation: the FSM plays SMAX alone.
    if cfg.FSM_EVAL_EPISODES > 0:
        import jax

        env, run_episode = runner or make_expert_runner(cfg)
        keys = jax.random.split(jax.random.PRNGKey(cfg.SEED), cfg.FSM_EVAL_EPISODES)
        policy.steps = policy.misses = 0
        _, win_rate = play_episodes(run_episode, keys, policy, beta=0.0,
                                    replay=student_replay(cfg, env, stem, kind="fsm"))
        metrics["win_rate"] = win_rate
        metrics["online_table_miss_rate"] = policy.misses / max(policy.steps, 1)
        print(f"FSM alone: win_rate {win_rate:.3f} over {cfg.FSM_EVAL_EPISODES} episodes "
              f"| table misses {metrics['online_table_miss_rate']:.3f}")

    RESULTS["final"].update(metrics)
    rankings = [[action_names[a] for a in np.argsort(-fsm["q"][block == b][0], kind="stable")]
                for b in range(n_states)]
    save_fsm(cfg, stem, int(block[0]), merged_table, merged_visits, merged_counts, action_names,
             fsm["obs_codes"], metrics, rankings=rankings)
    # The MMN (fine-tuned teacher and both QBNs), the codebooks and, after DAgger, its state.
    save_mmn_checkpoint(mmn, cfg, stem.with_name(f"{stem.name}_qbn.pt"), state_codes=fsm["state_codes"],
                        state_block=block, obs_codes=fsm["obs_codes"],
                        **({"dagger": dagger_state} if dagger_state is not None else {}))
    print(f"Saved the MMN and codebooks to {stem.name}_qbn.pt")


DAGGER_KEYS = ("obs", "avail", "acts", "episode", "agent", "step")


def run_qbn_dagger(cfg: FSMDistillationConfiguration, mmn, train: dict, train_seqs: dict,
                   val_seqs: dict, device, expert_q=None, init: dict | None = None):
    """QBN_DAGGER_ROUNDS > 0: DAgger with the MMN as the student. With expert_q
    (QBN_Q_TEMPERATURE > 0), the new games also receive the original teacher's Q-values for the
    Q-weighted loss.

    Each round the MMN plays QBN_DAGGER_EPISODES_PER_ROUND games; each unit follows the teacher with
    probability beta (decreasing to 0 over QBN_DAGGER_BETA_RAMPDOWN rounds) and the MMN otherwise.
    The teacher runs alongside and labels every step. The games are added to the demonstrations as
    complete per-unit trajectories (the MMN has memory), and the MMN is fine-tuned on all data for
    QBN_DAGGER_EPOCHS_PER_ROUND epochs.

    Records one row per round in RESULTS["qbn_dagger"] (round 0 is before DAgger).

    With QBN_DAGGER_KEEP_BEST (and QBN_DAGGER_EVAL_EPISODES > 0), the MMN from the round with the
    highest solo win rate (ties: lower validation Q regret, otherwise accuracy) is restored at the
    end, and the FSM is extracted from it. The round is recorded in
    RESULTS["final"]["qbn_dagger_best_round"].

    Continuing (init with rounds_done = k > 0): rounds are numbered k+1 onwards, with beta, game
    seeds and fine-tuning epochs as in an uninterrupted run. The source's rows are copied into
    RESULTS["qbn_dagger"], and its DAgger games and optimiser state are restored if its checkpoint
    holds them (checkpoints saved before they were added do not). The loaded MMN, re-evaluated on
    the same solo games, competes for the best round under the source's best round number.

    Returns:
        tuple: (runner, aggregated training sequences, the episode of each trajectory, state), where
        state ("data", "optimiser", "rounds_done", "best_round") is saved to continue later.
    """
    import jax
    import mmn as m

    env, run_episode = make_expert_runner(cfg)
    student = m.MMNStudent(mmn, device)
    if cfg.QBN_DAGGER_BETA_RAMPDOWN > 0:
        beta_schedule = dagger.LinearBetaSchedule(cfg.QBN_DAGGER_BETA_RAMPDOWN)
    else:
        beta_schedule = lambda _: 0.0  # the MMN acts from the first round

    # The same games every round for the solo win rate, so rounds differ only in the MMN.
    eval_keys = jax.random.split(jax.random.PRNGKey(cfg.SEED + 1), max(cfg.QBN_DAGGER_EVAL_EPISODES, 1))

    def alone_win_rate():
        if cfg.QBN_DAGGER_EVAL_EPISODES <= 0:
            return None
        return play_episodes(run_episode, eval_keys, student, beta=0.0)[1]

    data = {k: train[k] for k in DAGGER_KEYS}
    next_episode = int(data["episode"].max()) + 1_000_000  # DAgger games receive their own episode IDs.
    done = init["rounds_done"] if init is not None else 0
    saved_state = init["saved"].get("dagger") if done else None
    if saved_state is not None:
        data = {k: np.concatenate([data[k], saved_state["data"][k]]) for k in DAGGER_KEYS}
        next_episode = int(data["episode"].max()) + 1
        train_seqs = m.sequences(data, device)
        if expert_q is not None:
            expert_q.attach(train_seqs)
    elif done:
        print(f"QBN DAgger: the source checkpoint has no saved DAgger games or optimiser state; rounds "
              f"{done + 1}+ train on the demonstrations and new games only, with a new optimiser.")

    first = {"round": 0, "beta": None, "rows": int(len(data["acts"])), "new_rows": 0,
             **m.val_metrics(mmn, val_seqs), "alone_win_rate": alone_win_rate()}
    if done:
        # The loaded MMN is the source's best (or last) round, labelled with that round's number.
        first["round"] = saved_state.get("best_round", done) if saved_state else \
            init["metrics"].get("final", {}).get("qbn_dagger_best_round", done)
        RESULTS["qbn_dagger"] = [{**r, "copied": True} for r in init["metrics"].get("qbn_dagger") or []]
        RESULTS["final"]["qbn_dagger_loaded_alone_win_rate"] = first["alone_win_rate"]
        print(f"QBN DAgger: continuing after round {done} from the MMN of round {first['round']}")
    else:
        RESULTS["qbn_dagger"] = [first]
    save_metrics()

    keep_best = cfg.QBN_DAGGER_KEEP_BEST and cfg.QBN_DAGGER_EVAL_EPISODES > 0
    best = {"score": None, "round": 0, "weights": None}

    def consider(row: dict):
        """Store the MMN's weights if this round improves on the best so far."""
        if not keep_best:
            return
        # Higher win rate first; then lower Q regret (or higher accuracy without teacher Q-values).
        tiebreak = -row["val_q_regret"] if "val_q_regret" in row else row.get("val_mmn_accuracy", 0.0)
        score = (row["alone_win_rate"], tiebreak)
        if best["score"] is None or score > best["score"]:
            best.update(score=score, round=row["round"],
                        weights={k: v.detach().clone() for k, v in mmn.state_dict().items()})

    consider(first)
    print(f"QBN DAgger round {first['round']} | val MMN accuracy {first['val_mmn_accuracy']:.3f}"
          + (f" | alone win_rate {first['alone_win_rate']:.3f}" if first["alone_win_rate"] is not None else ""))

    # One optimiser for all rounds: a fresh Adam optimiser moves nearly every weight by about the
    # learning rate in its first steps, which caused large swings between rounds.
    dagger_lr = cfg.QBN_DAGGER_LR or cfg.QBN_FINETUNE_LR
    optimiser = th.optim.Adam(mmn.parameters(), lr=dagger_lr)
    if saved_state is not None and saved_state.get("optimiser") is not None:
        optimiser.load_state_dict(saved_state["optimiser"])
        for group in optimiser.param_groups:
            group["lr"] = dagger_lr

    key = jax.random.PRNGKey(cfg.SEED + 2)
    for _ in range(done):  # skip the source's games, so that continued rounds play new ones
        key = jax.random.split(key, cfg.QBN_DAGGER_EPISODES_PER_ROUND + 1)[0]
    for round_num in range(done + 1, done + cfg.QBN_DAGGER_ROUNDS + 1):
        beta = float(beta_schedule(round_num))
        key, *keys = jax.random.split(key, cfg.QBN_DAGGER_EPISODES_PER_ROUND + 1)
        episodes, rollout_win_rate = play_episodes(run_episode, keys, student, beta)

        # The new games as per-unit trajectories, labelled by the teacher.
        for d in episodes:
            d["episode"] = np.full(len(d["acts"]), next_episode)
            next_episode += 1
        new = {k: np.concatenate([d[k] for d in episodes]) for k in DAGGER_KEYS}
        # Measured before training: agreement with the teacher on the states the MMN now visits.
        new_seqs = m.sequences(new, device)
        if expert_q is not None:
            expert_q.attach(new_seqs)
        stats = m.rollout_stats(mmn, new_seqs)

        data = {k: np.concatenate([data[k], new[k]]) for k in DAGGER_KEYS}
        train_seqs = m.sequences(data, device)
        if expert_q is not None:
            expert_q.attach(train_seqs)
        fit = m.finetune(mmn, train_seqs, val_seqs, cfg.QBN_DAGGER_EPOCHS_PER_ROUND,
                         cfg.QBN_FINETUNE_BATCH_SIZE, dagger_lr, optimiser=optimiser,
                         max_grad_norm=cfg.QBN_MAX_GRAD_NORM,
                         prefix=f"QBN DAgger round {round_num} fine-tune",
                         on_epoch=log_history("qbn_dagger_finetune",
                                              offset=(round_num - 1) * cfg.QBN_DAGGER_EPOCHS_PER_ROUND),
                         temperature=cfg.QBN_Q_TEMPERATURE)
        mmn.eval()

        row = {"round": round_num, "beta": beta, "rollout_win_rate": rollout_win_rate,
               "rows": int(len(data["acts"])), "new_rows": int(len(new["acts"])), **stats, **fit,
               "alone_win_rate": alone_win_rate()}
        RESULTS["qbn_dagger"].append(row)
        consider(row)
        save_metrics()
        print(f"QBN DAgger round {round_num:3d} | beta {beta:.2f} | rollout win_rate {rollout_win_rate:.3f} "
              f"| on-policy accuracy {stats['on_policy_accuracy']:.3f} "
              + (f"| on-policy Q regret {stats['on_policy_q_regret']:.3f} " if "on_policy_q_regret" in stats else "")
              + f"| states {stats['states_visited']} "
              f"| symbols {stats['symbols_visited']} | val MMN accuracy {fit.get('val_mmn_accuracy', float('nan')):.3f}"
              + (f" | alone win_rate {row['alone_win_rate']:.3f}" if row["alone_win_rate"] is not None else ""))

    if keep_best:
        last_round = RESULTS["qbn_dagger"][-1]["round"]
        if best["round"] != last_round:
            mmn.load_state_dict(best["weights"])
            mmn.eval()
        RESULTS["final"]["qbn_dagger_best_round"] = best["round"]
        RESULTS["final"]["qbn_dagger_best_alone_win_rate"] = best["score"][0]
        save_metrics()
        print(f"QBN DAgger: keeping the MMN from round {best['round']} (alone win_rate "
              f"{best['score'][0]:.3f})" + ("" if best["round"] != last_round else ", the last round"))

    # Everything needed to continue DAgger later (QBN_MMN_INIT): the DAgger games (the
    # demonstrations are reloaded from the teacher), the optimiser and the round reached.
    is_dagger = data["episode"] >= int(train["episode"].max()) + 1_000_000
    state = {"data": {k: v[is_dagger] for k, v in data.items()},
             "optimiser": optimiser.state_dict(),
             "rounds_done": done + cfg.QBN_DAGGER_ROUNDS,
             "best_round": best["round"] if keep_best else done + cfg.QBN_DAGGER_ROUNDS}
    return (env, run_episode), train_seqs, data["episode"][train_seqs["rows"][:, 0]], state


def discovery_curve(events: np.ndarray, traj_episode: np.ndarray) -> list[dict]:
    """Count the distinct states, symbols and transitions revealed by the training episodes.

    Args:
        events: (N, 4) rows of (trajectory, state, symbol, next state) in visit order.
        traj_episode: the episode of each trajectory.

    Returns:
        One entry per episode, in order, with the cumulative counts. A flattening curve indicates
        that the demonstrations cover the machine; a rising curve indicates that more episodes
        would reveal more states.
    """
    ep = traj_episode[events[:, 0]]
    _, rank = np.unique(ep, return_inverse=True)
    n_ep = int(rank.max()) + 1 if len(rank) else 0
    cols = {
        "states": np.concatenate([events[:, 1], events[:, 3]]),
        "symbols": events[:, 2],
        "transitions": events[:, 1] * (int(events[:, 2].max()) + 1) + events[:, 2] if len(events) else events[:, 1],
    }
    ranks = {"states": np.concatenate([rank, rank]), "symbols": rank, "transitions": rank}
    out = {"episodes": np.arange(1, n_ep + 1)}
    for name, values in cols.items():
        # episode rank at which each distinct value first appears
        order = np.argsort(ranks[name], kind="stable")
        _, first = np.unique(values[order], return_index=True)
        out[name] = np.cumsum(np.bincount(ranks[name][order][first], minlength=n_ep))
    out["rows"] = np.cumsum(np.bincount(rank, minlength=n_ep))
    return [{k: int(v[i]) for k, v in out.items()} for i in range(n_ep)]


def print_states(action_counts: np.ndarray, action_names: list[str], top: int = 15):
    """Print the most visited states and their most frequent actions."""
    for s in np.argsort(-action_counts.sum(axis=1))[:top]:
        visits = action_counts[s].sum()
        if visits == 0:
            continue
        acts = ", ".join(
            f"{action_names[a]} {action_counts[s, a] / visits:.0%}"
            for a in np.argsort(-action_counts[s])[:3]
            if action_counts[s, a]
        )
        print(f"  state {s:4d} | visits {visits:6d} | {acts}")


def save_fsm(cfg, stem: Path, start: int, table: dict, visits: dict, action_counts: np.ndarray,
             action_names: list[str], obs_codes: np.ndarray, metrics: dict,
             rankings: list[list[str]] | None = None):
    """Save the machine as JSON to <stem>_fsm.json. rankings (QBN_MMN): each state's actions,
    best first; the state takes the first legal one."""
    import qbn_fsm as q

    states = []
    for s, counts in enumerate(action_counts):
        state = {
            "id": s,
            "visits": int(counts.sum()),
            "action_counts": {action_names[a]: int(n) for a, n in enumerate(counts) if n},
        }
        if rankings is not None:
            state["action_ranking"] = rankings[s]
        states.append(state)
    fsm = {
        "expert": {"alg": cfg.ALG, "map": cfg.MAP_NAME},
        "start_state": start,
        "action_names": action_names,
        "metrics": metrics,
        "states": states,
        "obs_symbols": [q.code_str(c) for c in obs_codes],
        "transitions": [
            {"from": s, "obs": o, "to": nxt, "count": visits[(s, o)]}
            for (s, o), nxt in sorted(table.items())
        ],
    }
    path = stem.with_name(f"{stem.name}_fsm.json")
    path.write_text(json.dumps(fsm, indent=1))
    print(f"Saved FSM to {path}")


# ---------------------------------------------------------------------------


def run_fsm_distillation(expert_run: Path | str | None = None):
    """Distil the teacher run (expert_run, otherwise EXPERT_RUN in .fsm_env, otherwise the newest
    blue run with weights and demonstrations) into the student selected by METHOD."""
    cfg = resolve_expert(fsm_distill_config, expert_run)
    print(f"Method: {cfg.METHOD}, expert: {cfg.ALG} on {cfg.MAP_NAME} ({cfg.EXPERT_RUN})")
    cfg, init = load_mmn_init(cfg)  # before the seed and split, which it may replace
    th.manual_seed(cfg.SEED)

    demos = load_demos(cfg)
    train_demos, val_demos = split_demos(demos, cfg.VAL_FRACTION, np.random.default_rng(cfg.SEED))

    # Save in the teacher's run (<run>/students/), alongside its demonstrations. Each distillation
    # has its own <kind>/<timestamp>[_<STUDENT_LABEL>]/ folder (kind derived from the settings,
    # e.g. qbn-h5o4), so none is overwritten.
    student_dir = run_dirs.create_student_directory(expert_run_dir(cfg), cfg.model_dump(), cfg.STUDENT_LABEL)
    stem = student_dir / f"{cfg.METHOD}_{cfg.ALG}_{cfg.MAP_NAME}"
    print(f"Saving the student to {student_dir}")
    # Metrics are written after every epoch or round, and once more at the end.
    METRICS_FILE.update(path=stem.with_name(f"{stem.name}_metrics.json"), cfg=cfg)
    RESULTS["final"]["status"] = "running"
    save_metrics()

    if cfg.METHOD == "qbn":
        run_qbn_fsm(cfg, demos, train_demos, val_demos, stem, init=init)
    else:
        if cfg.METHOD == "tree":
            student = run_tree(cfg, demos, train_demos, val_demos, stem)
        else:
            student = train_bc(cfg, train_demos, val_demos)
            if cfg.METHOD == "dagger":
                run_dagger(cfg, student, train_demos, val_demos, stem)
            elif cfg.BC_EVAL_EPISODES > 0:
                # BC is offline; this plays the finished student in SMAX to measure its win rate.
                evaluate_alone(cfg, student, val_demos, stem, cfg.BC_EVAL_EPISODES)
            else:
                RESULTS["final"].update(evaluate_agreement(student.predict, val_demos))
        student.save(stem)

    RESULTS["final"]["status"] = "finished"
    save_metrics()
    print(f"Saved metrics to {METRICS_FILE['path']}")


if __name__ == "__main__":
    run_fsm_distillation()
