"""Output folder layout: where runs, evaluations and students are saved, and how they are named.

    output/<MAP>/
        blue/<ALG>/<run>/                       teacher: blue trained against the heuristic red team
        red/<ALG>/vs-<opponent>/<run>/          red trained against a fixed blue: an FSM (vs-blue-qmix-fsm-h5o4),
                                                the teacher network (vs-blue-qmix, the oracle baseline) or
                                                SMAX's scripted policy (vs-blue-heuristic, the naive baseline)

    <run>/
        run.json                 config, status, timings, final training win rate
        train/                   simulation.py (TRAIN=True)
            weights.safetensors  the agent network
            metrics.csv          per-update training metrics
        eval/                    simulation.py (EVALUATE=True), against the run's own opponent
                                 (blue: the heuristic; red: the blue it trained against)
            summary.json         win rate, returns, episode lengths
            demos.npz            demonstrations (used by distillation for teachers)
            expert_ep<i>.json    replays for the viewer
        eval_vs_<opponent>/      as eval/, against another opponent, e.g. eval_vs_blue-qmix (red
                                 against a blue network) or eval_vs_red-vdn (blue against a red network)
        students/                fsm_distillation.py (teachers only); never overwritten
            <kind>/<student>/    kind derived from the settings: qbn-h5o4 (QBN_HIDDEN_LATENT=5,
                                 QBN_OBS_LATENT=4), tree-d40 (TREE_MAX_DEPTH=40), bc, dagger
                <METHOD>_<ALG>_<MAP>_metrics.json      settings and per-epoch, per-round and final metrics
                <METHOD>_<ALG>_<MAP>.zip               network student (bc, dagger)
                <METHOD>_<ALG>_<MAP>.pkl, _rules.txt   decision tree (tree)
                <METHOD>_<ALG>_<MAP>_fsm.json, _qbn.pt finite-state machine (qbn)
                <METHOD>_ep<i>.json                    replays of the student playing alone

<run> and <student> are "<YYYY-MM-DD>_<HHMMSS>", followed by "_<label>" when RUN_LABEL or
STUDENT_LABEL is set, so they sort chronologically. All other path components are derived from the
settings, so a path identifies the learner, its algorithm and its opponent.

Uses only the standard library, so any stage can import it without JAX or PyTorch.
"""

import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SRC_DIR / "output"
RUN_FOLDERS = ["train", "eval", "students"]
TEAMS = ("blue", "red")

WEIGHTS = "train/weights.safetensors"
# Final parameters when the run's weights are the best test checkpoint (KEEP_BEST_WEIGHTS).
WEIGHTS_FINAL = "train/weights_final.safetensors"
TRAIN_METRICS = "train/metrics.csv"
DEMOS = "eval/demos.npz"
STUDENTS = "students"

# Location of weights saved before run folders existed; imported into a run on first use.
LEGACY_MODELS_DIR = SRC_DIR / "blue_team_policy" / "results" / "models"

STAMP_FORMAT = "%Y-%m-%d_%H%M%S"
STAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{6}(_.+)?$")


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

def team_name(team: str) -> str:
    """Return "blue" or "red" for "blue_team" or "red_team" (short names are accepted)."""
    name = team.removesuffix("_team")
    if name not in TEAMS:
        raise ValueError(f"Unknown team {team!r}; expected one of {TEAMS}")
    return name


def clean_label(label: str | None) -> str:
    """Return label with characters unsafe for file names replaced ("" if None)."""
    return re.sub(r"[^A-Za-z0-9.-]+", "-", label or "").strip("-")


def timestamped(label: str | None = "", when: datetime | None = None) -> str:
    """Return "<YYYY-MM-DD>_<HHMMSS>", followed by "_<label>" when a label is given."""
    name = (when or datetime.now()).strftime(STAMP_FORMAT)
    label = clean_label(label)
    return f"{name}_{label}" if label else name


def student_kind(settings: dict) -> str:
    """Return the student kind derived from its .fsm_env settings: qbn-h<HIDDEN>o<OBS>,
    tree-d<DEPTH> (tree for unlimited depth), or the METHOD (bc, dagger)."""
    method = settings["METHOD"]
    if method == "qbn":
        return f"qbn-h{settings['QBN_HIDDEN_LATENT']}o{settings['QBN_OBS_LATENT']}"
    if method == "tree":
        depth = settings.get("TREE_MAX_DEPTH")
        return f"tree-d{depth}" if depth else "tree"
    return method


def network_opponent(team: str, alg: str) -> str:
    """Return the opponent name of a trained network, e.g. blue-qmix or red-vdn."""
    return f"{team_name(team)}-{alg}"


def fsm_opponent(student_dir: Path) -> str:
    """Return the opponent name of an extracted FSM from its student folder, e.g. blue-qmix-fsm-h5o4."""
    where = parse_path(student_dir)
    if not where or where.get("kind") is None:
        raise ValueError(f"{student_dir} is not a student folder output/<MAP>/blue/<ALG>/<run>/students/<kind>/<student>")
    return f"{network_opponent(where['team'], where['alg'])}-fsm-{where['kind'].removeprefix('qbn-')}"


def eval_folder(opponent: str | None = None) -> str:
    """Return "eval" for the run's own opponent, or "eval_vs_<opponent>" for another opponent."""
    return f"eval_vs_{opponent}" if opponent else "eval"


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------

def alg_dir(map_name: str, team: str, alg: str, opponent: str | None = None) -> Path:
    """Return output/<map>/blue/<alg>, or output/<map>/red/<alg>/vs-<opponent> (red/<alg> if none)."""
    path = OUTPUT_DIR / map_name / team_name(team) / alg
    return path / f"vs-{opponent}" if opponent else path


def create_run_directory(map_name: str, team: str, alg: str, label: str = "",
                         opponent: str | None = None) -> Path:
    """Create a run folder (see alg_dir) with train/, eval/ and students/. Red runs require an
    opponent (see fsm_opponent)."""
    red = team_name(team) == "red"
    if red and not opponent:
        raise ValueError("A red run is filed under the opponent it trains against; pass opponent")
    run_dir = alg_dir(map_name, team, alg, opponent if red else None) / timestamped(label)
    for folder in RUN_FOLDERS:
        (run_dir / folder).mkdir(parents=True, exist_ok=True)
    return run_dir


def create_student_directory(run_dir: Path, settings: dict, label: str = "") -> Path:
    """Create <run_dir>/students/<kind>/<timestamp>[_<label>]/ for one distillation."""
    student_dir = run_dir / STUDENTS / student_kind(settings) / timestamped(label)
    student_dir.mkdir(parents=True, exist_ok=False)
    return student_dir


def is_run_dir(path: Path) -> bool:
    return path.is_dir() and STAMP_RE.match(path.name) is not None and (
        (path / "run.json").exists() or (path / "train").is_dir())


def iter_runs(team: str | None = None, map_name: str | None = None, alg: str | None = None) -> list[Path]:
    """Return all run folders, optionally filtered by team, map and algorithm, oldest first."""
    teams = [team_name(team)] if team else list(TEAMS)
    maps = [OUTPUT_DIR / map_name] if map_name else sorted(p for p in OUTPUT_DIR.glob("*") if p.is_dir())
    runs = []
    for m in maps:
        for t in teams:
            for a in ([m / t / alg] if alg else sorted((m / t).glob("*"))):
                # blue/<alg>/<run>; red/<alg>/vs-<opponent>/<run>
                candidates = a.glob("vs-*/*") if t == "red" else a.glob("*")
                runs.extend(p for p in candidates if is_run_dir(p))
    return sorted(runs, key=lambda p: p.name)


def iter_students(run_dir: Path) -> list[Path]:
    """Return a teacher run's student folders (students/<kind>/<student>), oldest first."""
    found = [p for p in (run_dir / STUDENTS).glob("*/*") if p.is_dir() and STAMP_RE.match(p.name)]
    return sorted(found, key=lambda p: p.name)


def find_run(map_name: str, team: str, alg: str, run_id: str | None = None,
             require: str = WEIGHTS, opponent: str | None = None) -> Path | None:
    """Return the run folder run_id (which must exist; red runs are searched under all opponents),
    or else the newest run containing `require` (default: trained weights), restricted for red to
    runs against `opponent` when given. Returns None if no run matches."""
    runs = iter_runs(team, map_name, alg)
    if run_id:
        matches = [p for p in runs if p.name == run_id]
        if not matches:
            raise FileNotFoundError(f"No run {run_id} in {alg_dir(map_name, team, alg)}")
        if len(matches) > 1:
            raise FileNotFoundError(f"Run {run_id} is in more than one folder: {[display_path(p) for p in matches]}")
        return matches[0]
    runs = [p for p in runs if (p / require).exists()
            and (opponent is None or team_name(team) != "red" or p.parent.name == f"vs-{opponent}")]
    return runs[-1] if runs else None


def newest_expert_run(require: tuple[str, ...] = (WEIGHTS, DEMOS)) -> Path | None:
    """Return the newest teacher (blue run, any map or algorithm) containing every file in `require`."""
    runs = [p for p in iter_runs("blue") if all((p / f).exists() for f in require)]
    return max(runs, key=lambda p: p.name) if runs else None


def parse_path(path: str | Path) -> dict:
    """Parse a path inside output/ into map, team, alg, opponent (red), run, kind and student (for
    paths in a student folder). Inapplicable keys are None; returns {} outside output/."""
    p = resolve_run_path(path)
    try:
        parts = p.relative_to(OUTPUT_DIR).parts
    except ValueError:
        try:  # path reached through a symlink: compare resolved paths
            parts = p.resolve().relative_to(OUTPUT_DIR.resolve()).parts
        except ValueError:
            return {}
    if len(parts) < 3 or parts[1] not in TEAMS:
        return {}
    out = dict.fromkeys(("map", "team", "alg", "opponent", "run", "kind", "student"))
    out.update(map=parts[0], team=parts[1], alg=parts[2])
    rest = list(parts[3:])
    if out["team"] == "red" and rest and rest[0].startswith("vs-"):
        out["opponent"] = rest.pop(0).removeprefix("vs-")
    if rest:
        out["run"] = rest.pop(0)
    if len(rest) >= 3 and rest[0] == STUDENTS:
        out.update(kind=rest[1], student=rest[2])
    return out


def run_dir_of(path: str | Path) -> Path | None:
    """Return the run folder containing path (or path itself)."""
    p = resolve_run_path(path)
    for candidate in [p, *p.parents]:
        if is_run_dir(candidate):
            return candidate
        if candidate == OUTPUT_DIR:
            break
    return None


def student_dir_of(path: str | Path) -> Path | None:
    """Return the student folder (<run>/students/<kind>/<student>) containing path, or path itself."""
    p = resolve_run_path(path)
    for candidate in [p, *p.parents]:
        if candidate.parent.parent.name == STUDENTS and STAMP_RE.match(candidate.name):
            return candidate
        if candidate == OUTPUT_DIR:
            break
    return None


def resolve_run_path(path: str | Path) -> Path:
    """Resolve a path that is absolute or relative to src/ (output/...) or rl_fsm/ (src/output/...),
    whichever exists; otherwise relative to src/."""
    # abspath rather than resolve(): normalise without following symlinks.
    path = Path(path).expanduser()
    if path.is_absolute():
        return Path(os.path.abspath(path))
    for base in (SRC_DIR, SRC_DIR.parent):
        if (base / path).exists():
            return Path(os.path.abspath(base / path))
    return Path(os.path.abspath(SRC_DIR / path))


def display_path(path: Path) -> str:
    """Return path relative to src/ if it is inside src/, otherwise absolute."""
    try:
        return str(Path(path).relative_to(SRC_DIR))
    except ValueError:
        return str(path)


def import_legacy_run(map_name: str, alg: str) -> Path | None:
    """Copy results/models/<alg>_<map>.safetensors (and metrics) into a new blue run labelled "imported".

    Returns the new run folder, or None if there are no legacy weights.
    """
    weights = LEGACY_MODELS_DIR / f"{alg}_{map_name}.safetensors"
    if not weights.exists():
        return None
    run_dir = create_run_directory(map_name, "blue", alg, "imported")
    shutil.copy2(weights, run_dir / WEIGHTS)
    metrics = weights.with_name(f"{alg}_{map_name}_metrics.csv")
    if metrics.exists():
        shutil.copy2(metrics, run_dir / TRAIN_METRICS)
    write_run_json(run_dir, {
        "map": map_name, "alg": alg, "team": "blue_team", "status": "trained", "imported_from": str(weights),
        "note": "Weights trained before run folders existed; the training config was not recorded.",
    })
    print(f"Imported {weights.name} into {run_dir}")
    return run_dir


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def read_run_json(run_dir: Path) -> dict:
    path = run_dir / "run.json"
    return json.loads(path.read_text()) if path.exists() else {}


def write_run_json(run_dir: Path, updates: dict) -> dict:
    """Merge updates into run_dir/run.json (creating it) and return the result."""
    info = {"run_id": run_dir.name, **read_run_json(run_dir), **updates}
    (run_dir / "run.json").write_text(json.dumps(info, indent=1, default=str))
    return info


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str))


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def jaxmarl_commit() -> str | None:
    """Return the commit of the vendored JaxMARL, recorded for reproducibility."""
    try:
        return subprocess.run(
            ["git", "-C", str(SRC_DIR.parents[1] / "JaxMARL"), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
