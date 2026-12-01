"""Output folders: where every run, evaluation and student is saved, and how they are named.

    output/<MAP>/
        blue/<ALG>/<run>/                       a teacher: blue trained against the heuristic red team
        red/<ALG>/vs-<opponent>/<run>/          red trained against a blue FSM, e.g. vs-blue-qmix-fsm-h5o4

    <run>/
        run.json                 config, status, timings, final training win rate
        train/                   simulation.py (TRAIN=True)
            weights.safetensors  the agent network
            metrics.csv          per-update training metrics
        eval/                    simulation.py (EVALUATE=True) against the run's own opponent: the
                                 heuristic for blue, the FSM it trained against for red
            summary.json         win rate, returns, episode lengths
            demos.npz            demonstrations (a teacher's are what distillation learns from)
            expert_ep<i>.json    replays for the visualizer
        eval_vs_<opponent>/      the same against another opponent, e.g. eval_vs_blue-qmix (red
                                 against a blue network) or eval_vs_red-vdn (blue against a red one)
        students/                fsm_distillation.py (teachers only), never overwritten
            <kind>/<student>/    kind from the student's settings: qbn-h5o4 (QBN_HIDDEN_LATENT=5,
                                 QBN_OBS_LATENT=4), tree-d40 (TREE_MAX_DEPTH=40), bc, dagger
                <METHOD>_<ALG>_<MAP>_metrics.json      settings, per-epoch / per-round / final metrics
                <METHOD>_<ALG>_<MAP>.zip               network student (bc, dagger)
                <METHOD>_<ALG>_<MAP>.pkl, _rules.txt   decision tree (tree)
                <METHOD>_<ALG>_<MAP>_fsm.json, _qbn.pt finite-state machine (qbn)
                <METHOD>_ep<i>.json                    replays of the student playing alone

<run> and <student> are "<YYYY-MM-DD>_<HHMMSS>" plus "_<label>" when RUN_LABEL / STUDENT_LABEL is
set, so they sort by time. Everything else in a path is derived from the settings, so a path always
says who learned, with what, and against what.

Only the standard library is used, so any stage can import this without JAX or PyTorch.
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
TRAIN_METRICS = "train/metrics.csv"
DEMOS = "eval/demos.npz"
STUDENTS = "students"

# Where weights lived before run folders; imported into a run on first use
LEGACY_MODELS_DIR = SRC_DIR / "blue_team_policy" / "results" / "models"

STAMP_FORMAT = "%Y-%m-%d_%H%M%S"
STAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{6}(_.+)?$")


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

def team_name(team: str) -> str:
    """"blue" / "red" from "blue_team" / "red_team" (or already short)."""
    name = team.removesuffix("_team")
    if name not in TEAMS:
        raise ValueError(f"Unknown team {team!r}; expected one of {TEAMS}")
    return name


def clean_label(label: str | None) -> str:
    """label made filename-safe ("" if none)."""
    return re.sub(r"[^A-Za-z0-9.-]+", "-", label or "").strip("-")


def timestamped(label: str | None = "", when: datetime | None = None) -> str:
    """"<YYYY-MM-DD>_<HHMMSS>" plus "_<label>" when a label is given."""
    name = (when or datetime.now()).strftime(STAMP_FORMAT)
    label = clean_label(label)
    return f"{name}_{label}" if label else name


def student_kind(settings: dict) -> str:
    """The student's folder from its .fsm_env settings: qbn-h<HIDDEN>o<OBS>, tree-d<DEPTH> (tree
    for unlimited depth), or the METHOD itself (bc, dagger)."""
    method = settings["METHOD"]
    if method == "qbn":
        return f"qbn-h{settings['QBN_HIDDEN_LATENT']}o{settings['QBN_OBS_LATENT']}"
    if method == "tree":
        depth = settings.get("TREE_MAX_DEPTH")
        return f"tree-d{depth}" if depth else "tree"
    return method


def network_opponent(team: str, alg: str) -> str:
    """A trained network as an opponent: blue-qmix, red-vdn."""
    return f"{team_name(team)}-{alg}"


def fsm_opponent(student_dir: Path) -> str:
    """An extracted FSM as an opponent, from its student folder: blue-qmix-fsm-h5o4."""
    where = parse_path(student_dir)
    if not where or where.get("kind") is None:
        raise ValueError(f"{student_dir} is not a student folder output/<MAP>/blue/<ALG>/<run>/students/<kind>/<student>")
    return f"{network_opponent(where['team'], where['alg'])}-fsm-{where['kind'].removeprefix('qbn-')}"


def eval_folder(opponent: str | None = None) -> str:
    """eval against the run's own opponent, eval_vs_<opponent> against another."""
    return f"eval_vs_{opponent}" if opponent else "eval"


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------

def alg_dir(map_name: str, team: str, alg: str, opponent: str | None = None) -> Path:
    """output/<map>/blue/<alg>, or output/<map>/red/<alg>/vs-<opponent> (red/<alg> without one)."""
    path = OUTPUT_DIR / map_name / team_name(team) / alg
    return path / f"vs-{opponent}" if opponent else path


def create_run_directory(map_name: str, team: str, alg: str, label: str = "",
                         opponent: str | None = None) -> Path:
    """Create a new run folder (see alg_dir) with its train/eval/students folders. A red run needs
    its opponent (fsm_opponent)."""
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
    """Every run folder, optionally only one team / map / algorithm, oldest first."""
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
    """The student folders of a teacher run, students/<kind>/<student>, oldest first."""
    found = [p for p in (run_dir / STUDENTS).glob("*/*") if p.is_dir() and STAMP_RE.match(p.name)]
    return sorted(found, key=lambda p: p.name)


def find_run(map_name: str, team: str, alg: str, run_id: str | None = None,
             require: str = WEIGHTS) -> Path | None:
    """The run folder to use: run_id if given (it must exist; for red, under any opponent), else
    the newest run containing `require` (by default, trained weights). None if there is none."""
    runs = iter_runs(team, map_name, alg)
    if run_id:
        matches = [p for p in runs if p.name == run_id]
        if not matches:
            raise FileNotFoundError(f"No run {run_id} in {alg_dir(map_name, team, alg)}")
        if len(matches) > 1:
            raise FileNotFoundError(f"Run {run_id} is in more than one folder: {[display_path(p) for p in matches]}")
        return matches[0]
    runs = [p for p in runs if (p / require).exists()]
    return runs[-1] if runs else None


def newest_expert_run(require: tuple[str, ...] = (WEIGHTS, DEMOS)) -> Path | None:
    """The newest teacher (blue run, any map and algorithm) containing every file in `require`."""
    runs = [p for p in iter_runs("blue") if all((p / f).exists() for f in require)]
    return max(runs, key=lambda p: p.name) if runs else None


def parse_path(path: str | Path) -> dict:
    """What a path inside output/ is: map, team, alg, opponent (red), run, kind and student (for
    paths inside a student folder). Keys that don't apply are None; {} outside output/."""
    try:
        parts = resolve_run_path(path).relative_to(OUTPUT_DIR).parts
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
    """The run folder that path is in (or is)."""
    p = resolve_run_path(path)
    for candidate in [p, *p.parents]:
        if is_run_dir(candidate):
            return candidate
        if candidate == OUTPUT_DIR:
            break
    return None


def student_dir_of(path: str | Path) -> Path | None:
    """The student folder that path is in (or is): <run>/students/<kind>/<student>."""
    p = resolve_run_path(path)
    for candidate in [p, *p.parents]:
        if candidate.parent.parent.name == STUDENTS and STAMP_RE.match(candidate.name):
            return candidate
        if candidate == OUTPUT_DIR:
            break
    return None


def resolve_run_path(path: str | Path) -> Path:
    """A path given as absolute, or relative to src/ (output/...) or to rl_fsm/ (src/output/...),
    whichever exists; relative to src/ if none does."""
    # abspath, not resolve(): normalises without following symlinks, so a linked folder keeps its place
    path = Path(path).expanduser()
    if path.is_absolute():
        return Path(os.path.abspath(path))
    for base in (SRC_DIR, SRC_DIR.parent):
        if (base / path).exists():
            return Path(os.path.abspath(base / path))
    return Path(os.path.abspath(SRC_DIR / path))


def display_path(path: Path) -> str:
    """path relative to src/ when inside it, else absolute."""
    try:
        return str(Path(path).relative_to(SRC_DIR))
    except ValueError:
        return str(path)


def import_legacy_run(map_name: str, alg: str) -> Path | None:
    """Copy results/models/<alg>_<map>.safetensors (+ metrics) into a new blue run labelled "imported".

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
    """Commit of the vendored JaxMARL, recorded so runs can be reproduced."""
    try:
        return subprocess.run(
            ["git", "-C", str(SRC_DIR.parents[1] / "JaxMARL"), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
