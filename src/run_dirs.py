"""Output folders: one folder per training run of the blue-team expert.

    output/<MAP_NAME>/<ALG>/<run_id>/
        run.json                 config, status, timings, final training win rate
        train/                   simulation.py (TRAIN=True)
            weights.safetensors  the expert's agent network
            metrics.csv          per-update training metrics
        eval/                    simulation.py (EVALUATE=True; overwritten by each evaluation of this run)
            summary.json         win rate, returns, episode lengths
            demos.npz            expert demonstrations for distillation
            expert_ep<i>.json    replays for the visualizer
        students/                fsm_distillation.py, one folder per distillation (never overwritten)
            <METHOD>_<student_time>[_<STUDENT_LABEL>]/
                <METHOD>_<ALG>_<MAP>_metrics.json      settings, per-epoch / per-round / final metrics
                <METHOD>_<ALG>_<MAP>.zip               network student (bc, dagger)
                <METHOD>_<ALG>_<MAP>.pkl, _rules.txt   decision tree (tree)
                <METHOD>_<ALG>_<MAP>_fsm.json, _qbn.pt finite-state machine (qbn)
                <METHOD>_ep<i>.json                    replays of the student playing alone
            (students saved before these folders existed sit directly in students/)

run_id is "<YYYYMMDD-HHMMSS>" plus "_<RUN_LABEL>" when a label is set, so runs sort by time;
student folders are named the same way after their METHOD.
Only the standard library is used, so any stage can import this without JAX or PyTorch.
"""

import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SRC_DIR / "output"
RUN_FOLDERS = ["train", "eval", "students"]

WEIGHTS = "train/weights.safetensors"
TRAIN_METRICS = "train/metrics.csv"
DEMOS = "eval/demos.npz"

# Where weights lived before run folders; imported into a run on first use
LEGACY_MODELS_DIR = SRC_DIR / "blue_team_policy" / "results" / "models"
LEGACY_DEMOS_DIR = SRC_DIR / "blue_team_policy" / "results" / "demos"


def timestamped(label: str = "") -> str:
    """"<YYYYMMDD-HHMMSS>" plus "_<label>" (made filename-safe) when a label is given."""
    name = datetime.now().strftime("%Y%m%d-%H%M%S")
    label = re.sub(r"[^A-Za-z0-9.-]+", "-", label).strip("-")
    return f"{name}_{label}" if label else name


def create_run_directory(map_name: str, alg: str, label: str = "") -> Path:
    """Create output/<map_name>/<alg>/<timestamp>[_<label>]/ with its train/eval/students folders."""
    run_dir = OUTPUT_DIR / map_name / alg / timestamped(label)
    for folder in RUN_FOLDERS:
        (run_dir / folder).mkdir(parents=True, exist_ok=True)
    return run_dir


def create_student_directory(students_dir: Path, method: str, label: str = "") -> Path:
    """Create <students_dir>/<method>_<timestamp>[_<label>]/ for one distillation."""
    student_dir = students_dir / f"{method}_{timestamped(label)}"
    student_dir.mkdir(parents=True, exist_ok=False)
    return student_dir


def find_run(map_name: str, alg: str, run_id: str | None = None, require: str = WEIGHTS) -> Path | None:
    """The run folder to use: run_id if given (it must exist), else the newest run containing
    `require` (by default, trained weights). None if there is no such run."""
    alg_dir = OUTPUT_DIR / map_name / alg
    if run_id:
        run_dir = alg_dir / run_id
        if not run_dir.is_dir():
            raise FileNotFoundError(f"No run {run_id} in {alg_dir}")
        return run_dir
    runs = sorted(p for p in alg_dir.glob("*") if (p / require).exists()) if alg_dir.is_dir() else []
    return runs[-1] if runs else None


def import_legacy_run(map_name: str, alg: str) -> Path | None:
    """Copy results/models/<alg>_<map>.safetensors (+ metrics) into a new run labelled "imported".

    Returns the new run folder, or None if there are no legacy weights.
    """
    weights = LEGACY_MODELS_DIR / f"{alg}_{map_name}.safetensors"
    if not weights.exists():
        return None
    run_dir = create_run_directory(map_name, alg, "imported")
    shutil.copy2(weights, run_dir / WEIGHTS)
    metrics = weights.with_name(f"{alg}_{map_name}_metrics.csv")
    if metrics.exists():
        shutil.copy2(metrics, run_dir / TRAIN_METRICS)
    write_run_json(run_dir, {
        "map": map_name, "alg": alg, "status": "trained", "imported_from": str(weights),
        "note": "Weights trained before run folders existed; the training config was not recorded.",
    })
    print(f"Imported {weights.name} into {run_dir}")
    return run_dir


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
