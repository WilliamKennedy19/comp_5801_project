"""SMAX pipeline viewer: a FastAPI application that serves the pipeline's saved results.

It only reads files; it does not train or run SMAX. Start it from the repository root (rl_fsm/):

    .venv/bin/python viz/server.py      # http://127.0.0.1:8050

Folder layout (defined in src/run_dirs.py):
    output/<map>/blue/<alg>/<run>/                  teachers
    output/<map>/red/<alg>/vs-<opponent>/<run>/     red runs, e.g. vs-blue-qmix-fsm-h5o4 (FSM),
                                                    vs-blue-qmix (teacher, oracle), vs-blue-heuristic (naive)
    <run>/  run.json, train/{weights.safetensors, metrics.csv},
            eval/{summary.json, demos.npz, expert_ep*.json}, eval_vs_<opponent>/ (as eval/),
            students/<kind>/<student>/{<method>_<alg>_<map>*, <method>_ep*.json}
            (students saved before per-student folders are directly in students/)
    blue_team_policy/results/{models,demos}, fsm_distillation/results/models   (older layout)

Set SMAX_VIZ_SRC to read another copy of src/ with the same layout.
"""

import csv
import json
import math
import os
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("SMAX_VIZ_SRC", HERE.parent / "src")).resolve()
OUTPUT_DIR = SRC / "output"
LEGACY_EXPERT_DIR = SRC / "blue_team_policy" / "results" / "models"
LEGACY_DEMOS_DIR = SRC / "blue_team_policy" / "results" / "demos"
LEGACY_STUDENT_DIR = SRC / "fsm_distillation" / "results" / "models"

# TreeStudent must be importable to unpickle tree_<alg>_<map>.pkl, and run_dirs (standard library
# only) defines the folder layout. Both are loaded from this repository, even when SMAX_VIZ_SRC
# points to a copy of the results.
sys.path.insert(0, str(HERE.parent / "src" / "fsm_distillation"))
sys.path.insert(0, str(HERE.parent / "src"))
import run_dirs  # noqa: E402

run_dirs.SRC_DIR, run_dirs.OUTPUT_DIR = SRC, OUTPUT_DIR

METHODS = ("bc", "dagger", "tree", "qbn")
ALGS = ("pqn_vdn", "transf_qmix", "ippo", "iql", "vdn", "qmix", "shaq")
MAX_POINTS = 400  # training curves are reduced to at most this many points per run

def finite(x):
    """Return x with every NaN or infinity replaced by None, recursively. Training writes NaN when
    a loss diverges; Python's json accepts it, but it is not valid JSON for the browser."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x


class FiniteJSONResponse(JSONResponse):
    """JSON response with NaN and infinity sent as null (shown as gaps or "—" in the viewer)."""

    def render(self, content) -> bytes:
        return super().render(finite(content))


app = FastAPI(title="SMAX pipeline visualizer", default_response_class=FiniteJSONResponse)


def split_stem(stem: str) -> tuple[str, str]:
    """Split a stem such as "vdn_5m_vs_6m" into ("vdn", "5m_vs_6m"); algorithm names may contain "_"."""
    for alg in ALGS:
        if stem.startswith(alg + "_"):
            return alg, stem[len(alg) + 1 :]
    alg, _, map_name = stem.partition("_")
    return alg, map_name


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def rel(path: Path) -> str:
    return Path(os.path.normpath(path)).relative_to(SRC).as_posix()


def inside_src(relpath: str) -> Path:
    """Resolve a path sent by the browser, rejecting any that leaves SRC through "..". Symlinked
    folders inside SRC are followed (normpath, not resolve)."""
    path = Path(os.path.normpath(SRC / relpath))
    if not path.is_relative_to(SRC) or not path.exists():
        raise HTTPException(404, f"Not found: {relpath}")
    return path


def runs() -> list[Path]:
    """Return every run folder (teachers and red runs), oldest first."""
    return run_dirs.iter_runs() if OUTPUT_DIR.exists() else []


def other_evals(run: Path) -> list[dict]:
    """Return the run's evaluations against opponents other than its own (<run>/eval_vs_<opponent>/)."""
    out = []
    for d in sorted(run.glob("eval_vs_*")):
        s = read_json(d / "summary.json")
        if s:
            # Evaluations with EVAL_MAX_STEPS are in eval_vs_<opponent>_steps<N>/; max_steps is
            # recorded in summaries saved since that setting existed (default 100).
            out.append({"opponent": s.get("enemy") or d.name.removeprefix("eval_vs_"), "folder": rel(d),
                        "max_steps": s.get("max_steps", 100),
                        "win_rate": s.get("win_rate"), "episodes": s.get("episodes"),
                        "mean_length": s.get("mean_episode_length"),
                        "opponent_run": s.get("opponent_run") or s.get("enemy_run")})
    return out


# ---------------------------------------------------------------------------
# Stage 1: blue team (teacher) training and evaluation
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _metrics(path: str, mtime: float) -> dict[str, list[float]]:
    """Return a training metrics CSV as columns, mapping both trainer formats to common names.

    IPPO logs "returns" and its training (sampled) win rate; the Q-learning trainers log
    "returned_episode_returns" and a greedy test win rate as win_rate.
    """
    with open(path) as f:
        rows = [{k: float(v) for k, v in r.items() if v not in ("", None)} for r in csv.DictReader(f)]
    rows.sort(key=lambda r: r.get("env_step", 0))
    step = max(1, len(rows) // MAX_POINTS)
    rows = rows[::step] + ([rows[-1]] if rows and (len(rows) - 1) % step else [])

    def col(*names):
        for n in names:
            if rows and n in rows[0]:
                return [r.get(n) for r in rows]
        return None

    return {
        "env_step": col("env_step"),
        "win_rate": col("win_rate"),
        "returns": col("returns", "returned_episode_returns"),
        "loss": col("loss", "total_loss"),
    }


def metrics(path: Path) -> dict | None:
    return _metrics(str(path), path.stat().st_mtime) if path.exists() else None


def fsm_ref(path: str | None) -> dict | None:
    """Describe the FSM a red run trained against, from the _qbn.pt path in its run.json: the
    student ID as returned by /api/students, the teacher's map, algorithm and run, and the
    student's kind (e.g. qbn-h5o4) and folder name."""
    if not path:
        return None
    where = run_dirs.parse_path(path)
    if not where.get("run"):
        return {"path": path}
    file = run_dirs.resolve_run_path(path)
    stem = file.name.removesuffix("_qbn.pt")
    try:
        folder = rel(file.parent)
    except ValueError:  # reached through a symlink from outside src/
        folder = rel(file.parent.resolve())
    return {"path": path, "id": f"{folder}/{stem}", "map": where["map"], "alg": where["alg"],
            "run_id": where["run"], "kind": where["kind"], "student_id": where["student"]}


def expert_entries() -> list[dict]:
    """Return one entry per trained run (team "blue_team" for teachers, "red_team" for red runs
    against a blue FSM), plus legacy results/models weights not yet imported into a run."""
    out, imported = [], set()
    for run in runs():
        info = read_json(run / "run.json")
        imported.add(info.get("imported_from"))
        weights, csv_path = run / "train" / "weights.safetensors", run / "train" / "metrics.csv"
        if not weights.exists() and not csv_path.exists():
            continue  # e.g. a folder containing only student replays
        summary = read_json(run / "eval" / "summary.json")
        where = run_dirs.parse_path(run)
        red = where["team"] == "red"
        out.append({
            "id": rel(run), "alg": where["alg"],
            "team": "red_team" if red else "blue_team",
            "map": where["map"], "run_id": run.name, "opponent": where["opponent"] or "heuristic",
            "other_evals": other_evals(run),
            "label": info.get("label") or ("imported" if info.get("imported_from") else ""),
            "status": info.get("status", "trained" if weights.exists() else "unknown"),
            "started": info.get("started"), "finished": info.get("finished"),
            "metrics": rel(csv_path) if csv_path.exists() else None,
            "demos": rel(run / "eval" / "demos.npz") if (run / "eval" / "demos.npz").exists() else None,
            "eval_win_rate": summary.get("win_rate"), "eval_episodes": summary.get("episodes"),
            "eval_mean_return": summary.get("mean_return"),
            "eval_mean_length": summary.get("mean_episode_length"),
            "opponent_fsm": fsm_ref(info.get("blue_fsm") or summary.get("blue_fsm")) if red else None,
            # Red oracle baseline: the teacher run red trained against (run.json "blue_run").
            "opponent_run": info.get("blue_run") if red else None,
            "config": info.get("config"),
        })
    for weights in sorted(LEGACY_EXPERT_DIR.glob("*.safetensors")) if LEGACY_EXPERT_DIR.exists() else []:
        if str(weights) in imported:
            continue
        alg, map_name = split_stem(weights.stem)
        csv_path = weights.with_name(f"{weights.stem}_metrics.csv")
        demos = LEGACY_DEMOS_DIR / f"{weights.stem}_demos.npz"
        out.append({
            "id": rel(weights), "alg": alg, "team": "blue_team", "map": map_name, "run_id": "results/models", "label": "legacy",
            "status": "trained", "metrics": rel(csv_path) if csv_path.exists() else None,
            "demos": rel(demos) if demos.exists() else None, "eval_win_rate": None, "eval_episodes": None,
        })
    for e in out:
        m = metrics(SRC / e["metrics"]) if e["metrics"] else None
        wr = [w for w in (m or {}).get("win_rate") or [] if w is not None]
        e.update({
            "final_win_rate": wr[-1] if wr else None,
            "best_win_rate": max(wr) if wr else None,
            "env_steps": m["env_step"][-1] if m and m["env_step"] else None,
            "win_rate_kind": "training (sampled)" if e["alg"] == "ippo" else "greedy test",
        })
    return out


@app.get("/api/experts")
def experts():
    return expert_entries()


@app.get("/api/metrics")
def training_metrics(path: str):
    """Training curves from one metrics CSV (path relative to src/)."""
    return metrics(inside_src(path))


@lru_cache(maxsize=16)
def _demo_stats(path: str, mtime: float) -> dict:
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    n_actions = d["avail"].shape[1]
    names = [str(n) for n in d["action_names"]] if "action_names" in d else [f"action_{a}" for a in range(n_actions)]
    episodes = np.unique(d["episode"])
    lengths = (
        [int(d["step"][d["episode"] == e].max()) + 1 for e in episodes]
        if "step" in d else [int((d["episode"] == e).sum()) for e in episodes]
    )
    return {
        "rows": int(len(d["acts"])),
        "episodes": int(len(episodes)),
        "obs_dim": int(np.prod(d["obs"].shape[1:])),
        "action_names": names,
        "action_counts": np.bincount(d["acts"], minlength=n_actions).tolist(),
        "legal_rate": d["avail"].mean(axis=0).round(3).tolist(),
        "episode_lengths": lengths,
        "win_rate": float(d["episode_won"].mean()) if "episode_won" in d else None,
        "has_hidden": "hidden" in d,
    }


@app.get("/api/demos")
def demos(path: str):
    """Summary of a teacher demonstration file (path relative to src/)."""
    p = inside_src(path)
    return _demo_stats(str(p), p.stat().st_mtime)


# ---------------------------------------------------------------------------
# Stage 2: distillation (students)
# ---------------------------------------------------------------------------

STUDENT_SUFFIXES = ("_metrics.json", "_fsm.json", "_qbn.pt", "_rules.txt", ".zip", ".pkl")


def student_dirs() -> list[tuple[Path, str | None, str | None, str | None]]:
    """Return (folder, run_id, kind, student_id) for every student location: each teacher's
    students/<kind>/<student>/ folders (student_id is the folder name), plus students saved directly
    in students/ or in the legacy folder."""
    dirs = []
    for r in run_dirs.iter_runs("blue") if OUTPUT_DIR.exists() else []:
        if (r / run_dirs.STUDENTS).is_dir():
            dirs.append((r / run_dirs.STUDENTS, r.name, None, None))
            dirs += [(d, r.name, d.parent.name, d.name) for d in run_dirs.iter_students(r)]
    if LEGACY_STUDENT_DIR.is_dir():
        dirs.append((LEGACY_STUDENT_DIR, None, None, None))
    return dirs


@app.get("/api/students")
def students():
    """Return every distilled student, grouped by <method>_<alg>_<map>, with its saved metrics."""
    out = []
    for folder, run_id, kind, student_id in student_dirs():
        groups: dict[str, dict] = {}
        for path in sorted(folder.iterdir()):
            stem = next((path.name.removesuffix(s) for s in STUDENT_SUFFIXES if path.name.endswith(s)), None)
            method = path.name.split("_", 1)[0]
            if stem is None or method not in METHODS or "_" not in stem:
                continue
            groups.setdefault(stem, {"stem": stem, "method": method, "files": []})["files"].append(path.name)
        for stem, g in groups.items():
            g["alg"], g["map"] = split_stem(stem.split("_", 1)[1])
            g.update({"dir": rel(folder), "run_id": run_id, "kind": kind, "student_id": student_id,
                      "id": f"{rel(folder)}/{stem}",
                      "has_tree": f"{stem}.pkl" in g["files"], "has_fsm": f"{stem}_fsm.json" in g["files"]})
            m = read_json(folder / f"{stem}_metrics.json")
            g.update({"final": m.get("final") or {}, "bc": m.get("bc", []), "dagger": m.get("dagger", []),
                      "settings": m.get("settings", {}), "discovery": m.get("discovery", []),
                      "qbn_dagger": m.get("qbn_dagger", []), "history": m.get("history", []),
                      "init_from": m.get("init_from")})
            if not g["final"] and g["has_fsm"]:
                g["final"] = read_json(folder / f"{stem}_fsm.json").get("metrics", {})
            out.append(g)
    return sorted(out, key=lambda g: (g["map"], g["alg"], METHODS.index(g["method"]), g["run_id"] or "",
                                      g["student_id"] or ""))


@app.get("/api/fsm")
def fsm(dir: str, stem: str):
    """Return the QBN finite-state machine saved by fsm_distillation.py (METHOD=qbn)."""
    return read_json(inside_src(f"{dir}/{stem}_fsm.json"))


@lru_cache(maxsize=8)
def _tree(path: str, mtime: float) -> dict:
    with open(path, "rb") as f:
        student = pickle.load(f)  # the project's TreeStudent, saved by fsm_distillation.py
    t = student.tree.tree_
    classes = [int(c) for c in student.tree.classes_]
    action_names = list(student.action_names)
    features = student.feature_names or [f"obs_{i}" for i in range(student.tree.n_features_in_)]
    nodes = []
    for i in range(t.node_count):
        counts = t.value[i][0]
        dist = counts / counts.sum() if counts.sum() else counts
        node = {
            "id": i,
            "samples": int(t.n_node_samples[i]),
            "action": action_names[classes[int(np.argmax(dist))]],
            "dist": {action_names[c]: round(float(p), 3) for c, p in zip(classes, dist) if p > 0.005},
        }
        if t.children_left[i] != -1:
            node.update({"feature": features[t.feature[i]], "threshold": round(float(t.threshold[i]), 4),
                         "left": int(t.children_left[i]), "right": int(t.children_right[i])})
        nodes.append(node)
    return {"nodes": nodes, "depth": int(student.tree.get_depth()), "leaves": int(student.tree.get_n_leaves()),
            "action_names": action_names}


@app.get("/api/tree")
def tree(dir: str, stem: str):
    """Return the decision tree saved by fsm_distillation.py (METHOD=tree) as a node list."""
    path = inside_src(f"{dir}/{stem}.pkl")
    return _tree(str(path), path.stat().st_mtime)


# ---------------------------------------------------------------------------
# Replays (<run>/{eval,eval_vs_*}/*.json and <run>/students/<kind>/<student>/*.json)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1024)
def _replay_meta(path: str, mtime: float) -> dict | None:
    data = read_json(Path(path))
    if "meta" not in data or "frames" not in data:
        return None  # summary.json and other files that are not replays
    return {**data["meta"], "num_allies": data["env"]["num_allies"], "num_enemies": data["env"]["num_enemies"]}


@app.get("/api/replays")
def replays():
    """Return every saved replay, newest run first."""
    out = []
    for run in runs():
        # alg_dir: the run's location, e.g. blue/qmix or red/vdn/vs-blue-qmix-fsm-h5o4
        where, alg_dir = run_dirs.parse_path(run), "/".join(run.relative_to(OUTPUT_DIR).parts[1:-1])
        paths = [*run.glob("eval*/*.json"), *run.glob("students/*.json"), *run.glob("students/*/*/*.json")]
        for path in paths:
            meta = _replay_meta(str(path), path.stat().st_mtime)
            if meta is None:
                continue
            out.append({"team": "red_team" if where["team"] == "red" else "blue_team", **meta,
                        "path": rel(path), "map": where["map"], "alg_dir": alg_dir, "run": run.name,
                        "folder": path.parent.relative_to(run).as_posix()})
    return sorted(out, key=lambda r: (r["run"], r["folder"], -r.get("episode", 0)), reverse=True)


@app.get("/api/replay")
def replay(path: str):
    full = inside_src(path)
    if not full.is_relative_to(OUTPUT_DIR) or full.suffix != ".json":
        raise HTTPException(404, "No such replay")
    return Response(full.read_text(), media_type="application/json")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8050))
    print(f"Reading results from {SRC}\nOpen http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
