"""SMAX pipeline visualizer: a small FastAPI app that serves the pipeline's saved results.

It only reads files; it never trains or runs SMAX. Start it from the repository root (rl_fsm/):

    .venv/bin/python viz/server.py      # http://127.0.0.1:8050

Where it looks (see src/run_dirs.py):
    output/<map>/<alg>/<run_id>/    (red team runs: output/<map>/red_<alg>/<run_id>/) run.json, train/{weights.safetensors, metrics.csv},
                                    eval/{summary.json, demos.npz, expert_ep*.json},
                                    students/<method>_<time>[_label]/{<method>_<alg>_<map>*, <method>_ep*.json}
                                    (older students sit directly in students/)
    blue_team_policy/results/{models,demos}, fsm_distillation/results/models   (older layout)

Set SMAX_VIZ_SRC to read a different copy of src/ (same folder layout).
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

# TreeStudent must be importable to unpickle tree_<alg>_<map>.pkl (always from this repo's code,
# even when SMAX_VIZ_SRC points at a copy of the results)
sys.path.insert(0, str(HERE.parent / "src" / "fsm_distillation"))

METHODS = ("bc", "dagger", "tree", "qbn")
ALGS = ("pqn_vdn", "transf_qmix", "ippo", "iql", "vdn", "qmix", "shaq")
MAX_POINTS = 400  # training curves are thinned to this many points per run

def finite(x):
    """x with every NaN / infinity replaced by None, recursively. Training writes NaN when a loss
    diverges, and Python's json happily stores it, but it isn't valid JSON for the browser."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x


class FiniteJSONResponse(JSONResponse):
    """JSON responses with NaN / infinity sent as null (shown as gaps or "—" in the viewer)."""

    def render(self, content) -> bytes:
        return super().render(finite(content))


app = FastAPI(title="SMAX pipeline visualizer", default_response_class=FiniteJSONResponse)


def split_stem(stem: str) -> tuple[str, str]:
    """"vdn_5m_vs_6m" -> ("vdn", "5m_vs_6m"); algorithm names may contain "_" (pqn_vdn)."""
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
    """A path the browser sent, refusing anything that climbs out of SRC with "..". Symlinked
    folders inside SRC are followed (normpath, not resolve)."""
    path = Path(os.path.normpath(SRC / relpath))
    if not path.is_relative_to(SRC) or not path.exists():
        raise HTTPException(404, f"Not found: {relpath}")
    return path


def runs() -> list[Path]:
    """Every run folder output/<map>/<alg>/<run_id>/, oldest first."""
    return sorted((p for p in OUTPUT_DIR.glob("*/*/*") if p.is_dir()), key=lambda p: p.name) if OUTPUT_DIR.exists() else []


# ---------------------------------------------------------------------------
# Stage 1: blue team (expert) training and evaluation
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _metrics(path: str, mtime: float) -> dict[str, list[float]]:
    """Training metrics CSV as columns, with the two trainer formats mapped to common names.

    IPPO logs "returns" and its *training* (sampled) win rate; the Q-learning trainers log
    "returned_episode_returns" and a greedy *test* win rate as win_rate.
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
    """The extracted FSM a red run trained against, from the _qbn.pt path in its run.json:
    the student's id as /api/students gives it, plus the blue expert's map, algorithm and run."""
    if not path:
        return None
    parts = Path(path).parts
    if "output" not in parts:
        return {"path": path}
    relparts = parts[parts.index("output"):]  # output/<map>/<alg>/<run>/students/[<student>/]<file>
    folder, stem = "/".join(relparts[:-1]), relparts[-1].removesuffix("_qbn.pt")
    return {"path": path, "id": f"{folder}/{stem}", "map": relparts[1], "alg": relparts[2],
            "run_id": relparts[3], "student_id": relparts[5] if len(relparts) > 6 else None}


def expert_entries() -> list[dict]:
    """One entry per trained run: each run folder (team "blue_team" for experts trained against the
    heuristic, "red_team" for red trained against a blue FSM), plus legacy results/models weights
    that haven't been imported into a run."""
    out, imported = [], set()
    for run in runs():
        info = read_json(run / "run.json")
        imported.add(info.get("imported_from"))
        weights, csv_path = run / "train" / "weights.safetensors", run / "train" / "metrics.csv"
        if not weights.exists() and not csv_path.exists():
            continue  # e.g. a folder holding only student replays
        summary = read_json(run / "eval" / "summary.json")
        red = info.get("team") == "red_team" or run.parent.name.startswith("red_")
        out.append({
            "id": rel(run), "alg": info.get("alg") or run.parent.name.removeprefix("red_"),
            "team": "red_team" if red else "blue_team",
            "map": run.parent.parent.name, "run_id": run.name,
            "label": info.get("label") or ("imported" if info.get("imported_from") else ""),
            "status": info.get("status", "trained" if weights.exists() else "unknown"),
            "started": info.get("started"), "finished": info.get("finished"),
            "metrics": rel(csv_path) if csv_path.exists() else None,
            "demos": rel(run / "eval" / "demos.npz") if (run / "eval" / "demos.npz").exists() else None,
            "eval_win_rate": summary.get("win_rate"), "eval_episodes": summary.get("episodes"),
            "eval_mean_return": summary.get("mean_return"),
            "eval_mean_length": summary.get("mean_episode_length"),
            "opponent_fsm": fsm_ref(info.get("blue_fsm") or summary.get("blue_fsm")) if red else None,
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
    """Summary of an expert demonstration file (path relative to src/)."""
    p = inside_src(path)
    return _demo_stats(str(p), p.stat().st_mtime)


# ---------------------------------------------------------------------------
# Stage 2: distillation (students)
# ---------------------------------------------------------------------------

STUDENT_SUFFIXES = ("_metrics.json", "_fsm.json", "_qbn.pt", "_rules.txt", ".zip", ".pkl")


def student_dirs() -> list[tuple[Path, str | None, str | None]]:
    """(folder, run_id, student_id) for every place students are saved: each run's
    students/<method>_<time>[_label]/ folders (student_id = that folder's name), plus students
    saved directly in students/ or the legacy folder before per-student folders existed."""
    dirs = []
    for parent, run_id in [(r / "students", r.name) for r in runs()] + [(LEGACY_STUDENT_DIR, None)]:
        if parent.is_dir():
            dirs.append((parent, run_id, None))
            dirs += [(d, run_id, d.name) for d in sorted(parent.iterdir()) if d.is_dir()]
    return dirs


@app.get("/api/students")
def students():
    """Every distilled student, grouped by <method>_<alg>_<map>, with its saved metrics."""
    out = []
    for folder, run_id, student_id in student_dirs():
        groups: dict[str, dict] = {}
        for path in sorted(folder.iterdir()):
            stem = next((path.name.removesuffix(s) for s in STUDENT_SUFFIXES if path.name.endswith(s)), None)
            method = path.name.split("_", 1)[0]
            if stem is None or method not in METHODS or "_" not in stem:
                continue
            groups.setdefault(stem, {"stem": stem, "method": method, "files": []})["files"].append(path.name)
        for stem, g in groups.items():
            g["alg"], g["map"] = split_stem(stem.split("_", 1)[1])
            g.update({"dir": rel(folder), "run_id": run_id, "student_id": student_id,
                      "id": f"{rel(folder)}/{stem}",
                      "has_tree": f"{stem}.pkl" in g["files"], "has_fsm": f"{stem}_fsm.json" in g["files"]})
            m = read_json(folder / f"{stem}_metrics.json")
            g.update({"final": m.get("final") or {}, "bc": m.get("bc", []), "dagger": m.get("dagger", []),
                      "settings": m.get("settings", {}), "discovery": m.get("discovery", []),
                      "qbn_dagger": m.get("qbn_dagger", []), "history": m.get("history", [])})
            if not g["final"] and g["has_fsm"]:
                g["final"] = read_json(folder / f"{stem}_fsm.json").get("metrics", {})
            out.append(g)
    return sorted(out, key=lambda g: (g["map"], g["alg"], METHODS.index(g["method"]), g["run_id"] or "",
                                      g["student_id"] or ""))


@app.get("/api/fsm")
def fsm(dir: str, stem: str):
    """The QBN finite-state machine saved by fsm_distillation.py (METHOD=qbn)."""
    return read_json(inside_src(f"{dir}/{stem}_fsm.json"))


@lru_cache(maxsize=8)
def _tree(path: str, mtime: float) -> dict:
    with open(path, "rb") as f:
        student = pickle.load(f)  # the project's own TreeStudent, saved by fsm_distillation.py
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
    """The decision tree saved by fsm_distillation.py (METHOD=tree), as a node list."""
    path = inside_src(f"{dir}/{stem}.pkl")
    return _tree(str(path), path.stat().st_mtime)


# ---------------------------------------------------------------------------
# Replays (output/<map>/<alg>/<run_id>/{eval,students}/*.json)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1024)
def _replay_meta(path: str, mtime: float) -> dict | None:
    data = read_json(Path(path))
    if "meta" not in data or "frames" not in data:
        return None  # summary.json and other non-replay files
    return {**data["meta"], "num_allies": data["env"]["num_allies"], "num_enemies": data["env"]["num_enemies"]}


@app.get("/api/replays")
def replays():
    """Every saved replay, newest run first."""
    out = []
    # <run>/{eval,students}/*.json, and <run>/students/<student_id>/*.json
    paths = [*OUTPUT_DIR.glob("*/*/*/*/*.json"), *OUTPUT_DIR.glob("*/*/*/students/*/*.json")] \
        if OUTPUT_DIR.exists() else []
    for path in paths:
        meta = _replay_meta(str(path), path.stat().st_mtime)
        if meta is None:
            continue
        parts = path.relative_to(OUTPUT_DIR).parts
        out.append({"team": "blue_team", **meta, "path": rel(path), "alg_dir": parts[1], "run": parts[2],
                    "folder": "/".join(parts[3:-1])})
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
