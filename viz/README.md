# SMAX Pipeline Viewer

A local web application for inspecting the pipeline's results. It only reads files and does not train or run SMAX, so it starts immediately and requires no GPU.

```bash
cd rl_fsm
.venv/bin/python viz/server.py
# http://127.0.0.1:8050   (set PORT to change the port)
```

The Blue team, Distillation and Red team tabs share one layout: map buttons at the top, then one collapsible row per algorithm (IQL, VDN, QMIX, then others; algorithms without entries are hidden).

| Tab | Content | Source files |
|---|---|---|
| **1 · Blue team** | Trained teachers, one table per algorithm: win rates, evaluation, steps and demonstrations. Win-rate and return curves and evaluation win rates (bars with 95% Wilson intervals over episodes) of the runs selected with **Plot**, and a summary of their demonstrations (size, teacher win rate, action distribution) | `output/<map>/blue/<alg>/<run>/train/metrics.csv`, `run.json`, `eval/summary.json`, `eval/demos.npz`; older `blue_team_policy/results/` |
| **2 · Distillation** | QBN (FSM) students only; bc, dagger and tree students are not shown. Per algorithm, a sub-tab per teacher run with a line of that teacher's stats (evaluation win rate, mean return and length; final and best training test win rate, env steps; label, status, finish time, demonstrations), then a collapsible group per QBN size (`qbn-h<H>o<O>`, with its student count and best win rate), then one row per FSM: agreement with the teacher, illegal-action rate, solo win rate (and before DAgger) and size, and a Stage tag naming the MMN the FSM came from: "Fine-tuned · pre-DAgger" (no DAgger) or "DAgger · round r of N" (the kept round). Students started from another with `QBN_MMN_INIT` are listed under it, behind a "▸ N pre-DAgger · M DAgger" toggle; a pre-DAgger student is extracted from the source's `_finetuned.pt` with `QBN_USE_DAGGER=False`. Charts for the selected map: training history, QBN DAgger rounds and FSM discovery curves | `<run>/students/<kind>/<time>[_<label>]/qbn_<alg>_<map>_metrics.json`, `_fsm.json` (kind: `qbn-h5o4`) |
| **3 · FSM / Tree** | Select a **Teacher** and one of its **Students**. FSM students are shown as a state diagram (select a state for its actions and transitions), with the hidden and observation QBN reconstruction errors (final validation MSE and, where saved, MSE per epoch); tree students as collapsible rules. The student's folder and main settings are shown above | `qbn_*_fsm.json`, `tree_*.pkl` |
| **4 · Red team** | Red teams (`TRAIN_TEAM=red_team`) trained against a blue FSM, or for the baselines against the teacher network (oracle, `vs-blue-<alg>`) or SMAX's scripted blue (naive, `vs-blue-heuristic`), per red algorithm with a sub-tab per opponent: win rates, evaluation and **Vs other opponents** (e.g. against the blue network from which the FSM was distilled). Below: each FSM opponent (size, agreement, win rate against the heuristic) and red's win-rate and return curves, with a dashed line for how often the heuristic red team beats the same FSM, and evaluation win-rate bars against the training opponent and the teacher (95% Wilson intervals over episodes) | `output/<map>/red/<alg>/vs-<opponent>/<run>/run.json`, `train/metrics.csv`, `eval/summary.json`, `eval_vs_*/summary.json` |
| **Replay** | Saved episodes on the map: playback, stepping, health bars, attacks and unit ranges. For students, each unit's action compared with the teacher's, and its FSM state or tree leaf (linked to tab 3) | `<run>/{eval,eval_vs_*}/*.json`, `<run>/students/<kind>/<student>/*.json` |

## Exporting a replay as video

In the **Replay** tab, select a speed (1×–8×) and press **⬇ Download**. The browser replays the episode with a title bar (policy, map, episode, step, surviving units and the result) and saves it as `<map>_<alg>_<policy>_ep<i>_<run>.<ext>`.

- Chrome and Edge (version 126 or later) and Safari save MP4 (H.264); Firefox saves WebM, as indicated on the button. WebM can be converted with `ffmpeg -i in.webm out.mp4`.
- Recording is real-time (a 30-step episode at 4× takes about 9 s). The tab must remain visible, because browsers suspend drawing in hidden tabs.
- Recording takes place in the browser; the server needs no additional software.

## Student discovery

Each `fsm_distillation.py` run saves to its own folder, `output/<map>/blue/<alg>/<run>/students/<kind>/<YYYY-MM-DD_HHMMSS>[_<STUDENT_LABEL>]/`, and the viewer lists all of them (the layout is defined in `src/run_dirs.py`, which the viewer imports). Students saved before per-student folders existed (directly in `students/`, or in `fsm_distillation/results/models`) are listed as "older, unversioned". Reload the page to include runs that finished after it was opened.

## Data sources

- `simulation.py` saves the first `REPLAY_EPISODES` (`.sim_env`) evaluation episodes as replays.
- `fsm_distillation.py` saves the first `REPLAY_EPISODES` (`.fsm_env`) of the student's final solo episodes as replays, and `<method>_<alg>_<map>_metrics.json` with the BC epochs, DAgger rounds and final result.
- Students saved before the metrics file existed appear in tab 2 without curves.

The replay format is defined in `src/replay_export.py`: for each step, every unit's position, health fraction, alive flag and attack target, together with blue's executed action, the teacher's action and, for tree and FSM students, each unit's leaf or state.

Set `SMAX_VIZ_SRC=/path/to/src` to read another copy of the results.
