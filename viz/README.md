# SMAX Pipeline Viewer

A local web app for looking at the pipeline's results. It only reads files and never trains or runs SMAX, so it starts instantly and needs no GPU.

```bash
cd rl_fsm
.venv/bin/python viz/server.py
# open http://127.0.0.1:8050   (PORT=8060 ... to change the port)
```

| Tab | Shows | Reads |
|---|---|---|
| **1 · Blue team** | Each trained blue expert (red-team runs are in tab 4) (one row per run), win-rate and return curves (tick **Plot** to compare runs), and the demonstrations: size, expert win rate, which actions the expert chose | `output/<map>/blue/<alg>/<run>/train/metrics.csv`, `run.json`, `eval/summary.json`, `eval/demos.npz`; older `blue_team_policy/results/` |
| **2 · Distillation** | Every student (bc / dagger / tree / qbn), filterable by **Expert**: agreement with the expert, illegal-action rate, win rate playing alone, size; BC agreement per epoch; DAgger win rate per round | `<run>/students/<kind>/<time>[_<label>]/<method>_<alg>_<map>_metrics.json`, `_fsm.json` (kind: `qbn-h5o4`, `tree-d40`, `bc`, `dagger`) |
| **3 · FSM / Tree** | Pick an **Expert**, then any **Student** distilled from it (grouped as FSM / tree / networks, labelled with time, label, size, agreement and win rate). FSM students show the **QBN state machine** (click a state for its actions and transitions); tree students show the **decision tree** (collapsible rules). The student's folder and key settings are shown above it | `qbn_*_fsm.json`, `tree_*.pkl` |
| **4 · Red team** | Red teams trained against a blue FSM (`TRAIN_TEAM=red_team`): one row per run with red's win rates, the FSM it played (its size, agreement and win rate against the heuristic, with a button to open it in tab 3), and red's win-rate and return curves. A dashed line marks how often the heuristic red team beats that FSM, for comparison. **Vs other opponents** shows each run's results against other opponents, e.g. the blue network the FSM came from | `output/<map>/red/<alg>/vs-<FSM>/<run>/run.json`, `train/metrics.csv`, `eval/summary.json`, `eval_vs_*/summary.json` |
| **Replay** | Saved episodes on the map: play / step / scrub, health bars, attacks, unit ranges. For students, each unit's action vs the expert's, and its FSM state or tree leaf (click to open it in tab 3) | `<run>/{eval,eval_vs_*}/*.json`, `<run>/students/<kind>/<student>/*.json` |

## Downloading a replay as a video

In the **Replay** tab, pick the speed (1×–8×) and press **⬇ Download MP4**. The browser re-plays the episode with a title bar (policy, map, episode, step, units alive, and the result at the end) and saves it as `<map>_<alg>_<policy>_ep<i>_<run>.mp4`.

- Chrome / Edge (version 126+) and Safari save **MP4** (H.264). Firefox can only save **WebM**, and the button says so. WebM plays in browsers and VLC; convert it with `ffmpeg -i in.webm out.mp4` if you need MP4.
- Recording runs in real time (an episode of 30 steps at 4× takes about 9 s). Keep the tab visible while it records, because browsers pause drawing in hidden tabs.
- Recording happens in the browser, so the server needs nothing extra (no ffmpeg).

## Where students are found

Each `fsm_distillation.py` run saves to its own folder, `output/<map>/blue/<alg>/<run>/students/<kind>/<YYYY-MM-DD_HHMMSS>[_<STUDENT_LABEL>]/`, and the viewer lists every one (the layout is defined in `src/run_dirs.py`, which the viewer imports). Students saved before per-student folders existed (directly in `students/`, or in `fsm_distillation/results/models`) are still listed and marked "older, unversioned". Reload the page to pick up a run that finished after you opened it.

## Where the data comes from

- `simulation.py` saves the first `REPLAY_EPISODES` (`.sim_env`) expert episodes as replays when it evaluates.
- `fsm_distillation.py` saves the first `REPLAY_EPISODES` (`.fsm_env`) of the student's final solo episodes as replays, and `<method>_<alg>_<map>_metrics.json` with the BC epochs, DAgger rounds and final result.
- Students saved before the metrics file existed show in tab 2 without curves; re-run `fsm_distillation.py` to get them.

The replay format is written by `src/replay_export.py`: per step, every unit's position, health fraction, alive flag and attack target, plus blue's executed action, the expert's action and (tree / FSM students) each unit's leaf or state.

`SMAX_VIZ_SRC=/path/to/a/copy/of/src` points the viewer at another copy of the results.
