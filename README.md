# COMP 5801 Project: RL policy → interpretable student → FSM

This project trains a blue team in SMAX (JaxMARL's JAX implementation of the StarCraft Multi-Agent Challenge) against the built-in heuristic red team, and distils the trained recurrent policy (the **teacher**) into smaller, more interpretable **students**:

| Student | Description |
|---|---|
| `bc` | Feed-forward network trained by behaviour cloning on the teacher's demonstrations |
| `dagger` | The same network, refined with DAgger: the student plays and the teacher corrects it |
| `tree` | Decision tree trained with the DAgger loop (VIPER-style), readable as if/then rules |
| `qbn` | **Finite-state machine** extracted from the teacher's GRU memory with quantised bottleneck networks (Koul et al., 2019) |

```
1. simulation/simulation.py               train and evaluate the teacher (JAX)  → output/<MAP>/blue/<ALG>/<run>/{train,eval}/
2. fsm_distillation/fsm_distillation.py   distil a student (PyTorch)            → output/<MAP>/blue/<ALG>/<run>/students/<kind>/<time>/
3. viz/server.py                          browse runs, students, FSMs and replays
```

Run all commands from the repository root (`rl_fsm/`). Scripts locate their files relative to themselves; the working directory only affects relative paths given on the command line.

---

## 1. Setup

Python 3.12 is required. JAX requires Linux or WSL2, and training requires an NVIDIA GPU (developed on a 6 GB GTX 1060).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# JaxMARL, cloned next to this repository (expected at ../JaxMARL) and pinned to the commit used
# for the existing runs
git clone https://github.com/FLAIROx/JaxMARL.git ../JaxMARL
git -C ../JaxMARL checkout 3ba06c2

# Remaining dependencies: JaxMARL with its training extras (-e ../JaxMARL[algs]), JAX with CUDA,
# pydantic-settings, torch, imitation, stable-baselines3, scikit-learn, and fastapi/uvicorn for the viewer
pip install -r requirements.txt

# Reinstall CUDA JAX in case JaxMARL's requirements replaced it with a CPU-only build
pip install -U "jax[cuda12]"
```

- Use `jax[cuda12]`, not `jax[cuda13]`: CUDA 13 no longer supports Pascal GPUs such as the GTX 1060. For CPU only, install `jax` (training is then very slow).
- `pyproject.toml` lists the same dependencies except JaxMARL (`pip install -e ".[viz]"` after installing JaxMARL).
- The editable install of `../JaxMARL` is required because the scripts import `jaxmarl`; `../JaxMARL` is also added to the import path for its `baselines/` training code.

Verify that JAX detects the GPU:

```bash
python -c "import jax; print(jax.devices())"   # should list a CudaDevice
```

---

## 2. Configuration

Settings are read from env files by pydantic-settings rather than from command-line arguments. Every setting is commented in its file, and [PARAMETERS.md](PARAMETERS.md) explains how the training parameters affect learning.

| File | Used by | Main settings |
|---|---|---|
| `src/simulation/simulation_config/.sim_env` | `simulation.py` | `MAP_NAME` (e.g. `3m`, `5m_vs_6m`), `ENV_KWARGS`, `TRAIN`, `EVALUATE`, `TRAIN_TEAM` (`blue_team` / `red_team`), `RUN_LABEL`, `RUN_ID`, `EPISODES`, `REPLAY_EPISODES`, `SEED` |
| `src/teams/teams_config/.blue_env` | `simulation.py` | Blue team's `ALG`: `ippo`, `iql`, `vdn`, `qmix`, `pqn_vdn`, `transf_qmix` or `shaq`; or `fsm` with `FSM_PATH` (section 3.1) |
| `src/teams/teams_config/.red_env` | `simulation.py` | Red team's `ALG`: `heuristic` (SMAX's built-in policy) or a trained algorithm, with `RUN_ID` selecting the run. With `TRAIN_TEAM=red_team`, the algorithm red learns |
| `src/policy/policy_config/envs/<alg>/.<team>_<alg>_env` (IQL, VDN, QMIX); `envs/.<alg>_env` (others) | `simulation.py` | Hyperparameters of each algorithm (`TOTAL_TIMESTEPS` and prefixed settings: `QL_` for IQL/VDN/QMIX, `PQN_`, `TQMIX_`, `SHAQ_`; IPPO's are unprefixed). IQL, VDN and QMIX have separate blue and red files (see below) |
| `src/config/fsm_distill/.fsm_env` | `fsm_distillation.py` | `EXPERT_RUN` (the teacher's run folder), `METHOD` (`bc`, `dagger`, `tree`, `qbn`), `STUDENT_LABEL` and each method's settings |

Distillation reads only `.fsm_env`. The teacher is the run folder `EXPERT_RUN` (e.g. `output/3m/blue/vdn/2026-11-13_122905`) or, if unset, the newest blue run with weights and demonstrations. The map, algorithm and environment are read from the run's folder and `run.json`, so changes to `.sim_env` or the team files do not affect distillation. DAgger games are always played against the heuristic red team.

**Blue and red hyperparameters.** IQL, VDN and QMIX read `envs/<alg>/.blue_<alg>_env` or `envs/<alg>/.red_<alg>_env`, according to the team being trained (`TRAIN_TEAM`). A trained network loaded as an opponent uses the file of the team it was trained as (`RUN_TEAM` in its team file; default blue). A missing file stops the run with an error. The other algorithms use one file for both teams. Each run records the file it was trained with as `policy_env_file` in its `run.json`.

`ENV_KWARGS` (`see_enemy_actions`, `walls_cause_death`, `attack_mode`) is given as JSON in `.sim_env`. These options do not change the observation size, but `see_enemy_actions=false` sets the enemies' movement features to zero, so policies should be evaluated with the settings they were trained with.

---

## 3. Train and evaluate the teacher

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python src/simulation/simulation.py
```

With `TRAIN=True`, the blue team's `ALG` is trained on `MAP_NAME` against the heuristic red team, with one line printed per update (including `win_rate`). Each run is saved to a new folder:

```
src/output/<MAP_NAME>/blue/<ALG>/<YYYY-MM-DD_HHMMSS>[_<RUN_LABEL>]/
    run.json                 configuration, status, timings, final training win rate, JaxMARL commit
    train/weights.safetensors
    train/metrics.csv        per-update training metrics
```

With `EVALUATE=True`, `EPISODES` greedy episodes are then played with the new weights (or, with `TRAIN=False`, with the run in `RUN_ID`, or the newest run with weights), and the run's `eval/` folder is written:

```
    eval/summary.json        win rate, mean return, episode length
    eval/demos.npz           demonstrations for distillation: one row per surviving unit per step
                             (observation, legal-action mask, teacher action, GRU hidden state, indices)
    eval/expert_ep<i>.json   replays of the first REPLAY_EPISODES episodes for the viewer
```

Re-evaluating a run overwrites its `eval/` folder. Use at least 200 episodes when the demonstrations are for distillation; `qbn` benefits from thousands.

**Output naming.** Every path component except the time is derived from the settings, so a path identifies the learner, its algorithm and its opponent. The layout is defined in [src/run_dirs.py](src/run_dirs.py):

```
src/output/<MAP>/
    blue/<ALG>/<YYYY-MM-DD_HHMMSS>[_<RUN_LABEL>]/                 teacher (blue against the heuristic)
        students/<kind>/<YYYY-MM-DD_HHMMSS>[_<STUDENT_LABEL>]/     kind: qbn-h5o4, tree-d40, bc, dagger
    red/<ALG>/vs-<opponent>/<YYYY-MM-DD_HHMMSS>[_<RUN_LABEL>]/    red trained against an FSM, e.g. vs-blue-qmix-fsm-h5o4
<run>/eval/                  against the run's own opponent (blue: the heuristic; red: its FSM)
<run>/eval_vs_<opponent>/    against another opponent: eval_vs_blue-qmix (a blue network),
                             eval_vs_red-vdn (a network trained as red), eval_vs_blue-qmix-fsm-h4o4 (another FSM)
```

`qbn-h5o4` denotes `QBN_HIDDEN_LATENT=5` and `QBN_OBS_LATENT=4`. Labels are optional and should only add information not already in the path (e.g. `lowlr`). `RUN_ID` settings take a run's folder name, e.g. `2026-11-26_185017`.

**Playing against a trained or FSM opponent.** Set `ALG` in `.red_env` to a trained algorithm (optionally with `RUN_ID`; set `RUN_TEAM=red` for a network trained as red, otherwise a blue teacher plays red) and set `TRAIN=False`. Both teams then act on the two-team SMAX environment, and results are written to `<run>/eval_vs_<opponent>/` (e.g. `eval_vs_red-vdn`). Blue can only be trained against the heuristic (see section 3.1 for training red). Either team can also be an extracted FSM (`ALG=fsm`, with `OBS_ALG` set to the teacher's algorithm), in which case the FSM object is passed in code: `Simulation(blue_fsm_controller=...)` or `Simulation(red_fsm_controller=...)`.

Notes:
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` prevents JAX from reserving 75% of GPU memory at startup, which often fails under WSL.
- If the GPU runs out of memory, reduce `QL_BUFFER_SIZE` (or the equivalent for the algorithm); see PARAMETERS.md, section 10.
- For `pqn_vdn`, `transf_qmix` and `shaq`, the network-size settings must match those used in training. IPPO, IQL, VDN and QMIX read their sizes from the weights.
- Test a new configuration on an easy map first (`MAP_NAME=3m`, about 2M steps) before training on `5m_vs_6m`.

### 3.1 Training red against an extracted FSM

With `TRAIN_TEAM=red_team` in `.sim_env`, the roles are reversed: blue is controlled by an FSM extracted with `METHOD=qbn`, and red learns. Example:

| File | Setting |
|---|---|
| `.sim_env` | `TRAIN_TEAM=red_team`, `TRAIN=True`, `MAP_NAME=3m` |
| `.blue_env` | `ALG=fsm`, `FSM_PATH=output/3m/blue/qmix/2026-11-26_185017/students/qbn-h5o4/2026-11-26_192414` (an FSM from the QMIX teacher on 3m) |
| `.red_env` | `ALG=vdn`, with hyperparameters in `policy_config/envs/vdn/.red_vdn_env` |

Then run `python src/simulation/simulation.py`.

- **Implementation.** [src/simulation/fsm_ally_env.py](src/simulation/fsm_ally_env.py) ports the FSM's Moore machine network to JAX and runs it for blue inside `FSMAllySMAX`, an environment whose agents are the red units. JaxMARL's trainers then learn red as they learn blue against the heuristic. The extracted table is a cache of the MMN, so the machine is identical; on 1,549 demonstration steps the JAX port selected the same state and action as the PyTorch MMN in every case.
- **Requirements.** The FSM must be an MMN FSM (`QBN_MMN=True`) extracted on the same map. Red can learn with `iql`, `vdn` or `qmix`.
- **Blue remains SMAX's ally side.** SMAX does not mirror movement for its second team, so an FSM trained as the allies would move in the wrong directions as red.
- **Output.** Runs are saved to `src/output/<MAP>/red/<ALG>/vs-<FSM>/`, named after the FSM in `FSM_PATH` (e.g. `red/vdn/vs-blue-qmix-fsm-h5o4/`), separately from the teachers in `blue/`, so distillation cannot select a red run. With `TRAIN=False` and `RUN_ID` unset, the newest red run against the current `FSM_PATH` is evaluated. A red run evaluated against a different FSM writes to `eval_vs_<that FSM>/`, and against a blue network (`.blue_env` `ALG=vdn` etc. with `RUN_ID`) to `eval_vs_blue-<ALG>/`. `win_rate`, returns, `eval/summary.json` and `eval/demos.npz` refer to red. Replays record positions, health and attacks, but not actions, since the viewer labels actions as blue's.
- **Approach shaping (`RED_APPROACH_SHAPING` in `.sim_env`, 0 = off).** An FSM that retreats beyond red's sight range (as the 5m_vs_6m FSMs do) is easy to defeat once found, but red rarely finds it through random exploration. With shaping, red's training reward includes the potential-based term γΦ(s′) − Φ(s), where Φ = −value × (mean distance from red to the nearest blue unit) / map width and Φ = 0 at episode end. The terms sum to −Φ(s₀) for every policy, so the optimal policy is unchanged (Ng, Harada & Russell, 1999); shaping only draws red towards blue during learning. Evaluation uses the unshaped game, and wins are determined from surviving units rather than from the reward. Training returns include the shaping, so runs should be compared by win rate.
- **Distillation** is unaffected: it uses the blue run in `EXPERT_RUN` (`.fsm_env`) and rejects red runs.

---

## 4. Distil a student

```bash
python src/fsm_distillation/fsm_distillation.py
```

The script loads `eval/demos.npz` from the teacher's run (see section 2), holds out whole episodes for validation, and trains the student selected by `METHOD` in `.fsm_env`:

| `METHOD` | Requires SMAX/JAX | Output in `students/<kind>/<time>[_<STUDENT_LABEL>]/` (kind: `bc`, `dagger`, `tree-d<depth>`, `qbn-h<H>o<O>`) |
|---|---|---|
| `bc` | Only for the final win rate (`BC_EVAL_EPISODES`; 0 = fully offline) | `<METHOD>_<ALG>_<MAP>.zip` (network) |
| `dagger` | Yes | `.zip` (network) |
| `tree` | Yes | `.pkl` (tree) and `_rules.txt` (rules) |
| `qbn` | For the final win rate and the optional QBN DAgger rounds | `_fsm.json` (states, symbols, transitions) and `_qbn.pt` (QBNs, code books, fine-tuned MMN) |

Every method also writes `_metrics.json` (settings, per-epoch and per-round metrics and the final result, updated during training so that running jobs can be followed in the viewer) and `<METHOD>_ep<i>.json` replays of the student playing alone.

The methods, their metrics and tuning are described in [src/fsm_distillation/README.md](src/fsm_distillation/README.md).

A network student can be loaded as follows (`ActorCriticPolicy.load` fails with recent PyTorch, whose `torch.load` defaults to `weights_only=True`):

```python
import torch as th
from stable_baselines3.common.policies import ActorCriticPolicy

saved = th.load("src/output/3m/blue/vdn/<run>/students/dagger/<time>/dagger_vdn_3m.zip", weights_only=False)
policy = ActorCriticPolicy(**saved["data"])
policy.load_state_dict(saved["state_dict"])
```

`python src/pipeline.py` runs `simulation.py` (training and/or evaluation, according to `TRAIN` and `EVALUATE`) followed by distillation. The trained or evaluated run is passed directly to distillation, so `EXPERT_RUN` is ignored. With `TRAIN_TEAM=red_team`, distillation is skipped.

---

## 5. View the results

```bash
python viz/server.py          # http://127.0.0.1:8050  (set PORT to change the port)
```

A local web application that only reads files, so it starts immediately and requires no GPU. It shows training curves for each run, every student with its agreement and win rate, FSMs as interactive state diagrams, decision trees as collapsible rules, and replays of saved episodes (exportable as video). See [viz/README.md](viz/README.md).

---

## Results

Win rates against the heuristic red team. The runs are stored in `src/output/`, which is not tracked by git (it contains several hundred MB of weights and demonstrations), so a fresh clone does not include them.

| Teacher (run) | Teacher win rate | Best students (solo win rate) |
|---|---|---|
| VDN on `3m` (`2026-11-19_202654`) | 0.92 (4,000 episodes) | FSM 0.76, tree 0.75 |
| VDN on `3m` (`2026-11-13_122905`) | 0.83 | BC 0.85, tree 0.55, FSM 0.50 |
| QMIX on `3m` (`2026-11-26_185017`) | 0.86 | FSM 0.70 |
| VDN on `5m_vs_6m` (`2026-11-26_174037`) | 0.97 | FSM 0.55 |

Student win rates are based on 20–100 episodes each and have an uncertainty of approximately ±0.1.

---

## Repository layout

```
rl_fsm/
├── README.md, PARAMETERS.md          this file; training-parameter guide
├── requirements.txt, pyproject.toml  dependencies
├── src/
│   ├── simulation/                   training and evaluation (Simulation, Trainer); .sim_env
│   ├── teams/                        BlueTeam / RedTeam: side and policy; .blue_env, .red_env
│   ├── policy/                       policy wrappers for each algorithm and for FSMs; per-algorithm envs/
│   ├── fsm_distillation/             bc, dagger, tree and qbn students (fsm_distillation.py, tree_policy.py,
│   │                                 qbn_fsm.py, mmn.py) and their documentation
│   ├── config/fsm_distill/           .fsm_env and its settings class
│   ├── blue_team_policy/results/     weights and demonstrations from before run folders existed
│   ├── run_dirs.py                   output folder layout
│   ├── replay_export.py              replay JSON format for the viewer
│   ├── pipeline.py                   training/evaluation and distillation in one command
│   └── output/                       all runs (not tracked by git)
└── viz/                              results viewer (FastAPI server and static web page)
```

The SMAX environment and the training algorithms come from the unmodified JaxMARL clone in `../JaxMARL` (`jaxmarl/` and `baselines/`). Weights and students from before run folders existed are in `src/blue_team_policy/results/` and `src/fsm_distillation/results/`; evaluation and the viewer still locate them.
