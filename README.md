# COMP 5801 Project: RL policy → interpretable student → FSM

This project trains a blue team in SMAX (JaxMARL's JAX version of the StarCraft multi-agent challenge) against the built-in heuristic red team. It then distils the trained recurrent policy (the **expert**) into smaller, more interpretable **students**:

| Student | What it is |
|---|---|
| `bc` | Feed-forward network trained by behaviour cloning on the expert's demonstrations |
| `dagger` | The same network, then improved with DAgger: the student plays and the expert corrects it |
| `tree` | A decision tree trained with the DAgger loop (VIPER-style), readable as if/then rules |
| `qbn` | A **finite-state machine** extracted from the expert's GRU memory with quantised bottleneck networks (Koul et al., 2019) |

```
1. simulation/simulation.py           train + evaluate the expert (JAX)   → output/<MAP>/<ALG>/<run_id>/{train,eval}/
2. fsm_distillation/fsm_distillation.py   distil a student (PyTorch)       → output/<MAP>/<ALG>/<run_id>/students/<METHOD>_<time>/
3. viz/server.py                      browse runs, students, FSMs and replays in the browser
```

All commands are run from the repository root (`rl_fsm/`). Every script finds its files relative to itself, so the working directory only matters for relative paths you type.

---

## 1. Setup

Use Python 3.12. JAX needs Linux or WSL2, and training needs an NVIDIA GPU (developed on a 6 GB GTX 1060).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# JaxMARL, cloned next to this repo (the code expects it at ../JaxMARL) and pinned to the
# commit the existing runs were trained with
git clone https://github.com/FLAIROx/JaxMARL.git ../JaxMARL
git -C ../JaxMARL checkout 3ba06c2

# Everything else: JaxMARL with its training dependencies (-e ../JaxMARL[algs]), JAX with CUDA,
# pydantic-settings, torch, imitation, stable-baselines3, scikit-learn, and the viewer's fastapi/uvicorn
pip install -r requirements.txt

# Reinstall CUDA JAX in case JaxMARL's requirements replaced it with a CPU-only build
pip install -U "jax[cuda12]"
```

- Use `jax[cuda12]`, not `jax[cuda13]`: CUDA 13 dropped Pascal GPUs such as the GTX 1060. For CPU only, install plain `jax` (training will be very slow).
- `pyproject.toml` lists the same dependencies except JaxMARL (`pip install -e ".[viz]"` after installing JaxMARL).
- The scripts import `jaxmarl` directly, so the editable install of `../JaxMARL` is required; `../JaxMARL` is also put on the import path for its `baselines/` training code.

Check that JAX can see the GPU:

```bash
python -c "import jax; print(jax.devices())"   # should list a CudaDevice
```

---

## 2. Configuration

Settings come from env files read by pydantic-settings, not from command-line flags. Each line in them is commented, and [PARAMETERS.md](PARAMETERS.md) explains how the training parameters affect learning.

| File | Used by | Key settings |
|---|---|---|
| `src/simulation/simulation_config/.sim_env` | `simulation.py` | `MAP_NAME` (e.g. `3m`, `5m_vs_6m`), `TRAIN`, `EVALUATE`, `TRAIN_TEAM` (`blue_team` / `red_team`), `RUN_LABEL`, `RUN_ID`, `EPISODES`, `REPLAY_EPISODES`, `SEED` |
| `src/teams/teams_config/.blue_env` | `simulation.py` | Blue team's `ALG`: `ippo`, `iql`, `vdn`, `qmix`, `pqn_vdn`, `transf_qmix` or `shaq`; or `fsm` with `FSM_PATH` (section 3.1) |
| `src/teams/teams_config/.red_env` | `simulation.py` | Red team's `ALG`: `heuristic` (SMAX's built-in AI) or a trained algorithm; `RUN_ID` picks which run's weights. With `TRAIN_TEAM=red_team`, the algorithm red learns |
| `src/policy/policy_config/envs/.<alg>_env` | `simulation.py` | Hyperparameters of each algorithm (`TOTAL_TIMESTEPS`, then prefixed settings: `QL_` for IQL/VDN/QMIX, `PQN_`, `TQMIX_`, `SHAQ_`; IPPO's are unprefixed) |
| `src/config/fsm_distill/.fsm_env` | `fsm_distillation.py` | `EXPERT_RUN` (the expert's run folder), `METHOD` (`bc`, `dagger`, `tree`, `qbn`), `STUDENT_LABEL`, and each method's settings |

Distillation reads only `.fsm_env`. Its expert is the run folder `EXPERT_RUN` (e.g. `output/3m/vdn/20261113-122905_baseline`), or the newest blue run with weights and demos if that's unset. The map, algorithm and environment come from that run's folder and `run.json`, so changing `.sim_env` or the team files for a simulation run never changes what gets distilled. Its DAgger games are always against the heuristic red team.

Environment options (`ENV_KWARGS`: `see_enemy_actions`, `walls_cause_death`, `attack_mode`) are nested, so they can't be set in an env file. Edit them in `src/simulation/simulation_config/simulation_config.py`. Changing them changes the observation size, so existing weights will no longer load.

---

## 3. Train and evaluate the expert

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python src/simulation/simulation.py
```

With `TRAIN=True` it trains the blue team's `ALG` on `MAP_NAME` against the heuristic red team, printing one line per update with `win_rate`. Each training run gets a new folder, so nothing is overwritten:

```
src/output/<MAP_NAME>/<ALG>/<YYYYMMDD-HHMMSS>[_<RUN_LABEL>]/
    run.json                 config, status, timings, final training win rate, JaxMARL commit
    train/weights.safetensors
    train/metrics.csv        per-update training metrics
```

With `EVALUATE=True` it then plays `EPISODES` greedy episodes with the new weights (or, with `TRAIN=False`, the run in `RUN_ID`, else the newest run that has weights) and writes the run's `eval/` folder:

```
    eval/summary.json        win rate, mean return, episode length
    eval/demos.npz           demonstrations for distillation: one row per alive unit per step
                             (obs, legal-action mask, expert action, GRU hidden state, ids)
    eval/expert_ep<i>.json   replays of the first REPLAY_EPISODES episodes for the viewer
```

Re-evaluating a run overwrites its `eval/`. Use 200+ episodes when the demos are for distillation (`qbn` especially benefits from thousands).

**Playing against a trained or FSM enemy.** Set `ALG` in `.red_env` to a trained algorithm (and optionally its `RUN_ID`) and `TRAIN=False`. Both teams then act on the two-team SMAX env, and results go to `<run>/eval_vs_<enemy ALG>/`. Training blue is only supported against the heuristic (see 3.1 for training red). Either team can also be an extracted FSM (`ALG=fsm`, with `OBS_ALG` set to the expert's algorithm), but the FSM object has to be passed in code: `Simulation(ally_fsm=...)` or `Simulation(enemy_fsm=...)`.

Tips:
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` stops JAX reserving 75% of GPU memory up front, which often fails under WSL.
- If the GPU runs out of memory, lower `QL_BUFFER_SIZE` (or the equivalent for your algorithm); see PARAMETERS.md section 10.
- For `pqn_vdn`, `transf_qmix` and `shaq`, the network-size settings must match the ones the weights were trained with. IPPO, IQL, VDN and QMIX read their sizes from the weights.
- Try a new setup on an easy map first (`MAP_NAME=3m`, ~2M timesteps) to confirm `win_rate` rises before spending hours on `5m_vs_6m`.

### 3.1 Training red against an extracted FSM

With `TRAIN_TEAM=red_team` in `.sim_env`, the roles swap: blue is played by an FSM extracted with `METHOD=qbn`, and red learns. The current configs are set up this way:

| File | Setting |
|---|---|
| `.sim_env` | `TRAIN_TEAM=red_team`, `MAP_NAME=3m`, `RUN_LABEL=vs_fsm_qbn-1-2` |
| `.blue_env` | `ALG=fsm`, `FSM_PATH=output/3m/vdn/20261119-202654_baseline/students/qbn_20261120-201853_qbn-1-2` (the qbn-1-2 FSM from the VDN expert on 3m) |
| `.red_env` | `ALG=vdn`, with its hyperparameters in `policy_config/envs/.vdn_env` |

Then run `python src/simulation/simulation.py` as usual.

- **How it works.** [src/simulation/fsm_ally_env.py](src/simulation/fsm_ally_env.py) ports the FSM's Moore machine network to JAX and runs it for blue inside `FSMAllySMAX`, an environment whose agents are the red units. JaxMARL's trainers then learn red exactly as they learn blue against the heuristic. The extracted table is only a cache of the MMN, so this is the same machine; on 1,549 demo steps the JAX port chose the same state and action as the PyTorch MMN every time.
- **Requirements.** The FSM must be an MMN FSM (`QBN_MMN=True`) extracted on the same map. Red can learn with `iql`, `vdn` or `qmix`.
- **Blue stays SMAX's ally side.** SMAX does not mirror movement for its second team, so an FSM trained as the allies would walk the wrong way as red.
- **Runs go to `src/output/<MAP>/red_<ALG>/`**, separate from blue experts, so distillation never mistakes a red run for one. `win_rate`, returns, `eval/summary.json` and `eval/demos.npz` are all red's. Replays record positions, health and attacks, but not actions, since the viewer labels actions as blue's.
- **Approach shaping (`RED_APPROACH_SHAPING` in `.sim_env`, 0 = off).** An FSM that retreats and waits out of red's sight range (as the 5m_vs_6m FSMs do) is easy to beat once found, but red rarely finds it by random exploration. With shaping on, red's training reward gets the potential-based term γΦ(s′) − Φ(s), with Φ = −value × (mean distance from red to the nearest blue) / map width, and Φ = 0 when the episode ends. Over a game the terms sum to exactly −Φ(s₀), the same for every policy, so which policy is best is unchanged (Ng, Harada & Russell, 1999); it only pulls red towards blue while it learns. Evaluation always plays the unshaped game, and wins are counted from the units left alive rather than from the reward. Training returns include the shaping, so compare runs by win rate, not returns.
- **Distillation** is unaffected by these settings: it uses the blue run in `EXPERT_RUN` (`.fsm_env`) and refuses `red_*` runs.

---

## 4. Distil a student

```bash
python src/fsm_distillation/fsm_distillation.py
```

It loads `eval/demos.npz` from the expert's run (see section 2), holds out whole episodes for validation, and trains the student selected by `METHOD` in `.fsm_env`:

| `METHOD` | Needs SMAX/JAX? | Output in `students/<METHOD>_<time>[_<STUDENT_LABEL>]/` |
|---|---|---|
| `bc` | Only for the final win rate (`BC_EVAL_EPISODES`; 0 = fully offline) | `<METHOD>_<ALG>_<MAP>.zip` (network) |
| `dagger` | Yes | `.zip` (network) |
| `tree` | Yes | `.pkl` (tree) and `_rules.txt` (readable rules) |
| `qbn` | For the final win rate and the optional QBN DAgger rounds | `_fsm.json` (states, symbols, transitions) and `_qbn.pt` (QBNs, code books, fine-tuned MMN) |

Every method also writes `_metrics.json` (settings, per-epoch / per-round metrics and the final result, rewritten as it goes so a running job can be followed in the viewer) and `<METHOD>_ep<i>.json` replays of the student playing alone.

How each method works, what its metrics mean and how to tune it are in [src/fsm_distillation/README.md](src/fsm_distillation/README.md).

Load a network student with (`ActorCriticPolicy.load` fails under recent PyTorch, whose `torch.load` defaults to `weights_only=True`):

```python
import torch as th
from stable_baselines3.common.policies import ActorCriticPolicy

saved = th.load("src/output/3m/vdn/<run_id>/students/dagger_<time>/dagger_vdn_3m.zip", weights_only=False)
policy = ActorCriticPolicy(**saved["data"])
policy.load_state_dict(saved["state_dict"])
```

`python src/pipeline.py` runs `simulation.py` (training and/or evaluation, as `TRAIN` / `EVALUATE` say) and then distillation in one go. It hands the run it just trained or evaluated straight to distillation, so `EXPERT_RUN` is ignored there. With `TRAIN_TEAM=red_team` it skips distillation.

---

## 5. View the results

```bash
python viz/server.py          # open http://127.0.0.1:8050  (PORT=8060 ... to change the port)
```

A local web app that only reads files, so it starts instantly and needs no GPU: training curves for each run, every student with its agreement and win rate, the FSM as a clickable state diagram, decision trees as collapsible rules, and replays of saved episodes (downloadable as MP4). See [viz/README.md](viz/README.md).

---

## Results so far

Win rates against the heuristic red team. These come from `src/output/`, which is not in git (it holds hundreds of MB of weights and demos), so a fresh clone has none of them.

| Expert (run) | Expert win rate | Best students (win rate playing alone) |
|---|---|---|
| VDN on `3m` (`20261119-202654_baseline`) | 0.92 (4,000 episodes) | FSM 0.76, tree 0.75 |
| VDN on `3m` (`20261113-122905_baseline`) | 0.83 | BC 0.85, tree 0.55, FSM 0.50 |
| QMIX on `3m` (`20261126-185017_baseline`) | 0.86 | FSM 0.70 |
| VDN on `5m_vs_6m` (`20261126-174037_baseline`) | 0.97 | FSM 0.55 |

Student win rates come from 20–100 episodes each, so they are uncertain by roughly ±0.1.

---

## Layout

```
rl_fsm/
├── README.md, PARAMETERS.md          this file; training-parameter guide
├── requirements.txt, pyproject.toml  dependencies
├── src/
│   ├── simulation/                   train + evaluate (Simulation, Trainer); .sim_env
│   ├── teams/                        Ally / Enemy: which side, which policy; .blue_env, .red_env
│   ├── policy/                       policy wrappers for each algorithm and for FSMs; per-algorithm envs/
│   ├── fsm_distillation/             bc / dagger / tree / qbn students (fsm_distillation.py, tree_policy.py,
│   │                                 qbn_fsm.py, mmn.py) and their README
│   ├── config/fsm_distill/           .fsm_env and its pydantic settings class
│   ├── blue_team_policy/results/     weights and demos from before run folders existed
│   ├── run_dirs.py                   output/ run-folder layout
│   ├── replay_export.py              replay JSON format for the viewer
│   ├── pipeline.py                   train / evaluate + distil in one command
│   └── output/                       all runs (git-ignored)
└── viz/                              results viewer (FastAPI server + static web page)
```

The SMAX environment and the training algorithms come from the unmodified JaxMARL clone in `../JaxMARL` (`jaxmarl/` and `baselines/`). Older weights and students from before run folders existed are in `src/blue_team_policy/results/` and `src/fsm_distillation/results/`; the evaluation and the viewer still find them.
