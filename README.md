# Training Opponents Against Finite-State Machine Distillations of Multi-Agent Recurrent Policies

COMP 5801 project. A blue team is trained in SMAX (JaxMARL's StarCraft Multi-Agent Challenge) against the built-in heuristic red team with IQL, VDN or QMIX (the **teacher**). The teacher is distilled into a finite-state machine (the **student**) with quantized bottleneck networks (Koul et al., 2019). A red team is then trained against the student and evaluated against both the student and the teacher. A red **oracle** is trained directly against the teacher for comparison.

```
1. Train and evaluate the blue teacher      src/simulation/simulation.py      (JAX)
2. Distill the student FSM                  src/fsm_distillation/fsm_distillation.py   (PyTorch)
3. Train red against the student            src/simulation/simulation.py
4. Train the red oracle against the teacher src/simulation/simulation.py
5. Evaluate red against the teacher         src/simulation/simulation.py
6. Draw the figures                         src/fsm_distillation/figures/plot_*.py
```

Run all commands from the repository root (`rl_fsm/`).

---

## 1. Setup

You need Python 3.12 on Linux or WSL2 and an NVIDIA GPU. The project was developed on a 6 GB GTX 1060.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# JaxMARL, cloned next to this repository and pinned to the commit the code was written against
git clone https://github.com/FLAIROx/JaxMARL.git ../JaxMARL
git -C ../JaxMARL checkout 3ba06c2

pip install -r requirements.txt     # includes -e ../JaxMARL[algs]
pip install -U "jax[cuda12]"        # in case JaxMARL replaced JAX with a CPU-only build

python -c "import jax; print(jax.devices())"   # should list a CudaDevice
```

Use `jax[cuda12]`, not `jax[cuda13]`: CUDA 13 does not support Pascal GPUs such as the GTX 1060.

---

## 2. Configuration

All settings are read from env files, not command-line arguments. Every setting is commented in its file.

| File | Purpose |
|---|---|
| `src/simulation/simulation_config/.sim_env` | Map, learning team (`TRAIN_TEAM`), train/evaluate, run to evaluate (`RUN_ID`), episodes, evaluation step limit |
| `src/teams/teams_config/.blue_env` | Blue's policy: a teacher network (`ALG`, `RUN_ID`) or a student FSM (`ALG=fsm`, `FSM_PATH`) |
| `src/teams/teams_config/.red_env` | Red's policy: `heuristic`, or the algorithm red learns (`iql`, `vdn`, `qmix`) |
| `src/policy/policy_config/envs/<alg>/.blue_<alg>_env`, `.red_<alg>_env` | IQL/VDN/QMIX hyperparameters for the team being trained |
| `src/config/fsm_distill/.fsm_env` | Distillation: teacher run (`EXPERT_RUN`) and QBN settings |

Runs are written to `src/output/`:

```
src/output/<MAP>/
    blue/<ALG>/<run>/                               teacher
        students/qbn-h<H>o<O>/<student>/            student FSM (H, O = hidden and observation code sizes)
    red/<ALG>/vs-blue-<ALG>-fsm-h<H>o<O>/<run>/     red trained against a student
    red/<ALG>/vs-blue-<ALG>/<run>/                  red oracle trained against a teacher
<run>/run.json                 full configuration of the run
<run>/eval/summary.json        win rate, games at the step limit, wall/combat deaths, against the run's own opponent
<run>/eval_vs_blue-<ALG>/      red evaluated against the teacher
<run>/eval_vs_blue-<ALG>_steps<N>/   the same with an N-step limit
```

A `<run>` folder is named by its start time (`YYYY-MM-DD_HHMMSS`, plus an optional `_<RUN_LABEL>`). Settings named `RUN_ID` take this folder name.

---

## 3. Running the pipeline

The pipeline runs on the `3m`, `5m_vs_6m` and `2s3z` maps with `iql`, `vdn` or `qmix`, using `SEED=0` and `ENV_KWARGS={"see_enemy_actions": true, "walls_cause_death": true, "attack_mode": "closest"}`. Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before each `simulation.py` command, so that JAX does not reserve most of the GPU memory at startup.

### 3.1 Hyperparameters

Set these values in the policy env files for the team being trained:

```
QL_NUM_ENVS=16            QL_NUM_STEPS=64           QL_BUFFER_SIZE=2500       QL_BUFFER_BATCH_SIZE=32
QL_HIDDEN_SIZE=512        QL_MIXER_EMBEDDING_DIM=64 QL_MIXER_HYPERNET_HIDDEN_DIM=256
QL_LR=0.0001              QL_LR_LINEAR_DECAY=False  QL_NUM_EPOCHS=8           QL_MAX_GRAD_NORM=10
QL_TARGET_UPDATE_INTERVAL=10  QL_TAU=1.0          QL_LEARNING_STARTS=10000  QL_REW_SCALE=10
QL_EPS_START=1.0          QL_EPS_FINISH=0.05        QL_EPS_DECAY=0.1 to 0.2
TOTAL_TIMESTEPS=2000000 to 6000000   (more for harder maps: 2M for 3m, 3M to 6M for 5m_vs_6m and 2s3z)
```

Each run records the values it was trained with in its `run.json`.

### 3.2 Train and evaluate the blue teachers

In `.sim_env`: `TRAIN_TEAM=blue_team`, `TRAIN=True`, `EVALUATE=True`, `EPISODES=300`, `KEEP_BEST_WEIGHTS=True`, and `MAP_NAME`. In `.blue_env`: `ALG`. In `.red_env`: `ALG=heuristic`.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python src/simulation/simulation.py
```

This writes `train/weights.safetensors` and `eval/`. The evaluation's `demos.npz` holds the demonstrations used for distillation. `eval/summary.json` holds the teacher's win rate against the heuristic.

### 3.3 Distill the students

In `.fsm_env`, set `EXPERT_RUN=output/<MAP>/blue/<ALG>/<teacher run>` and the student settings:

```
METHOD=qbn
QBN_HIDDEN_LATENT=4          QBN_OBS_LATENT=5            QBN_QUANTISER=koul       QBN_OBS_INPUT=features
QBN_MMN=True                 QBN_MINIMISE=True           QBN_USE_ACTION_LOSS=True QBN_USE_Q_WEIGHTING=True
QBN_ACTION_WEIGHT=0.5        QBN_Q_TEMPERATURE=0.7       QBN_USE_DAGGER=True
QBN_WIDTH=512  QBN_EPOCHS=150  QBN_BATCH_SIZE=256  QBN_LR=0.001
QBN_FINETUNE_EPOCHS=150  QBN_FINETUNE_BATCH_SIZE=128  QBN_FINETUNE_LR=0.0003  QBN_MAX_GRAD_NORM=1.0
QBN_DAGGER_ROUNDS=5  QBN_DAGGER_EPISODES_PER_ROUND=200  QBN_DAGGER_EPOCHS_PER_ROUND=10
QBN_DAGGER_BETA_RAMPDOWN=3  QBN_DAGGER_LR=0.00003  QBN_DAGGER_EVAL_EPISODES=100  QBN_DAGGER_KEEP_BEST=True
FSM_EVAL_EPISODES=300  VAL_FRACTION=0.1  SEED=0
```

```bash
python src/fsm_distillation/fsm_distillation.py
```

The student is saved to `<teacher run>/students/qbn-h4o5/<time>/`. It contains:
- `*_fsm.json`: the machine.
- `*_qbn.pt`: the QBNs and the MMN.
- `*_metrics.json`: states, symbols, transitions, agreement and win rate under `final`, plus the per-round DAgger results.

To run DAgger on an existing student instead of training from scratch, set `QBN_MMN_INIT=<student folder>`.

### 3.4 Train red against the student

In `.sim_env`, set:
- `TRAIN_TEAM=red_team`
- `TRAIN=True`
- `EVALUATE=True`
- `RED_APPROACH_SHAPING=2`. This applies only during training, and evaluation always uses the unshaped game.

In `.blue_env`, set `ALG=fsm` and `FSM_PATH=output/<MAP>/blue/<ALG>/<teacher run>/students/qbn-h4o5/<student>`. In `.red_env`, set `ALG=iql|vdn|qmix`.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python src/simulation/simulation.py
```

The run's `eval/summary.json` is red against the student: the win rate, the games at the step limit, and the blue and red wall/combat deaths.

### 3.5 Train the red oracle against the teacher

This uses the same settings as 3.4 except in `.blue_env`: `ALG=<teacher's algorithm>` and `RUN_ID=<teacher run>`. Optionally set `RUN_LABEL=oracle`. The oracle's `eval/summary.json` is its win rate against the teacher.

### 3.6 Evaluate red against the teacher

In `.sim_env`, set `TRAIN=False`, `EVALUATE=True` and `RUN_ID=<red run>`. In `.blue_env`, set `ALG=<teacher's algorithm>` and `RUN_ID=<teacher run>`. In `.red_env`, set `ALG=<red's algorithm>`. Results are written to `<red run>/eval_vs_blue-<ALG>/summary.json`.

For the longer step limits, also set `EVAL_MAX_STEPS=400` or `EVAL_MAX_STEPS=1000` in `.sim_env`. Results are then written to `eval_vs_blue-<ALG>_steps400/` or `_steps1000/`.

### 3.7 Figures

```bash
python src/fsm_distillation/figures/plot_moore.py           # moore_machine
python src/fsm_distillation/figures/plot_mmn_unrolled.py    # mmn_unrolled
python src/fsm_distillation/figures/plot_quantiser.py       # quantiser_comparison
python src/fsm_distillation/figures/plot_qbn_general.py     # qbn_general
python src/fsm_distillation/figures/plot_qbn_diagrams.py    # qbn_rnn
python src/fsm_distillation/figures/plot_finetune.py        # dagger_win, dagger_agreement, finetune_agreement
python src/fsm_distillation/figures/plot_fsm_size.py        # fsm_size_<map>_best
```

Figures are written next to the scripts. The first five are diagrams. The last two read the runs in `src/output/` and select runs by the IDs in `PAPER` (students) and `PAPER_TEACHERS` (teachers) in [plot_fsm_size.py](src/fsm_distillation/figures/plot_fsm_size.py). Set these to your own run IDs before running them.

---

## 4. Viewing runs (optional)

```bash
python viz/server.py          # http://127.0.0.1:8050
```

This is a read-only web viewer for training curves, students, FSM state diagrams and episode replays. It needs no GPU. See [viz/README.md](viz/README.md).

---

## Repository layout

```
rl_fsm/
├── requirements.txt
├── src/
│   ├── simulation/         training and evaluation; fsm_ally_env.py runs the student FSM as red's opponent
│   ├── teams/              team env files (.blue_env, .red_env)
│   ├── policy/             policy wrappers and IQL/VDN/QMIX hyperparameter env files
│   ├── fsm_distillation/   QBN/MMN distillation (fsm_distillation.py, qbn_fsm.py, mmn.py) and figures/
│   ├── config/fsm_distill/ .fsm_env
│   ├── run_dirs.py         output folder layout
│   └── output/             all runs (not tracked by git)
└── viz/                    results viewer
```
