from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class FSMDistillationConfiguration(BaseSettings):
    """Settings for distilling a trained blue-team expert into a student (bc, dagger, tree, qbn).

    Field names match the .fsm_env keys exactly. Only .fsm_env is read: the expert is chosen by
    EXPERT_RUN, and the simulation and team env files have no effect on distillation.
    """

    model_config = SettingsConfigDict(
        # config/fsm_distill/.fsm_env, resolved relative to this file rather than the working directory
        env_file=Path(__file__).resolve().parents[0] / ".fsm_env",
        case_sensitive=True,
        extra="ignore",
    )

    # Expert to distil: its run folder, relative to src/ (or to rl_fsm/, or absolute), e.g.
    # output/3m/blue/vdn/2026-11-13_122905. Unset = the newest teacher (blue run) that has both trained
    # weights and demos (eval/demos.npz). Everything else about the expert (map, algorithm,
    # environment, network sizes) is read from that run's folder and run.json, never from
    # .sim_env or the team env files.
    EXPERT_RUN: str | None = None
    # Filled in from EXPERT_RUN; not settings. Kept on the config so the saved metrics record them
    ALG: str | None = None
    MAP_NAME: str | None = None

    # Student network: hidden layer sizes of the feed-forward policy
    BC_HIDDEN_SIZES: list[int] = Field(default_factory=lambda: [64, 64])

    # BC optimisation
    BC_EPOCHS: int = 100
    BC_BATCH_SIZE: int = 256
    BC_LR: float = 0.0003
    BC_ENT_WEIGHT: float = 0.001
    BC_L2_WEIGHT: float = 0.0
    # METHOD=bc: episodes the finished student plays alone in SMAX for its win rate (0 = skip,
    # keeping BC fully offline without JAX)
    BC_EVAL_EPISODES: int = 20

    # Fraction of the (obs, action) pairs held out to measure agreement with the expert
    VAL_FRACTION: float = 0.1
    SEED: int = 0

    # "bc": clone the saved demos only. "dagger": start from BC on the saved demos, then repeatedly
    # let the student play, label the states it reaches with the expert's actions, and retrain.
    # "tree": the DAgger loop with a decision-tree student. "qbn": extract an FSM from the
    # expert's recurrent memory with quantised bottleneck networks.
    METHOD: Literal["bc", "dagger", "tree", "qbn"] = "tree"
    # Each distillation is saved to <run>/students/<kind>/<YYYY-MM-DD_HHMMSS>[_<STUDENT_LABEL>]/,
    # kind from the settings: qbn-h<QBN_HIDDEN_LATENT>o<QBN_OBS_LATENT>, tree-d<TREE_MAX_DEPTH>, bc, dagger;
    # the label (e.g. "h4_o5") is optional and only helps tell experiments apart
    STUDENT_LABEL: str = ""

    # DAgger: rounds of (collect with the student, aggregate, retrain)
    DAGGER_ROUNDS: int = 10
    DAGGER_EPISODES_PER_ROUND: int = 20
    # BC epochs on the aggregated data after each round
    DAGGER_EPOCHS_PER_ROUND: int = 20
    # Probability the expert (not the student) acts falls linearly from 1 to 0 over this many
    # rounds (imitation's LinearBetaSchedule); 0 here means the student always acts
    DAGGER_BETA_RAMPDOWN: int = 5
    # Episodes the finished student plays alone (beta = 0) to measure its win rate
    DAGGER_EVAL_EPISODES: int = 20

    # Decision tree (METHOD=tree): maximum depth (None = unlimited) and minimum rows per leaf.
    # Shallower trees with bigger leaves give fewer, more readable rules.
    TREE_MAX_DEPTH: int | None = 8
    TREE_MIN_SAMPLES_LEAF: int = 20

    # QBN FSM (METHOD=qbn): bottleneck units for the hidden state and the observation. Each unit
    # takes -1/0/+1, so more units allow more FSM states / input symbols (finer but larger FSM)
    QBN_HIDDEN_LATENT: int = 8
    QBN_OBS_LATENT: int = 8
    # Width of the QBN encoder/decoder layers, and their training
    QBN_WIDTH: int = 256
    QBN_EPOCHS: int = 30
    QBN_BATCH_SIZE: int = 512
    QBN_LR: float = 0.001
    # Weight of the hidden QBN's action loss: a small head must predict the expert's action from
    # the hidden code, so the code keeps what the expert decides. 0 = reconstruction only
    QBN_ACTION_WEIGHT: float = 0.0
    # Q-weighted action loss (action head and MMN fine-tuning): > 0 trains towards the expert's
    # softmax(Q / (temperature x typical Q gap)) over legal actions instead of its one chosen action,
    # so near-tied actions cost little and clearly worse ones a lot. 0 = plain cross-entropy.
    # Needs an IQL/VDN/QMIX expert
    QBN_Q_TEMPERATURE: float = 0.0
    # True: insert the QBNs into the expert's GRU (a Moore machine network, Koul et al.) so the
    # transitions are computed by the network and fully deterministic. Needs an IQL/VDN/QMIX expert.
    # False: build the table from the expert's own quantised hidden states (qbn_fsm.py only)
    QBN_MMN: bool = True
    # Fine-tune the MMN (QBNs and expert weights) to reproduce the expert's actions; 0 = skip
    QBN_FINETUNE_EPOCHS: int = 20
    QBN_FINETUNE_BATCH_SIZE: int = 128  # trajectories per step
    QBN_FINETUNE_LR: float = 0.0001
    # Clip the fine-tuning gradients (initial fine-tune and QBN DAgger) to this norm; 0 = no clipping.
    # Steps with a NaN / infinite loss are always skipped, whatever this is
    QBN_MAX_GRAD_NORM: float = 1.0
    # DAgger for the MMN (QBN_MMN only): after fine-tuning, QBN_DAGGER_ROUNDS rounds of: the MMN
    # plays QBN_DAGGER_EPISODES_PER_ROUND games (mixed with the expert with probability beta, which
    # falls to 0 over QBN_DAGGER_BETA_RAMPDOWN rounds), the expert labels every step, and the MMN is
    # fine-tuned on all data so far for QBN_DAGGER_EPOCHS_PER_ROUND epochs. 0 rounds = off.
    # QBN_DAGGER_EVAL_EPISODES: games the MMN plays alone after each round (0 = skip)
    QBN_DAGGER_ROUNDS: int = 0
    QBN_DAGGER_EPISODES_PER_ROUND: int = 20
    QBN_DAGGER_EPOCHS_PER_ROUND: int = 5
    QBN_DAGGER_BETA_RAMPDOWN: int = 3
    QBN_DAGGER_EVAL_EPISODES: int = 10
    # Learning rate of the QBN DAgger fine-tuning; unset = QBN_FINETUNE_LR. One optimiser is kept
    # across all rounds, so each round continues training rather than restarting Adam
    QBN_DAGGER_LR: float | None = None
    # Restore the MMN of the round with the best alone win rate before extracting the FSM, instead
    # of the last round's (rounds can swing a lot). Needs QBN_DAGGER_EVAL_EPISODES > 0
    QBN_DAGGER_KEEP_BEST: bool = True
    # Merge states with the same action and equivalent transitions
    QBN_MINIMISE: bool = True
    # Episodes the FSM plays alone in SMAX to measure its win rate (0 = skip)
    FSM_EVAL_EPISODES: int = 20

    # Save the first N of the final student-alone episodes as replays for the visualizer
    # (<EXPERT_RUN>/students/<kind>/<student>/<METHOD>_ep<i>.json); 0 = none
    REPLAY_EPISODES: int = 5
