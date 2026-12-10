from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class FSMDistillationConfiguration(BaseSettings):
    """Settings for distilling a trained blue teacher into a student (bc, dagger, tree or qbn).

    Field names match the keys in .fsm_env. Only .fsm_env is read; the simulation and team env
    files do not affect distillation.
    """

    model_config = SettingsConfigDict(
        # Resolved relative to this file, not the working directory.
        env_file=Path(__file__).resolve().parents[0] / ".fsm_env",
        case_sensitive=True,
        extra="ignore",
    )

    # Teacher run folder, relative to src/ or rl_fsm/, or absolute (e.g.
    # output/3m/blue/vdn/2026-11-13_122905). Unset: the newest teacher with weights and
    # demonstrations. The map, algorithm, environment and network sizes are read from the run.
    EXPERT_RUN: str | None = None
    # Derived from EXPERT_RUN (not settings); kept so that saved metrics record them.
    ALG: str | None = None
    MAP_NAME: str | None = None

    # Hidden layer sizes of the feed-forward student.
    BC_HIDDEN_SIZES: list[int] = Field(default_factory=lambda: [64, 64])

    # BC optimisation.
    BC_EPOCHS: int = 100
    BC_BATCH_SIZE: int = 256
    BC_LR: float = 0.0003
    BC_ENT_WEIGHT: float = 0.001
    BC_L2_WEIGHT: float = 0.0
    # METHOD=bc: solo episodes for the student's win rate (0 = skip; BC then needs no JAX).
    BC_EVAL_EPISODES: int = 20

    # Fraction of (observation, action) pairs held out to measure agreement with the teacher.
    VAL_FRACTION: float = 0.1
    SEED: int = 0

    # bc: behaviour cloning on the saved demonstrations. dagger: BC, then rounds in which the
    # student plays, the teacher labels the states reached, and the student is retrained.
    # tree: the DAgger loop with a decision-tree student. qbn: FSM extraction from the teacher's
    # recurrent memory with quantised bottleneck networks.
    METHOD: Literal["bc", "dagger", "tree", "qbn"] = "tree"
    # Optional suffix for the student folder <run>/students/<kind>/<YYYY-MM-DD_HHMMSS>[_<label>]/;
    # kind is derived from the settings (qbn-h<H>o<O>, tree-d<depth>, bc, dagger).
    STUDENT_LABEL: str = ""

    # DAgger rounds (collect with the student, aggregate, retrain) and episodes per round.
    DAGGER_ROUNDS: int = 10
    DAGGER_EPISODES_PER_ROUND: int = 20
    # BC epochs on the aggregated data after each round.
    DAGGER_EPOCHS_PER_ROUND: int = 20
    # Rounds over which the probability that the teacher acts decreases linearly from 1 to 0
    # (imitation's LinearBetaSchedule); 0 means the student always acts.
    DAGGER_BETA_RAMPDOWN: int = 5
    # Solo episodes (beta = 0) for the final win rate.
    DAGGER_EVAL_EPISODES: int = 20

    # Decision tree: maximum depth (None = unlimited) and minimum rows per leaf.
    TREE_MAX_DEPTH: int | None = 8
    TREE_MIN_SAMPLES_LEAF: int = 20

    # QBN: ternary bottleneck units for the hidden state and the observation (up to 3^k states or
    # symbols).
    QBN_HIDDEN_LATENT: int = 8
    QBN_OBS_LATENT: int = 8
    # Activation rounded to -1, 0 or +1 in both QBNs: tanh, or koul = 1.5 tanh(x) + 0.5 tanh(-3x)
    # (Koul et al., 2019). Saved with the FSM; FSMs saved without it use tanh.
    QBN_QUANTISER: Literal["tanh", "koul"] = "tanh"
    # Input of the observation QBN: features (the teacher's f_t, after its first layer, as in Koul et
    # al., 2019; requires QBN_MMN) or raw (the observation o_t). Saved with the FSM; FSMs saved
    # without it use raw.
    QBN_OBS_INPUT: Literal["raw", "features"] = "raw"

    # Switches for the additions to Koul et al. (2019). False sets the matching value to 0 (see
    # _apply_switches), so saved settings show what was used.
    QBN_USE_ACTION_LOSS: bool = True  # QBN_ACTION_WEIGHT
    QBN_USE_Q_WEIGHTING: bool = True  # QBN_Q_TEMPERATURE
    QBN_USE_DAGGER: bool = True  # QBN_DAGGER_ROUNDS

    # QBN layer width and training.
    QBN_WIDTH: int = 256
    QBN_EPOCHS: int = 30
    QBN_BATCH_SIZE: int = 512
    QBN_LR: float = 0.001
    # Weight of an action-prediction loss on the hidden code (0 = reconstruction only).
    QBN_ACTION_WEIGHT: float = 0.0
    # Q-weighted action loss for the action head and MMN fine-tuning. > 0: train towards
    # softmax(Q / (temperature * typical Q gap)) over legal actions; 0: cross-entropy to the
    # teacher's action. Requires an IQL, VDN or QMIX teacher.
    QBN_Q_TEMPERATURE: float = 0.0
    # True: insert the QBNs into the teacher's GRU (Moore machine network, Koul et al., 2019), giving
    # deterministic transitions; requires an IQL, VDN or QMIX teacher. False: build the table from
    # the teacher's quantised hidden states (qbn_fsm.py).
    QBN_MMN: bool = True
    # MMN fine-tuning on the teacher's actions (0 epochs = skip).
    QBN_FINETUNE_EPOCHS: int = 20
    QBN_FINETUNE_BATCH_SIZE: int = 128  # trajectories per step
    QBN_FINETUNE_LR: float = 0.0001
    # Gradient-norm clipping for fine-tuning and QBN DAgger (0 = none). Steps with a non-finite
    # loss are always skipped.
    QBN_MAX_GRAD_NORM: float = 1.0
    # QBN DAgger (QBN_MMN only; 0 rounds = off): each round the MMN plays
    # QBN_DAGGER_EPISODES_PER_ROUND games (each unit follows the teacher with probability beta,
    # decreasing to 0 over QBN_DAGGER_BETA_RAMPDOWN rounds), the teacher labels every step, and the
    # MMN is fine-tuned on all data for QBN_DAGGER_EPOCHS_PER_ROUND epochs.
    # QBN_DAGGER_EVAL_EPISODES: solo games after each round (0 = skip).
    QBN_DAGGER_ROUNDS: int = 0
    QBN_DAGGER_EPISODES_PER_ROUND: int = 20
    QBN_DAGGER_EPOCHS_PER_ROUND: int = 5
    QBN_DAGGER_BETA_RAMPDOWN: int = 3
    QBN_DAGGER_EVAL_EPISODES: int = 10
    # QBN DAgger learning rate (None = QBN_FINETUNE_LR). One optimiser is shared by all rounds.
    QBN_DAGGER_LR: float | None = None
    # Restore the MMN from the round with the best solo win rate before extraction, rather than
    # the last round. Requires QBN_DAGGER_EVAL_EPISODES > 0.
    QBN_DAGGER_KEEP_BEST: bool = True
    # Start from an earlier MMN student of the same teacher (QBN_MMN=True), skipping QBN training
    # and fine-tuning: its student folder, or one of its checkpoints, relative to src/. A folder
    # uses its <stem>_finetuned.pt if present (DAgger from round 1), otherwise its final
    # <stem>_qbn.pt (DAgger continues after its last round). The source's seed, validation split
    # and QBN settings replace those set here. None = train from scratch.
    QBN_MMN_INIT: str | None = None
    # Merge states that rank actions identically and have equivalent transitions.
    QBN_MINIMISE: bool = True
    # Solo episodes for the FSM's win rate (0 = skip).
    FSM_EVAL_EPISODES: int = 20

    # Number of final solo episodes saved as replays for the viewer
    # (<EXPERT_RUN>/students/<kind>/<student>/<METHOD>_ep<i>.json); 0 = none.
    REPLAY_EPISODES: int = 5

    @model_validator(mode="after")
    def _apply_switches(self):
        """Set the value of each switched-off addition to 0, which disables it."""
        if not self.QBN_USE_ACTION_LOSS:
            self.QBN_ACTION_WEIGHT = 0.0
        if not self.QBN_USE_Q_WEIGHTING:
            self.QBN_Q_TEMPERATURE = 0.0
        if not self.QBN_USE_DAGGER:
            self.QBN_DAGGER_ROUNDS = 0
        return self
