from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SimulationConfiguration(BaseSettings):
    """Simulation settings: environment, run behaviour and evaluation.

    Field names match the keys in .sim_env. Team settings are in teams/teams_config/ and policy
    hyperparameters in policy/policy_config/.
    """

    model_config = SettingsConfigDict(
        # Resolved relative to this file, not the working directory.
        env_file=Path(__file__).resolve().parent / ".sim_env",
        case_sensitive=True,
        extra="ignore",
    )

    # Environment
    ENV_NAME: str = "HeuristicEnemySMAX"
    MAP_NAME: str = "2s3z"
    ENV_KWARGS: dict[str, Any] = Field(
        default_factory=lambda: {
            "see_enemy_actions": True,
            "walls_cause_death": True,
            "attack_mode": "closest",
        }
    )

    # Train the learning team in a new run folder, and/or evaluate a run (the one just trained,
    # otherwise RUN_ID, otherwise the newest run with weights).
    TRAIN: bool = True
    EVALUATE: bool = True
    # Learning team:
    #   blue_team  blue's ALG against the heuristic red team; runs in output/<MAP>/blue/<ALG>/
    #   red_team   red's ALG (iql, vdn or qmix) against the FSM in .blue_env (ALG=fsm, FSM_PATH);
    #              runs in output/<MAP>/red/<ALG>/vs-<FSM>/
    TRAIN_TEAM: Literal["blue_team", "red_team"] = "blue_team"
    # Red training against an FSM: weight of the potential-based approach reward (0 = off). It does
    # not change the optimal policy and is not used in evaluation. See FSMAllySMAX in fsm_ally_env.py.
    RED_APPROACH_SHAPING: float = 0.0

    # Run folders are named <YYYY-MM-DD_HHMMSS>[_<RUN_LABEL>] (see run_dirs.py).
    RUN_LABEL: str = ""
    # Run to evaluate, by folder name (red runs are found under any opponent). Unset: the newest
    # run with trained weights. Distillation uses EXPERT_RUN in .fsm_env instead.
    RUN_ID: str | None = None

    # Save the parameters with the best greedy test win rate during training (IQL, VDN, QMIX) as
    # train/weights.safetensors, and the final parameters as train/weights_final.safetensors.
    # False = save the final parameters only.
    KEEP_BEST_WEIGHTS: bool = True

    # Evaluation
    GREEDY: bool = True
    EPISODES: int = 50
    # SMAX's time limit (max_steps) for evaluation games only; None = the environment's default
    # (100), as in training and distillation. Evaluations with a limit are saved in
    # <eval folder>_steps<N>/, so they do not replace those with the default limit.
    EVAL_MAX_STEPS: int | None = None
    # Save demonstrations to <run>/eval/demos.npz.
    SAVE_DEMOS: bool = True
    # Number of episodes saved as replays (<run>/eval/expert_ep<i>.json); 0 = none.
    REPLAY_EPISODES: int = 5

    # Base random seed.
    SEED: int = 0
