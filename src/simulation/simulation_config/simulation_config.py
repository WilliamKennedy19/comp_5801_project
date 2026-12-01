from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SimulationConfiguration(BaseSettings):
    """What the simulation itself needs: the environment, the run folder and the evaluation.

    Field names match the keys in .sim_env exactly. Each team's own settings are in
    teams/teams_config/, and the policies' hyperparameters in policy/policy_config/.
    """

    model_config = SettingsConfigDict(
        # .sim_env next to this file, resolved relative to it rather than the working directory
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

    # What a run does: train the learning team's policy in a new run folder, and/or evaluate a run's
    # policy (the one just trained, else RUN_ID, else the newest run with weights)
    TRAIN: bool = True
    EVALUATE: bool = True
    # Which team learns and is evaluated:
    #   blue_team  blue's ALG (.blue_env), against the red team's heuristic (runs in output/<MAP>/blue/<ALG>/)
    #   red_team   red's ALG (.red_env: iql, vdn or qmix), against blue played by the FSM in .blue_env
    #              (ALG=fsm, FSM_PATH=...); runs in output/<MAP>/red/<ALG>/vs-<FSM>/, e.g. vs-blue-qmix-fsm-h5o4
    TRAIN_TEAM: Literal["blue_team", "red_team"] = "blue_team"
    # TRAIN_TEAM=red_team against the blue FSM: potential-based reward for red closing in on blue
    # while it trains (0 = off). Doesn't change which policy is best, only how fast red finds blue;
    # evaluation never uses it. See FSMAllySMAX in fsm_ally_env.py
    RED_APPROACH_SHAPING: float = 0.0

    # Output runs: <run>/{run.json,train,eval,students}, named <YYYY-MM-DD_HHMMSS>[_<RUN_LABEL>] (see run_dirs.py)
    # Optional label appended to a new run's id, e.g. "hidden128"
    RUN_LABEL: str = ""
    # The run to evaluate, by its folder name (e.g. 2026-11-26_185017; red runs are found under any
    # opponent); unset = the newest run with trained weights (distillation uses EXPERT_RUN in .fsm_env)
    RUN_ID: str | None = None

    # Evaluation
    GREEDY: bool = True
    EPISODES: int = 50
    # Save the episodes' demonstrations (<run>/eval/demos.npz)
    SAVE_DEMOS: bool = True
    # Save the first N episodes as replays for the visualizer (<run>/eval/expert_ep<i>.json); 0 = none
    REPLAY_EPISODES: int = 5

    # Base PRNG seed
    SEED: int = 0
