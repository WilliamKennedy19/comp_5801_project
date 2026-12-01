from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class TeamConfiguration(BaseSettings):
    """Which side a team plays and which policy controls it. The policy's own hyperparameters
    are in policy/policy_config/envs/, selected by ALG."""

    model_config = SettingsConfigDict(case_sensitive=True, extra="ignore")

    # Side of the battle
    TEAM: Literal["blue_team", "red_team"] = "blue_team"
    # Policy that controls the team: an algorithm name (ippo, iql, vdn, qmix, pqn_vdn,
    # transf_qmix, shaq), "fsm", or "heuristic" (red only: the environment's built-in policy)
    ALG: str = "vdn"
    # Which trained run's weights to load (its folder name, e.g. 2026-11-26_185017); unset = the
    # newest run with trained weights. (When blue learns, its run is chosen by RUN_ID in .sim_env
    # instead, since a run also holds its evaluations; likewise red's when red learns.)
    RUN_ID: str | None = None
    # Which team that network was trained as: blue (a teacher, output/<MAP>/blue/<ALG>/; the default)
    # or red (trained against a blue FSM, output/<MAP>/red/<ALG>/vs-<opponent>/). Set red for the red
    # team to play a network trained as red.
    RUN_TEAM: Literal["blue", "red"] | None = None
    # The algorithm whose observation format the policy expects; unset = ALG. Needed for "fsm",
    # which was distilled from the observations of some expert (e.g. vdn).
    OBS_ALG: str | None = None
    # ALG=fsm: the extracted FSM to play, as its student folder or its _qbn.pt file, absolute or
    # relative to src/ (e.g. output/3m/blue/vdn/<run>/students/qbn-h5o4/<student>). Must be an MMN FSM
    # (QBN_MMN=True). Used when training the red team against it (TRAIN_TEAM=red_team in .sim_env).
    FSM_PATH: str | None = None


class RedTeamConfiguration(TeamConfiguration):

    # Merged with the parent's model_config
    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parent / ".red_env")

    TEAM: Literal["blue_team", "red_team"] = "red_team"
    ALG: str = "heuristic"


class BlueTeamConfiguration(TeamConfiguration):

    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parent / ".blue_env")
