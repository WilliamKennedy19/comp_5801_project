from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class TeamConfiguration(BaseSettings):
    """A team's side and controlling policy. Policy hyperparameters are in
    policy/policy_config/envs/, selected by ALG."""

    model_config = SettingsConfigDict(case_sensitive=True, extra="ignore")

    # Side of the battle.
    TEAM: Literal["blue_team", "red_team"] = "blue_team"
    # Controlling policy: an algorithm (ippo, iql, vdn, qmix, pqn_vdn, transf_qmix, shaq), "fsm",
    # or "heuristic" (SMAX's built-in policy: red's default; blue only as red's opponent, the naive
    # baseline).
    ALG: str = "vdn"
    # Run whose weights are loaded, by folder name; unset: the newest run with weights. When this
    # team is the learner, the run is selected by RUN_ID in .sim_env instead.
    RUN_ID: str | None = None
    # Team the network was trained as: blue (output/<MAP>/blue/<ALG>/; default) or red
    # (output/<MAP>/red/<ALG>/vs-<opponent>/).
    RUN_TEAM: Literal["blue", "red"] | None = None
    # Algorithm whose observation format the policy expects (default: ALG). Required for "fsm".
    OBS_ALG: str | None = None
    # ALG=fsm: the FSM's student folder or _qbn.pt file, absolute or relative to src/
    # (e.g. output/3m/blue/vdn/<run>/students/qbn-h5o4/<student>). Must be an MMN FSM
    # (QBN_MMN=True). Used when red trains against it.
    FSM_PATH: str | None = None


class RedTeamConfiguration(TeamConfiguration):

    # Merged with the parent's model_config.
    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parent / ".red_env")

    TEAM: Literal["blue_team", "red_team"] = "red_team"
    ALG: str = "heuristic"


class BlueTeamConfiguration(TeamConfiguration):

    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parent / ".blue_env")
