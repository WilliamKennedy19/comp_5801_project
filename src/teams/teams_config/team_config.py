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
    # transf_qmix, shaq), "fsm", or "heuristic" (the enemy only: the environment's built-in policy)
    ALG: str = "vdn"
    # Which trained run's weights to load; unset = the newest run with trained weights.
    # (The ally's run is chosen by RUN_ID in .sim_env, since a run also holds its evaluations.)
    RUN_ID: str | None = None
    # The algorithm whose observation format the policy expects; unset = ALG. Needed for "fsm",
    # which was distilled from the observations of some expert (e.g. vdn).
    OBS_ALG: str | None = None


class EnemyConfiguration(TeamConfiguration):

    # Merged with the parent's model_config
    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parent / ".enemy_env")

    TEAM: Literal["blue_team", "red_team"] = "red_team"
    ALG: str = "heuristic"


class AllyConfiguration(TeamConfiguration):

    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parent / ".ally_env")
