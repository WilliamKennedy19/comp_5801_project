from jaxmarl.wrappers.baselines import load_params

import run_dirs
from policy.policy import Policy, make_policy
from simulation.utils import match_network_sizes
from teams.teams_config.team_config import BlueTeamConfiguration, RedTeamConfiguration, TeamConfiguration


class Team:
    """One side of the battle: its settings and controlling policy."""

    config_class: type[TeamConfiguration] = TeamConfiguration

    def __init__(self, model_config: TeamConfiguration | None = None):
        self.model_config = model_config or self.config_class()
        self.policy: Policy | None = None
        self.run_dir = None  # run whose weights load_policy loaded

    @property
    def is_learned(self) -> bool:
        """True if a loaded policy controls the team; False for the built-in heuristic."""
        return self.model_config.ALG != "heuristic"

    def obs_format(self) -> str:
        """Return the observation format the policy was trained with: "raw" (the environment's
        observation) or "id" (the observation with the unit's one-hot ID appended, and zeros for
        dead units)."""
        alg = self.model_config.OBS_ALG or self.model_config.ALG
        if alg == "ippo":
            return "raw"
        if alg == "transf_qmix":
            raise NotImplementedError("transf_qmix needs per-unit feature rows, not supported in two-team play yet")
        return "id"

    def team_agents(self, env) -> list[str]:
        """Return this team's unit names in env: ally_* for blue, enemy_* for red."""
        prefix = "ally_" if self.model_config.TEAM == "blue_team" else "enemy_"
        names = getattr(env, "all_agents", env.agents)
        return [a for a in names if a.startswith(prefix)]

    def load_policy(self, env, policy_cfg: dict, map_name: str, run_id: str | None = None,
                    greedy: bool = True, fsm=None, run_team: str | None = None) -> Policy:
        """Build the policy selected by model_config.ALG and store it in self.policy.

        For a trained network (ippo, iql, vdn, qmix, pqn_vdn, transf_qmix, shaq), loads the weights
        of run run_id (default: the newest run with weights) among the runs trained as run_team,
        i.e. output/<map_name>/blue/<ALG>/ or output/<map_name>/red/<ALG>/vs-<opponent>/. For "fsm",
        the FSM object is passed as fsm and nothing is loaded.

        Args:
            env: SMAX environment in which the policy acts.
            policy_cfg: the algorithm's unprefixed settings (as from PolicyConfiguration.train_config()).
                Layer sizes stored in the weights take precedence.
            map_name: SMAX map the weights were trained on.
            run_id: training run to load; None for the newest run with weights.
            greedy: take the most likely action instead of sampling (only IPPO samples).
            fsm: FSM controller, when ALG is "fsm".
            run_team: team the network was trained as, "blue" (teacher) or "red"; defaults to
                model_config.RUN_TEAM, then "blue".
        """
        alg = self.model_config.ALG
        if alg == "heuristic":
            raise ValueError("ALG=heuristic is the environment's built-in policy; there is nothing to load")
        if alg == "fsm":
            if fsm is None:
                raise ValueError("ALG=fsm needs the FSM object: load_policy(..., fsm=...)")
            self.policy = make_policy("fsm", None, env, fsm)
            return self.policy

        run_team = run_team or self.model_config.RUN_TEAM or "blue"
        run_dir = run_dirs.find_run(map_name, run_team, alg, run_id)
        if run_dir is None or not (run_dir / run_dirs.WEIGHTS).exists():
            raise FileNotFoundError(
                f"No trained weights for {alg} on {map_name} in {run_dirs.alg_dir(map_name, run_team, alg)}"
            )
        self.run_dir = run_dir
        print(f"{self.model_config.TEAM}: {alg} weights from {run_dir}")
        params = load_params(run_dir / run_dirs.WEIGHTS)
        cfg = match_network_sizes({**policy_cfg, "ALG": alg}, params)
        self.policy = make_policy(alg, cfg, env, params, greedy, self.team_agents(env))
        return self.policy


class RedTeam(Team):
    config_class = RedTeamConfiguration


class BlueTeam(Team):
    config_class = BlueTeamConfiguration
