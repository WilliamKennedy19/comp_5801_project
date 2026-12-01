from jaxmarl.wrappers.baselines import load_params

import run_dirs
from policy.policy import Policy, make_policy
from simulation.utils import match_network_sizes
from teams.teams_config.team_config import BlueTeamConfiguration, RedTeamConfiguration, TeamConfiguration


class Team:
    """One side of the battle: its settings and the policy that controls it."""

    config_class: type[TeamConfiguration] = TeamConfiguration

    def __init__(self, model_config: TeamConfiguration | None = None):
        self.model_config = model_config or self.config_class()
        self.policy: Policy | None = None
        self.run_dir = None  # the run whose weights load_policy loaded

    @property
    def is_learned(self) -> bool:
        """Whether a loaded policy controls the team (False: the environment's built-in heuristic)."""
        return self.model_config.ALG != "heuristic"

    def obs_format(self) -> str:
        """How the policy expects its observations, following how its algorithm was trained:
        "raw" (the environment's observation vector) or "id" (that vector with the unit's one-hot
        id appended, and zeros for dead units)."""
        alg = self.model_config.OBS_ALG or self.model_config.ALG
        if alg == "ippo":
            return "raw"
        if alg == "transf_qmix":
            raise NotImplementedError("transf_qmix needs per-unit feature rows, not supported in two-team play yet")
        return "id"

    def team_agents(self, env) -> list[str]:
        """Names of this team's units in env: ally_* for the blue team, enemy_* for the red team."""
        prefix = "ally_" if self.model_config.TEAM == "blue_team" else "enemy_"
        names = getattr(env, "all_agents", env.agents)
        return [a for a in names if a.startswith(prefix)]

    def load_policy(self, env, policy_cfg: dict, map_name: str, run_id: str | None = None,
                    greedy: bool = True, fsm=None, run_team: str | None = None) -> Policy:
        """Build the policy that controls this team, as chosen by model_config.ALG, and set self.policy.

        For a trained network (ippo, iql, vdn, qmix, pqn_vdn, transf_qmix, shaq), loads the weights
        of the run run_id (the newest run with weights if None) among the runs trained as run_team:
        output/<map_name>/blue/<ALG>/ or output/<map_name>/red/<ALG>/vs-<opponent>/ (see run_dirs.py).
        For "fsm", pass the extracted FSM object as fsm; nothing is loaded from disk.

        Args:
            env: the SMAX environment the policy will act in.
            policy_cfg: the algorithm's settings with the prefix stripped (HIDDEN_SIZE, not
                QL_HIDDEN_SIZE), as PolicyConfiguration.train_config() produces them. Layer
                sizes stored in the weights replace the ones in policy_cfg.
            map_name: the SMAX map the weights were trained on.
            run_id: which training run to load; None for the newest one with trained weights.
            greedy: take the most likely action instead of sampling (only IPPO samples).
            fsm: the FSM controller, when ALG is "fsm".
            run_team: which team the network was trained as: "blue" (a teacher, the default) or
                "red" (trained against a blue FSM); default model_config.RUN_TEAM, else "blue".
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
