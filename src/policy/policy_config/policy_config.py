from pathlib import Path
from typing import Literal

from pydantic import PrivateAttr
from pydantic_settings import BaseSettings, SettingsConfigDict

Algorithm = Literal["ippo", "iql", "vdn", "qmix", "pqn_vdn", "transf_qmix", "shaq"]

# Settings files, in envs/. IQL, VDN and QMIX have one file per team, envs/<alg>/.<team>_<alg>_env
# (team: blue or red); the other algorithms have a single file shared by both teams.
ENVS_DIR = Path(__file__).resolve().parent / "envs"
TEAM_ENV_ALGS = ("iql", "vdn", "qmix")
ENV_FILES: dict[str, str] = {
    "ippo": ".ippo_env",
    "pqn_vdn": ".pqn_vdn_env",
    "transf_qmix": ".tmix_env",
    "shaq": ".shaq_env",
}
ALGORITHMS = (*TEAM_ENV_ALGS, *ENV_FILES)


def env_file(alg: str, team: str = "blue") -> Path:
    """Return the settings file of alg for team ("blue"/"red", or "blue_team"/"red_team").

    Raises:
        FileNotFoundError: if an IQL, VDN or QMIX file for that team does not exist.
    """
    if alg in TEAM_ENV_ALGS:
        team = team.removesuffix("_team")
        if team not in ("blue", "red"):
            raise ValueError(f"Unknown team {team!r}; expected blue or red")
        path = ENVS_DIR / alg / f".{team}_{alg}_env"
        if not path.exists():
            raise FileNotFoundError(f"No {team} settings for {alg}: {path} does not exist")
        return path
    return ENVS_DIR / ENV_FILES[alg]

# Key prefix of each algorithm's settings (IPPO's are unprefixed). IQL, VDN and QMIX share one
# JaxMARL configuration (ql_rnn_smax.yaml) and therefore the QL_ prefix.
ALG_PREFIXES: dict[str, str] = {
    "ippo": "",
    "iql": "QL_",
    "vdn": "QL_",
    "qmix": "QL_",
    "pqn_vdn": "PQN_",
    "transf_qmix": "TQMIX_",
    "shaq": "SHAQ_",
}

# Settings common to all algorithms.
SHARED_KEYS = ("ALG", "TOTAL_TIMESTEPS", "GAMMA", "NUM_SEEDS")


class PolicyConfiguration(BaseSettings):
    """Training configuration for the JaxMARL baselines, selected by ALG:
      - ippo:         JaxMARL/baselines/IPPO/ippo_rnn_smax.py
      - iql/vdn/qmix: JaxMARL/baselines/QLearning/{iql,vdn,qmix}_rnn.py
      - pqn_vdn:      JaxMARL/baselines/QLearning/pqn_vdn_rnn.py
      - transf_qmix:  JaxMARL/baselines/QLearning/transf_qmix.py
      - shaq:         JaxMARL/baselines/QLearning/shaq.py

    Field names match the env-file keys. Each algorithm's settings carry the prefix in
    ALG_PREFIXES; train_config() removes it for make_train. Use PolicyConfiguration.for_alg(alg, team)
    to read an algorithm's file in envs/ (see env_file). Defaults follow the JaxMARL configurations, except that
    replay buffer sizes are reduced to fit a 6 GB GPU.
    """

    model_config = SettingsConfigDict(case_sensitive=True, extra="ignore")

    # The env file the configuration was read from (None when constructed directly).
    _source: Path | None = PrivateAttr(default=None)

    @classmethod
    def for_alg(cls, alg: str, team: str = "blue") -> "PolicyConfiguration":
        """Read the configuration for alg and team from its file in envs/ (see env_file)."""
        path = env_file(alg, team)
        cfg = cls(ALG=alg, _env_file=path)
        cfg._source = path
        return cfg

    @property
    def source(self) -> Path | None:
        """The env file the configuration was read from."""
        return self._source

    # Algorithm
    ALG: Algorithm = "ippo"

    # Shared by all algorithms
    TOTAL_TIMESTEPS: int = 3_000_000
    GAMMA: float = 0.99
    NUM_SEEDS: int = 1

    # IPPO: rollout / batch size
    NUM_ENVS: int = 128
    NUM_STEPS: int = 128

    # IPPO: PPO optimisation
    LR: float = 0.004
    ANNEAL_LR: bool = True
    UPDATE_EPOCHS: int = 4
    NUM_MINIBATCHES: int = 4
    CLIP_EPS: float = 0.05
    SCALE_CLIP_EPS: bool = False
    GAE_LAMBDA: float = 0.95
    ENT_COEF: float = 0.01
    VF_COEF: float = 0.5
    MAX_GRAD_NORM: float = 0.25

    # IPPO: network
    GRU_HIDDEN_DIM: int = 128
    FC_DIM_SIZE: int = 128

    # IQL / VDN / QMIX: ql_rnn_smax.yaml
    QL_NUM_ENVS: int = 16
    QL_NUM_STEPS: int = 128
    QL_BUFFER_SIZE: int = 1500
    QL_BUFFER_BATCH_SIZE: int = 32
    QL_HIDDEN_SIZE: int = 512
    QL_MIXER_EMBEDDING_DIM: int = 64
    QL_MIXER_HYPERNET_HIDDEN_DIM: int = 256
    QL_MIXER_INIT_SCALE: float = 0.001
    QL_EPS_START: float = 1.0
    QL_EPS_FINISH: float = 0.05
    QL_EPS_DECAY: float = 0.1
    QL_MAX_GRAD_NORM: float = 10.0
    QL_TARGET_UPDATE_INTERVAL: int = 10
    QL_TAU: float = 1.0
    QL_NUM_EPOCHS: int = 8
    QL_LR: float = 0.00005
    QL_LEARNING_STARTS: int = 10000
    QL_LR_LINEAR_DECAY: bool = False
    QL_REW_SCALE: float = 10.0
    QL_TEST_DURING_TRAINING: bool = True
    QL_TEST_INTERVAL: float = 0.05
    QL_TEST_NUM_STEPS: int = 128
    QL_TEST_NUM_ENVS: int = 128

    # PQN-VDN: pqn_vdn_rnn_smax.yaml
    PQN_NUM_ENVS: int = 128
    PQN_NUM_STEPS: int = 128
    PQN_MEMORY_WINDOW: int = 4
    PQN_HIDDEN_SIZE: int = 512
    PQN_NUM_LAYERS: int = 2
    PQN_NORM_INPUT: bool = True
    PQN_NORM_TYPE: str = "batch_norm"
    PQN_EPS_START: float = 1.0
    PQN_EPS_FINISH: float = 0.01
    PQN_EPS_DECAY: float = 0.1
    PQN_MAX_GRAD_NORM: float = 1.0
    PQN_NUM_MINIBATCHES: int = 16
    PQN_NUM_EPOCHS: int = 4
    PQN_LR: float = 0.00025
    PQN_LR_LINEAR_DECAY: bool = True
    PQN_LAMBDA: float = 0.85
    PQN_REW_SCALE: float = 10.0
    PQN_TEST_DURING_TRAINING: bool = True
    PQN_TEST_INTERVAL: float = 0.05
    PQN_TEST_NUM_STEPS: int = 128
    PQN_TEST_NUM_ENVS: int = 128

    # TransfQMIX: transf_qmix_smax.yaml
    TQMIX_NUM_ENVS: int = 16
    TQMIX_NUM_STEPS: int = 128
    TQMIX_N_MINI_UPDATES: int = 4
    TQMIX_BUFFER_SIZE: int = 1500
    TQMIX_BUFFER_BATCH_SIZE: int = 32
    TQMIX_AGENT_INIT_SCALE: float = 1.0
    TQMIX_AGENT_HIDDEN_DIM: int = 32
    TQMIX_AGENT_TRANSF_NUM_LAYERS: int = 2
    TQMIX_AGENT_TRANSF_NUM_HEADS: int = 8
    TQMIX_AGENT_TRANSF_DIM_FF: int = 128
    TQMIX_MIXER_INIT_SCALE: float = 1.0
    TQMIX_MIXER_TRANSF_NUM_LAYERS: int = 2
    TQMIX_MIXER_TRANSF_NUM_HEADS: int = 8
    TQMIX_MIXER_TRANSF_DIM_FF: int = 128
    TQMIX_USE_FAST_ATTENTION: bool = False
    TQMIX_SCALE_INPUTS: bool = True
    TQMIX_EMBEDDER_USE_RELU: bool = True
    TQMIX_EPSILON_START: float = 1.0
    TQMIX_EPSILON_FINISH: float = 0.05
    TQMIX_EPSILON_ANNEAL_TIME: int = 100000
    TQMIX_MAX_GRAD_NORM: float = 1.0
    TQMIX_TARGET_UPDATE_INTERVAL: int = 10
    TQMIX_LR: float = 0.005
    TQMIX_LR_DECAY_TYPE: str = "exp"
    TQMIX_LR_EXP_DECAY_RATE: float = 0.00002
    TQMIX_LR_WARMUP: int = 10
    TQMIX_EPS_ADAM: float = 1e-10
    TQMIX_TD_LAMBDA_LOSS: bool = False
    TQMIX_TD_LAMBDA: float = 0.6
    TQMIX_NUM_TEST_EPISODES: int = 32
    TQMIX_TEST_INTERVAL: int = 100000
    TQMIX_REW_SCALE: float = 10.0

    # SHAQ: shaq_smax.yaml
    SHAQ_NUM_ENVS: int = 8
    SHAQ_NUM_STEPS: int = 100
    SHAQ_BUFFER_SIZE: int = 1500
    SHAQ_BUFFER_BATCH_SIZE: int = 32
    SHAQ_AGENT_HIDDEN_DIM: int = 256
    SHAQ_AGENT_INIT_SCALE: float = 1.0
    SHAQ_PARAMETERS_SHARING: bool = True
    SHAQ_EPSILON_START: float = 1.0
    SHAQ_EPSILON_FINISH: float = 0.05
    SHAQ_EPSILON_ANNEAL_TIME: int = 100000
    SHAQ_MIXER_EMBEDDING_DIM: int = 64
    SHAQ_MIXER_HYPERNET_HIDDEN_DIM: int = 256
    SHAQ_MIXER_INIT_SCALE: float = 0.001
    SHAQ_MAX_GRAD_NORM: float = 10.0
    SHAQ_TARGET_UPDATE_INTERVAL: int = 200
    SHAQ_LR: float = 0.001
    SHAQ_LR_LINEAR_DECAY: bool = False
    SHAQ_EPS_ADAM: float = 0.00001
    SHAQ_WEIGHT_DECAY_ADAM: float = 0.000001
    SHAQ_TD_LAMBDA_LOSS: bool = False
    SHAQ_TD_LAMBDA: float = 0.6
    SHAQ_NUM_TEST_EPISODES: int = 32
    SHAQ_TEST_INTERVAL: int = 100000
    SHAQ_SAMPLE_SIZE: int = 1
    SHAQ_MANUAL_ALPHA_ESTIMATES: float | None = None
    SHAQ_LR_ALPHA: float = 0.0005

    def train_config(self, simulation: dict | None = None) -> dict:
        """Return the configuration dictionary for the selected algorithm's make_train.

        Args:
            simulation: simulation settings (SimulationConfiguration.model_dump()), merged in
                because make_train also reads the environment, map and seed.
        """
        values = self.model_dump()
        prefix = ALG_PREFIXES[self.ALG]
        if not prefix:
            # IPPO: all keys without an algorithm prefix.
            prefixes = tuple(p for p in ALG_PREFIXES.values() if p)
            own = {k: v for k, v in values.items() if not k.startswith(prefixes)}
            return {**(simulation or {}), **own}

        shared = {k: values[k] for k in SHARED_KEYS}
        own = {k.removeprefix(prefix): v for k, v in values.items() if k.startswith(prefix)}
        return {**(simulation or {}), **shared, **own}
