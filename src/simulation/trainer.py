from pathlib import Path

import jax
import wandb
from baselines.IPPO.ippo_rnn_smax import make_train
from jaxmarl.wrappers.baselines import SMAXLogWrapper, save_params

import run_dirs
from simulation.fsm_ally_env import FSMAllySMAX, RedWinLogWrapper
from simulation.utils import LEARNING_MODULES, PARAM_GETTERS, log_metrics, save_metrics


class Trainer:
    """Trains the learning team (simulation.learner: blue, or red with TRAIN_TEAM=red_team) with its
    configured algorithm.

    The JaxMARL trainers build and compile their own training loop; this class supplies the
    environment, seed and settings (simulation.make_env(), simulation.train_config()) and selects
    the algorithm (simulation.learner.model_config.ALG).
    """

    def __init__(self, simulation):
        self.simulation = simulation

    def train(self) -> tuple[dict, list[dict]]:
        """Train the learner against the opposing team (the heuristic red team or the blue FSM),
        printing win_rate after each update.

        win_rate is the training win rate for IPPO and the greedy test win rate (updated every
        TEST_INTERVAL) for the Q-learning algorithms; train_win_rate is the win rate with exploration.

        Returns:
            tuple: (trained agent network parameters, list of per-update metrics).
        """
        alg = self.simulation.learner.model_config.ALG
        cfg = self.simulation.train_config()
        history = []

        def capture(metrics: dict, **kwargs):  # PQN-VDN also passes step=
            log_metrics(history, metrics)

        # The trainers report per-update metrics through wandb.log from inside the compiled loop
        # (the Q-learning trainers only if WANDB_MODE is not "disabled" or WANDB_ONLINE_REPORT is
        # set). Enable that path and redirect wandb.log to capture the metrics locally.
        train_cfg = {**cfg, "WANDB_MODE": "capture", "WANDB_ONLINE_REPORT": True}
        wandb_log = wandb.log
        wandb.log = capture
        try:
            if alg == "ippo":
                train_fn = make_train(train_cfg)
            else:
                env = self.simulation.make_env(train=True)
                # Against the blue FSM, wins are determined from surviving units, because approach
                # shaping alters the rewards from which SMAXLogWrapper infers them.
                env = RedWinLogWrapper(env) if isinstance(env, FSMAllySMAX) else SMAXLogWrapper(env)
                train_fn = LEARNING_MODULES[alg].make_train(train_cfg, env)
            output = jax.jit(train_fn)(jax.random.PRNGKey(cfg["SEED"]))
            jax.block_until_ready(output)
        finally:
            wandb.log = wandb_log

        history.sort(key=lambda row: row["env_step"])
        return PARAM_GETTERS[alg](output["runner_state"]), history

    def train_and_save(self, run_dir: Path) -> tuple[dict, float]:
        """Train and save the parameters and per-update metrics in run_dir/train.

        Returns:
            tuple: (trained agent network parameters, final win rate).
        """
        cfg = self.simulation.train_config()
        print(f"Training {cfg['ALG'].upper()} on {cfg['MAP_NAME']} for {cfg['TOTAL_TIMESTEPS']} steps...")
        params, history = self.train()

        params_path = run_dir / run_dirs.WEIGHTS
        save_params(params, params_path)
        print(f"Saved params to {params_path}")

        metrics_path = run_dir / run_dirs.TRAIN_METRICS
        save_metrics(history, metrics_path)
        final_win_rate = history[-1]["win_rate"]
        print(f"Final win_rate: {final_win_rate:.3f}. Saved metrics to {metrics_path}")
        return params, final_win_rate
