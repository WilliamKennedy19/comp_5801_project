from pathlib import Path

import jax
import wandb
from baselines.IPPO.ippo_rnn_smax import make_train
from jaxmarl.wrappers.baselines import SMAXLogWrapper, save_params

import run_dirs
from simulation.fsm_ally_env import FSMAllySMAX, RedWinLogWrapper
from simulation.utils import LEARNING_MODULES, PARAM_GETTERS, log_metrics, save_metrics


class Trainer:
    """Trains the learning team's policy (simulation.learner: blue, or red with TRAIN_TEAM=red_team)
    with the algorithm in its configuration.

    The JaxMARL trainers build and jit their own training loop, so this only needs the
    simulation for its environment, seed and settings (simulation.make_env(),
    simulation.train_config()) and for which algorithm to run (simulation.learner.model_config.ALG).
    """

    def __init__(self, simulation):
        self.simulation = simulation

    def train(self) -> tuple[dict, list[dict]]:
        """Train the learner with its ALG against the other team (the heuristic red team, or the blue
        FSM), printing win_rate per update.

        win_rate is IPPO's training win rate, or for the Q-learning algorithms their greedy test win
        rate (refreshed every TEST_INTERVAL); train_win_rate is the win rate while exploring.

        Returns:
            tuple: (trained agent network params, list of per-update metrics).
        """
        alg = self.simulation.learner.model_config.ALG
        cfg = self.simulation.train_config()
        history = []

        def capture(metrics: dict, **kwargs):  # PQN-VDN also passes step=
            log_metrics(history, metrics)

        # Every trainer sends its per-update metrics to wandb.log from inside the jitted loop (the
        # Q-learning ones only when WANDB_MODE isn't "disabled" or WANDB_ONLINE_REPORT is set);
        # enable that path and capture the metrics here instead
        train_cfg = {**cfg, "WANDB_MODE": "capture", "WANDB_ONLINE_REPORT": True}
        wandb_log = wandb.log
        wandb.log = capture
        try:
            if alg == "ippo":
                train_fn = make_train(train_cfg)
            else:
                env = self.simulation.make_env(train=True)
                # Against the blue FSM, wins come from the units left alive, since approach
                # shaping changes the rewards SMAXLogWrapper would infer them from
                env = RedWinLogWrapper(env) if isinstance(env, FSMAllySMAX) else SMAXLogWrapper(env)
                train_fn = LEARNING_MODULES[alg].make_train(train_cfg, env)
            output = jax.jit(train_fn)(jax.random.PRNGKey(cfg["SEED"]))
            jax.block_until_ready(output)
        finally:
            wandb.log = wandb_log

        history.sort(key=lambda row: row["env_step"])
        return PARAM_GETTERS[alg](output["runner_state"]), history

    def train_and_save(self, run_dir: Path) -> tuple[dict, float]:
        """Train, saving the params and per-update metrics in run_dir/train.

        Returns:
            tuple: (trained agent network params, final win rate).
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
