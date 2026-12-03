"""Run the full pipeline (from rl_fsm/):

    python src/pipeline.py

1. simulation.py trains and/or evaluates the blue team (saving demonstrations), according to TRAIN
   and EVALUATE in .sim_env.
2. fsm_distillation.py distils that run into the student selected by METHOD in .fsm_env. The run
   is passed directly, so EXPERT_RUN is ignored.

With TRAIN_TEAM=red_team there is no blue teacher to distil, and only step 1 runs.
"""

from simulation.simulation import Simulation
from fsm_distillation.fsm_distillation import run_fsm_distillation


def run_pipeline():
    sim = Simulation()
    run_dir = sim.run()
    if sim.red_training:
        print("TRAIN_TEAM=red_team: no blue expert to distil, skipping distillation.")
        return
    if run_dir is None:
        print("TRAIN and EVALUATE are both off, so there is no run to distil. Run "
              "fsm_distillation.py on its own (EXPERT_RUN in .fsm_env) instead.")
        return
    run_fsm_distillation(expert_run=run_dir)


if __name__ == "__main__":
    run_pipeline()
