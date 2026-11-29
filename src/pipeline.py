"""The whole pipeline in one command (from rl_fsm/):

    python src/pipeline.py

1. simulation.py: train the blue team's policy and/or evaluate it (saving the demos), as TRAIN and
   EVALUATE in .sim_env say.
2. fsm_distillation.py: distil the expert into the student chosen by METHOD in .fsm_env. With
   RUN_ID unset, that is the newest run with weights, i.e. the one step 1 just trained.
"""

from simulation.simulation import Simulation
from fsm_distillation.fsm_distillation import run_fsm_distillation


def run_pipeline():
    Simulation().run()
    run_fsm_distillation()


if __name__ == "__main__":
    run_pipeline()
