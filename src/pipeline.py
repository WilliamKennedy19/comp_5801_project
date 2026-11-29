from blue_team_policy.run_policy import run_policy
from fsm_distillation.fsm_distillation import run_fsm_distillation


def run_pipeline():


    # 1. Train the blue team policy against the SMAX heuristic.
    run_policy()

    # 2. Distill the blue team policy to an FSM.
    run_fsm_distillation()


if __name__ == "__main__": 

    run_pipeline()