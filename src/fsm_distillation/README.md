# Policy distillation: BC and DAgger

`fsm_distillation.py` copies a trained blue-team policy (the **expert**, e.g. VDN on `5m_vs_6m`) into a small feed-forward network (the **student**). The student is the stepping stone towards a finite-state machine: it is much smaller than the expert and has no recurrent memory, which makes it easier to analyse and turn into rules later.

Two methods are available, selected with `METHOD` in `config/fsm_distill/.fsm_env`:

| `METHOD` | What it does | Output | Needs SMAX/JAX? |
|---|---|---|---|
| `bc` | Behaviour cloning on the saved expert demonstrations only | Network | No (PyTorch only) |
| `dagger` | BC first, then DAgger rounds in which the student plays and the expert corrects it | Network | Yes |
| `tree` | The DAgger loop with a **decision tree** as the student (section 7) | If/then rules | Yes |
| `qbn` | A **finite-state machine** extracted from the expert's GRU memory (section 8) | FSM | Only for the final win rate |

`bc` and `dagger` produce networks. `tree` and `qbn` produce interpretable policies.

**Demos must include hidden states** for `qbn`. Demos saved before this change don't have them, so re-save them with `simulation.py` (`TRAIN=False`).

---

## 1. Running it

```bash
cd rl_fsm
source .venv/bin/activate

# 1. Train the expert and save its demonstrations into the run's eval/ (TRAIN=False to only evaluate)
python src/simulation/simulation.py

# 2. Distil
python src/fsm_distillation/fsm_distillation.py
```

**Which run.** Distillation uses the expert run named by `EXPERT_RUN` in `.fsm_env` (e.g. `output/3m/vdn/20261113-122905_baseline`, relative to `src/`). If it's unset, the newest blue run with both weights and demos is used, whatever its map or algorithm. The map and algorithm come from the folder, and the environment and network settings from its `run.json`, so `.sim_env`, `.blue_env` and `.red_env` have no effect on distillation. It reads that run's `eval/demos.npz` and expert weights, and saves each distillation into a new folder of its own, `students/<METHOD>_<YYYYMMDD-HHMMSS>[_<STUDENT_LABEL>]/` (e.g. `students/qbn_20261120-101500_h4_o5/`), so nothing is overwritten:

| File | Method |
|---|---|
| `<METHOD>_<ALG>_<MAP>_metrics.json` | all: the settings used, per-epoch BC / per-round DAgger metrics and final results |
| `<METHOD>_<ALG>_<MAP>.zip` | `bc`, `dagger`: the network student |
| `<METHOD>_<ALG>_<MAP>.pkl`, `_rules.txt` | `tree`: the fitted tree and its rules |
| `<METHOD>_<ALG>_<MAP>_fsm.json`, `_qbn.pt` | `qbn`: the FSM and its QBNs / code books |
| `<METHOD>_ep<i>.json` | replays of the student playing alone (when it plays) |

**Training history.** `_metrics.json` is rewritten after every epoch and round, so a run in progress (or one that crashed) can be followed in the visualizer: Stage 2 → *Training history*, then **Refresh**. Besides `bc` (per BC epoch), `dagger` (per round) and `qbn_dagger` (per QBN DAgger round), it has a `history` list with one row per epoch of the `qbn` phases: `{"phase": "hidden_qbn" | "obs_qbn" | "finetune" | "qbn_dagger_finetune", "epoch", ...metrics}`. `final.status` is `running` until the run finishes.

`STUDENT_LABEL` in `.fsm_env` is optional; set it to tell a sweep apart (e.g. `h4_o5` for `QBN_HIDDEN_LATENT=4`, `QBN_OBS_LATENT=5`). Students saved before these folders existed stay directly in `students/`. Demos saved before run folders existed (no run for that algorithm and map) put their students under `fsm_distillation/results/models/`.

Load a network student with (`ActorCriticPolicy.load` fails under recent PyTorch, whose `torch.load` defaults to `weights_only=True`):

```python
import torch as th
from stable_baselines3.common.policies import ActorCriticPolicy
saved = th.load("src/output/3m/vdn/<run_id>/students/dagger_<time>/dagger_vdn_3m.zip",
                weights_only=False)
policy = ActorCriticPolicy(**saved["data"])
policy.load_state_dict(saved["state_dict"])
```

---

## 2. The data

`simulation.py` (with `EVALUATE=True`) plays the expert against the heuristic red team and saves `<run>/eval/demos.npz`. It has **one row per alive blue unit per step**:

| Key | Shape | Meaning |
|---|---|---|
| `obs` | (N, obs_dim) | What the unit observed. These are the same preprocessed observations the expert saw, so for IQL/VDN/QMIX they include a one-hot agent id. |
| `avail` | (N, n_actions) | Legal-action mask (1 = legal). On `5m_vs_6m` there are 11 actions: 4 moves, stop, and attack each of the 6 enemies. |
| `acts` | (N,) | The expert's action: the **label** the student learns. |
| `episode` | (N,) | Which episode the row came from. |
| `hidden` | (N, hidden_dim) | The expert's GRU state after this step, from which it chose `acts` (512 for VDN). Used by `qbn`. |
| `agent` / `step` | (N,) | Which blue unit, and the time step. Used to rebuild each unit's trajectory for `qbn`. |
| `episode_won` | (episodes,) | Whether the expert won each episode. |
| `feature_names` | (obs_dim,) | Readable name of each observation column, e.g. `enemy2_health`, `ally1_position_x`, `own_weapon_cooldown`, `is_agent_3`. `allyK` is the K-th *other* ally in index order. |
| `action_names` | (n_actions,) | `move_0`–`move_3` (the four diagonal moves), `stop`, `attack_enemy0`… |

Dead units are left out, since their actions are ignored by the environment. Because every unit contributes rows, **one shared student** is learned for all units, just as the expert shares one network.

**Train/validation split.** `VAL_FRACTION` of the **episodes** (not rows) is held out. Consecutive steps of one episode are near-duplicates, so a random row split would validate the student on copies of its training data and overstate how well it generalises.

---

## 3. Behaviour cloning (BC)

BC treats imitation as supervised classification: given an observation, predict the expert's action.

1. A student `ActorCriticPolicy` (stable-baselines3) is built with hidden layers `BC_HIDDEN_SIZES` (e.g. `[128, 128]`). Only its action head is used; the value head is unused.
2. imitation's `bc.BC` trains it for `BC_EPOCHS` passes over the training rows, in batches of `BC_BATCH_SIZE`, with Adam at `BC_LR`. The loss is:

   ```
   loss = −log π(expert action | obs)  −  BC_ENT_WEIGHT · entropy(π)  +  BC_L2_WEIGHT · ½‖weights‖²
   ```

   - The first term makes the expert's action more likely.
   - The entropy bonus stops the student becoming over-confident.
   - The L2 term penalises large weights.

3. After every epoch, agreement with the expert is measured on the held-out episodes (section 5).

The loss is computed over **all** actions, without the legal-action mask. The student therefore has to learn for itself which actions are legal; the mask is only applied when it actually acts (see `masked_accuracy` and `illegal_rate`).

### BC's weakness: compounding errors

BC only ever sees states the **expert** visited. When the student makes a small mistake in play, it drifts into states the expert never reached (a unit too far forward, a different target alive). It has no training data there, so it makes further mistakes, and the errors compound over the episode. A student can agree with the expert on 90% of validation rows and still lose most battles.

---

## 4. DAgger

DAgger (Dataset Aggregation; Ross, Gordon & Bagnell, 2011) fixes this by collecting training data in the states the **student** reaches, labelled with what the **expert** would have done there.

It starts from the BC student, then repeats for `DAGGER_ROUNDS` rounds:

1. **Play.** Run `DAGGER_EPISODES_PER_ROUND` episodes in SMAX. At every step, each unit independently executes:
   - the expert's action, with probability **β**;
   - otherwise, the student's action (its most likely legal action).
2. **Label.** For every alive unit at every step, record the observation together with the **expert's** action. The expert runs every step, even when the student's action is executed, so its GRU memory follows the states actually visited.
3. **Aggregate.** Append the new rows to everything collected so far: the original training demos plus all earlier rounds.
4. **Retrain.** Continue training the same student for `DAGGER_EPOCHS_PER_ROUND` epochs on the aggregated data.

**The β schedule** (imitation's `LinearBetaSchedule`): β = max(0, 1 − round / `DAGGER_BETA_RAMPDOWN`). With `DAGGER_BETA_RAMPDOWN=5`:

| Round | 1 | 2 | 3 | 4 | 5+ |
|---|---|---|---|---|---|
| β (chance the expert acts) | 0.8 | 0.6 | 0.4 | 0.2 | 0.0 |

Early rounds stay close to the expert's behaviour, so episodes don't collapse while the student is still weak. Later rounds are played by the student alone, which is exactly the state distribution it will face at test time. `DAGGER_BETA_RAMPDOWN=0` makes the student act alone from round 1.

At the end, the student plays `DAGGER_EVAL_EPISODES` episodes alone (β = 0) to measure its win rate.

imitation's own `DAggerTrainer` expects a single-agent gymnasium environment. SMAX is a multi-agent JAX environment, so the DAgger loop is written here on top of `Simulation`'s episode runner, reusing imitation's `bc.BC` and `LinearBetaSchedule`.

---

## 5. Metrics

### Printed during BC (once per epoch)

```
epoch  12 | val accuracy 0.842 | masked 0.861 | illegal 0.021
```

All three are measured on the **held-out validation episodes**, i.e. states the expert visited.

| Metric | Definition | How to read it |
|---|---|---|
| `val accuracy` | Fraction of rows where the student's top action (all actions considered) equals the expert's action. | Raw agreement. Plateauing early with a low value suggests the student is too small or the learning rate too low. |
| `masked` (`masked_accuracy`) | Same, but the student picks only among **legal** actions. | **The main BC number.** It is how the student actually behaves in SMAX, where illegal actions are masked. It is always ≥ `val accuracy`. |
| `illegal` (`illegal_rate`) | Fraction of rows where the student's top action (all actions considered) is illegal. | How well the student has learned the action rules by itself (e.g. not attacking an enemy that is dead or out of range). It should fall towards 0. A large gap between `masked` and `val accuracy` means the mask is doing much of the work. |

The training data and validation size are printed once at the start:

```
Training on 180 episodes (21345 rows), validating on 20 (2410 rows)
```

### Printed during DAgger (once per round)

```
round   3 | beta 0.40 | rollout win_rate 0.650 | rows  31820 | val accuracy 0.851 | masked 0.870 | illegal 0.015
```

| Metric | Definition | How to read it |
|---|---|---|
| `beta` | Probability that each unit executes the expert's action this round. | Follows the schedule above. |
| `rollout win_rate` | Fraction of this round's episodes that blue won. | While β > 0 this measures a **mix** of expert and student, not the student. From the round where β = 0 it is the student's own (noisy) win rate. With 20 episodes, one win changes it by 0.05. |
| `rows` | Total aggregated training rows (original demos plus all rounds so far). | Grows by roughly episodes × steps × alive units each round. |
| `val accuracy` / `masked` / `illegal` | As in BC, on the **same fixed validation episodes** from the expert's demos. | They stay comparable across rounds. They measure agreement on **expert** states only, so they may stay flat or even dip slightly while DAgger improves the student on its **own** states. Judge DAgger by win rate, not by these. |

### Final result (DAgger only)

```
Student alone: win_rate 0.700 over 20 episodes
```

| Metric | Definition | How to read it |
|---|---|---|
| `win_rate` | Fraction of `DAGGER_EVAL_EPISODES` episodes won by the student alone (β = 0) against the heuristic red team. | **The headline result.** Compare it with the expert's win rate in `<run>/eval/summary.json`. With 20 episodes the uncertainty is large (about ±0.1 at 70%), so use more episodes for reported numbers. |

`METHOD=bc` does not play any episodes, so it reports only the agreement metrics. To get a BC student's win rate, run DAgger with `DAGGER_ROUNDS=0` (the final evaluation then plays the BC student alone), or play the saved student in SMAX.

### What limits agreement

- **No memory.** The expert has a GRU and remembers earlier steps; the student sees only the current observation. Where the expert acted on information that is no longer in the observation, the student cannot match it. This places a ceiling on accuracy below 100%.
- **Near-ties.** Q-learning experts often value several actions almost equally (e.g. two moves), so "disagreements" can be harmless. Win rate shows whether they matter.

---

## 6. Settings (`config/fsm_distill/.fsm_env`)

| Setting | Current | Default | Meaning |
|---|---|---|---|
| `EXPERT_RUN` | `output/3m/vdn/20261113-122905_baseline` | unset | The expert's run folder, relative to `src/` (`src/output/...` and absolute paths also work). Its demos, weights and `run.json` are used, and students are saved in its `students/`. Unset = the newest blue run with weights and demos. |
| `BC_HIDDEN_SIZES` | [128, 128] | [64, 64] | Student hidden layers. Bigger fits the expert more closely but is harder to turn into an FSM. |
| `BC_EPOCHS` | 300 | 100 | Passes over the demos in the initial BC phase. |
| `BC_BATCH_SIZE` | 512 | 256 | Rows per gradient step. |
| `BC_LR` | 0.001 | 0.0003 | Adam learning rate. |
| `BC_ENT_WEIGHT` | 0.001 | 0.001 | Entropy bonus; higher keeps the student less certain. |
| `BC_L2_WEIGHT` | 0.0 | 0.0 | Weight penalty. |
| `VAL_FRACTION` | 0.1 | 0.1 | Fraction of episodes held out for validation. |
| `SEED` | 0 | 0 | Split, initialisation and DAgger episode seeds. |
| `METHOD` | dagger | bc | `bc`, `dagger`, `tree` or `qbn`. |
| `DAGGER_ROUNDS` | 10 | 10 | Rounds of play → label → aggregate → retrain. |
| `DAGGER_EPISODES_PER_ROUND` | 20 | 20 | Episodes played per round. |
| `DAGGER_EPOCHS_PER_ROUND` | 20 | 20 | Training epochs on the aggregated data after each round. |
| `DAGGER_BETA_RAMPDOWN` | 5 | 5 | Rounds over which β falls to 0; 0 = student only from the start. |
| `DAGGER_EVAL_EPISODES` | 20 | 20 | Episodes for the final student-only win rate. |
| `TREE_MAX_DEPTH` | 8 | 8 | `tree`: maximum depth (comment out for unlimited). |
| `TREE_MIN_SAMPLES_LEAF` | 20 | 20 | `tree`: minimum rows per leaf. |
| `QBN_HIDDEN_LATENT` | 8 | 8 | `qbn`: ternary units encoding the hidden state (limits the number of FSM states to 3^units). |
| `QBN_OBS_LATENT` | 8 | 8 | `qbn`: ternary units encoding the observation (limits the input symbols). |
| `QBN_WIDTH` | 256 | 256 | `qbn`: QBN layer width. |
| `QBN_EPOCHS` / `QBN_BATCH_SIZE` / `QBN_LR` | 30 / 512 / 0.001 | same | `qbn`: QBN training. |
| `QBN_ACTION_WEIGHT` | 0.1 | 0.0 | `qbn`: weight of the hidden QBN's action loss (see section 8); 0 = reconstruction only. |
| `QBN_Q_TEMPERATURE` | 0.3 | 0.0 | `qbn`: Q-weighted action loss for the action head and MMN fine-tuning (see below); 0 = plain cross-entropy. Needs an IQL/VDN/QMIX expert. |
| `QBN_MMN` | True | True | `qbn`: build the FSM from a Moore machine network (section 8.1); False = the table method. |
| `QBN_FINETUNE_EPOCHS` / `QBN_FINETUNE_BATCH_SIZE` / `QBN_FINETUNE_LR` | 20 / 128 / 0.0001 | same | `qbn` with `QBN_MMN`: fine-tuning (batch = trajectories); 0 epochs = skip. |
| `QBN_MAX_GRAD_NORM` | 1.0 | 1.0 | `qbn`: gradient clipping for MMN fine-tuning; 0 = off. Non-finite steps are always skipped. |
| `QBN_DAGGER_LR` | 0.0001 | unset | `qbn`: QBN DAgger learning rate (unset = `QBN_FINETUNE_LR`), with one optimiser kept across rounds. |
| `QBN_DAGGER_ROUNDS` / `_EPISODES_PER_ROUND` / `_EPOCHS_PER_ROUND` / `_BETA_RAMPDOWN` / `_EVAL_EPISODES` | 0 / 20 / 5 / 3 / 10 | same | `qbn` with `QBN_MMN`: DAgger for the MMN (section 8.2); 0 rounds = off. |
| `QBN_MINIMISE` | True | True | `qbn`: merge equivalent states. |
| `FSM_EVAL_EPISODES` | 20 | 20 | `qbn`: episodes the FSM plays alone (0 = skip). |

**Tuning tips**
- `masked` keeps rising when BC finishes: more `BC_EPOCHS`, or a larger `BC_LR`.
- Training agreement is high but validation is low (overfitting): more demonstration episodes (`EPISODES` in `.sim_env`), a smaller student, or some `BC_L2_WEIGHT`.
- Student-alone win rate is far below the expert's: more `DAGGER_ROUNDS` or `DAGGER_EPISODES_PER_ROUND`.
- Before reporting a number, raise `DAGGER_EVAL_EPISODES` to 100 or more.

---

## 7. Decision-tree student (`METHOD=tree`)

`tree_policy.py`. This is VIPER-style distillation (Bastani, Pu & Solar-Lezama, 2018): the DAgger loop from section 4, with a scikit-learn `DecisionTreeClassifier` as the student in place of the network.

1. Fit a tree to the training demos.
2. Run the DAgger rounds. Trees can't be trained incrementally, so each round **refits from scratch** on all the aggregated rows.
3. When acting, a unit takes the legal action with the highest frequency in its leaf.

**What you get:** `<run>/students/tree_<time>/tree_<ALG>_<MAP>_rules.txt`, a readable set of rules such as:

```
|--- ally1_health <= 0.90
|   |--- enemy3_weapon_cooldown <= 0.17
|   |   |--- enemy5_position_y >  -0.52
|   |   |   |--- class: attack_enemy5
```

The fitted tree itself is saved as `tree_<ALG>_<MAP>.pkl`. Positions are relative to the observing unit and divided by its sight range.

**Limits.**
- **No memory.** A tree has no memory, so as an FSM it is a single-state machine. Its value is readable rules, not states.
- **No Q-weighting.** VIPER also weights each row by how much a wrong action would cost (the Q-value gap); that isn't implemented here.

**Metrics** are the same as for DAgger (section 5), plus `depth` and `leaves` printed each round. More leaves means a more accurate but less readable tree; `TREE_MAX_DEPTH` and `TREE_MIN_SAMPLES_LEAF` control the trade-off.

---

## 8. FSM from the expert's memory (`METHOD=qbn`)

For a full walkthrough of the implementation (QBN architecture, losses, the MMN, minimisation, output files and results), see [QBN_README.md](QBN_README.md).

`qbn_fsm.py`, following Koul, Greydanus & Fern (2019), *Learning Finite State Representations of Recurrent Policy Networks*. The VDN expert's memory is a 512-number GRU state, so it has effectively infinitely many states. This method compresses that memory into a finite set of states.

1. **Quantised bottleneck networks (QBNs).** These are two autoencoders whose bottleneck units can only output −1, 0 or +1:
   - one reconstructs the expert's hidden state (`QBN_HIDDEN_LATENT` units);
   - the other reconstructs the observation (`QBN_OBS_LATENT` units).

   Each hidden state and each observation becomes a short code such as `+0-0++0-`.

   **Action loss (`QBN_ACTION_WEIGHT`).** Reconstruction alone keeps what the hidden state *looks like*, not what the expert *decides*: small reconstruction errors still flip the expert's choice when its Q-values are close, which capped teacher-forced accuracy near 0.66. With a weight above 0, a small head also learns to predict the expert's (legal) action from the hidden code, adding `QBN_ACTION_WEIGHT × cross-entropy` to the loss. Memories that lead to different actions then get different codes, and ones that lead to the same action are pushed together. The head is only a training aid and is not part of the FSM; its validation accuracy is reported as `hidden_code_action_accuracy`.

   **Q-weighted loss (`QBN_Q_TEMPERATURE`).** Cross-entropy to the expert's action treats every wrong action as equally wrong: picking a near-tied enemy costs as much as walking away from the fight. With a temperature above 0, the target is instead the expert's own Q-values over the legal actions, `softmax(Q / temperature)`, in the spirit of policy distillation (Rusu et al. 2016) and VIPER's Q-weighting. Near-tied actions share the target, so choosing either is cheap, while an action far below the best gets almost none. This frees the codes (and the FSM's states) from separating situations that only differ by harmless ties.
   - Q-values come from a **frozen copy of the original expert** (PyTorch port, taken before any fine-tuning), replayed along each trajectory's observations, including the DAgger games.
   - They are divided by the **typical Q gap**: the median difference between the best and second-best legal action over the training rows, printed at the start and saved as `q_scale`. The temperature is therefore unitless: at 0.3 a typical runner-up gets about e^−3.3 ≈ 4% of the best action's weight, a near-tie about half. Towards 0 it approaches plain cross-entropy; around 1 and above the targets get soft enough that the student may stop copying clear choices.
   - It applies to the action head (when `QBN_ACTION_WEIGHT > 0`) and to MMN fine-tuning and its DAgger rounds. The obs QBN is unaffected.
   - With a temperature above 0, `train CE` includes the entropy of the soft targets, so it no longer falls towards 0. Compare runs by accuracy, Q regret and win rate rather than by CE.
   - **Q regret** is reported alongside accuracy: the expert's best legal Q-value minus its Q-value of the action chosen, averaged over rows, in typical Q gaps. 0 means every choice is one the expert rates as highly as its own; unlike accuracy, harmless near-ties barely count. Reported as `val Q regret` (`hidden_code_q_regret` for the head, `mmn_q_regret_before_finetune` / `mmn_q_regret` for the MMN, `on_policy_q_regret` per DAgger round).
2. **States and symbols.** Every distinct hidden-state code is an **FSM state**, and every distinct observation code is an **input symbol**. An extra start state represents the expert's initial all-zero memory.
3. **Transitions.** Walk each unit's trajectory through the training episodes and record `(state at t−1, symbol at t) → state at t`. When the same pair leads to different states, the most frequent one is kept.
4. **Actions.** Each state records how often the expert took each action in it. This is a Moore machine: the action depends on the state only. When acting, a unit takes the state's most frequent **legal** action.
5. **Minimisation.** States with the same main action and equivalent transitions are merged (partition refinement). The merged machine behaves the same on the observed data.

**Playing.** Each step, the FSM encodes the observation into a symbol, follows the transition, and acts. If a `(state, symbol)` pair was never seen in training, it follows the transition of the most similar known symbol from that state, or stays put if the state has none. Each such step counts as a **fallback**.

**Output** (`<run>/students/qbn_<time>/qbn_<ALG>_<MAP>_…`):
- `_fsm.json`: start state, the states with their action counts, the observation symbols, every transition with how often it was seen, and the metrics.
- `_qbn.pt`: the two QBNs and the code books, needed to turn new observations into symbols.

The most visited states are also printed, e.g.:

```
  state   26 | visits     78 | move_0 63%, stop 26%, move_3 8%
```

### Metrics (`qbn`)

| Metric | Definition | How to read it |
|---|---|---|
| `hidden QBN … val MSE` / `obs QBN … val MSE` | Reconstruction error of each QBN on held-out episodes. | How much information the codes keep. If it's high, add latent units or epochs. |
| `val action acc` (`hidden_code_action_accuracy`) | With `QBN_ACTION_WEIGHT > 0`: how often the training head, reading only the hidden code, picks the expert's action on held-out rows. | How much of the expert's decision the code keeps. `teacher-forced accuracy` should approach it. |
| `states A -> B` | Distinct hidden codes (plus the start state), and the count after minimisation. | The FSM's size. Fewer states are easier to read. |
| `obs symbols` | Distinct observation codes. | The input alphabet. Many symbols mean many sparse transitions. |
| `transitions` | Distinct `(state, symbol) → state` entries. | The size of the transition table. |
| `determinism` | Fraction of observed transitions that agree with the kept (most frequent) one. | 1.0 means the quantised memory is fully predictable from the codes. A low value means quantisation is losing information the expert used. |
| `teacher-forced accuracy` | On held-out episodes, with the state taken from the **expert's actual** hidden state: how often the state's action equals the expert's. | Tests the state → action rule alone. It is the upper bound for the FSM. |
| `closed-loop accuracy` | On the same episodes, the FSM tracks its **own** state from the observations alone: how often its action equals the expert's. | Tests the FSM as a standalone policy, on expert states. The gap to teacher-forced accuracy is the cost of the transition table. |
| `fallback` | Fraction of closed-loop steps whose `(state, symbol)` pair was never seen in training. | High values mean the training data doesn't cover the table. Add demonstration episodes, or reduce `QBN_OBS_LATENT`. |
| `unseen states` / `unseen obs` | Fraction of held-out rows whose hidden / observation code never appeared in training (mapped to the nearest known code). | Generalisation of the codes. |
| `FSM alone: win_rate` | The FSM plays `FSM_EVAL_EPISODES` episodes in SMAX by itself. | **The headline result**, comparable with the expert's win rate. The online fallback rate is also printed. |

**Tuning.** The trade-off is between faithfulness and size:
- Accuracy is too low: increase `QBN_HIDDEN_LATENT` / `QBN_OBS_LATENT` or `QBN_EPOCHS`.
- Too many states or a high fallback rate: decrease the latent sizes, or record **more demonstration episodes**. This matters most, because sparse data leaves most table entries unseen.

A 12-episode smoke test produced 71 states, 90 symbols, a 0.38 fallback rate and 0 wins. That is expected with so little data. Use 200 or more episodes for real runs.

### 8.1 Moore machine network (`QBN_MMN=True`, the default)

`mmn.py`. The table method above quantises the expert's hidden states *as it played*. Its memory evolves continuously, so the same `(state code, symbol)` can lead to different next codes (determinism around 0.7), and more than half of the pairs met at play time were never seen. With 4,000 episodes it plateaued at about 0.5 closed-loop accuracy and a win rate near 0.

The MMN follows the paper more closely: the QBNs are **inserted into the expert's GRU**, so its memory really is discrete:

```
state code --decode--> h       obs --obs QBN--> o
h' = GRU(h, embed(o))          next state code = encode(h')
action = best legal action under the expert's Q head on decode(next state code)
```

Each step depends on the observation only through its symbol and on the past only through the state code, so the transition is a **fixed function** of `(state, symbol)`: determinism is 1.0 by construction.

1. **Port the expert.** The VDN/IQL/QMIX agent (Dense → ReLU → GRU → Dense) is copied from `train/weights.safetensors` into PyTorch. As a check, it replays the validation demos and must reproduce at least 95% of the recorded actions (≈ 0.999 with greedy demos). Demos recorded with `GREEDY=False` fail this check, because their actions include exploration.
2. **Train the QBNs** as before (including `QBN_ACTION_WEIGHT`).
3. **Insert and fine-tune.** The MMN's accuracy is printed before fine-tuning. Then the whole MMN (QBNs and expert weights) is trained for `QBN_FINETUNE_EPOCHS` to reproduce the expert's actions along its trajectories, through the straight-through quantisers, so it learns to work with its quantised memory.
4. **Extract.** The MMN is run over the training trajectories, and every state, symbol and transition it visits is recorded. Each state's output is its **action ranking** by Q-value: it takes the first legal action.
5. **Minimise.** States with the same action ranking and equivalent transitions are merged.

**Playing.** The FSM follows its table. If a `(state, symbol)` pair isn't in the table, the MMN computes the transition. This is the same finite machine (codes are finite), just not listed, so there is no guessed fallback. These steps are counted as **table misses**.

**Extra metrics** (`qbn` with `QBN_MMN`):

| Metric | Meaning |
|---|---|
| `PyTorch expert reproduces …` | Port check (step 1). |
| `mmn_accuracy_before_finetune` / `val MMN accuracy` | How often the MMN, tracking its own discrete memory, picks the expert's action on validation trajectories, before and during fine-tuning. |
| `closed-loop accuracy` | The extracted FSM on the validation trajectories. It equals the MMN's accuracy, because misses are computed exactly. |
| `table_miss_rate` / `online_table_miss_rate` | Fraction of steps (offline / when playing SMAX) whose transition wasn't in the extracted table. The listed FSM alone covers `1 − miss rate` of the steps. |
| `teacher-forced accuracy` | State = the encoded hidden state of the *original* expert. After fine-tuning the GRU has changed, so this can fall below closed-loop accuracy. Treat it as a reference only. |

`_fsm.json` additionally lists each state's `action_ranking`. `_qbn.pt` holds the fine-tuned MMN (`"mmn"`: expert plus both QBNs) with the code books.

### 8.2 DAgger for the MMN (`QBN_DAGGER_ROUNDS > 0`, off by default)

The MMN is fine-tuned only on the expert's own games. Playing alone, one wrong move takes it into situations the expert never showed it, and mistakes compound. That is why ~70% per-step accuracy gives only ~60% wins. This applies DAgger (Ross, Gordon & Bagnell 2011; section 4) with the **MMN as the student**, after the normal fine-tuning:

1. **Play** `QBN_DAGGER_EPISODES_PER_ROUND` games. Each unit follows the expert with probability β, which falls from 1 to 0 over `QBN_DAGGER_BETA_RAMPDOWN` rounds, and the MMN otherwise.
2. **Label** every step with the expert's action. The expert runs alongside, its memory following the real game.
3. **Aggregate** the games, as whole per-unit trajectories since the MMN has memory, with the demos and all earlier rounds.
4. **Fine-tune** the MMN on everything for `QBN_DAGGER_EPOCHS_PER_ROUND` epochs, using the `QBN_FINETUNE_*` batch size and learning rate.

The FSM is then extracted from the demos **plus** the DAgger games, so its table also covers situations the FSM reaches through its own mistakes. The latents still cap its size. The discovery curve counts the DAgger games after the demo episodes.

**Per-round metrics** are printed, saved under `qbn_dagger` in `_metrics.json`, and shown in the visualizer's "QBN DAgger" chart (Stage 2):

| Metric | Meaning |
|---|---|
| `alone_win_rate` | The MMN playing fully alone after the round, on the same `QBN_DAGGER_EVAL_EPISODES` games every round. Round 0 = before DAgger. The headline curve. With `QBN_DAGGER_KEEP_BEST=True` the FSM is extracted from the round where it is highest (`final.qbn_dagger_best_round`), not from the last round. |
| `on_policy_accuracy` | Agreement with the expert on *this round's* games, measured **before** training on them. Whether the MMN acts like the expert where it now goes: the core DAgger signal. |
| `val_mmn_accuracy` | Accuracy on the held-out expert demos after fine-tuning. It should hold steady; a drop means forgetting. |
| `rollout_win_rate` | Win rate of the mixed expert/MMN games collected (β > 0 means partly expert play). |
| `states_visited` / `symbols_visited` | Distinct state codes / observation symbols in the round's games, to show whether the machine grows. |
| `train_ce`, `rows`, `new_rows`, `beta` | Final loss of the round's fine-tuning, training rows so far, rows added, and β. |

**Data balance.** One game gives roughly 40–60 labelled rows, while the demos have about 140,000. With 20 games per round, each round adds under 1% to the training set, so the DAgger data barely affects the loss. Use **100+ episodes per round** (and several rounds) for it to matter.
