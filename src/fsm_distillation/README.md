# Policy distillation

`fsm_distillation.py` distils a trained blue-team policy (the **teacher**, e.g. VDN on `5m_vs_6m`) into a smaller, more interpretable **student**. Four methods are available, selected with `METHOD` in `config/fsm_distill/.fsm_env`:

| `METHOD` | Description | Output | Requires SMAX/JAX |
|---|---|---|---|
| `bc` | Behaviour cloning on the saved teacher demonstrations | Network | Only for the final win rate (`BC_EVAL_EPISODES`) |
| `dagger` | BC followed by DAgger rounds in which the student plays and the teacher corrects it | Network | Yes |
| `tree` | The DAgger loop with a **decision tree** as the student (section 7) | If/then rules | Yes |
| `qbn` | **Finite-state machine** extracted from the teacher's GRU memory (section 8) | FSM | For the final win rate and QBN DAgger |

`bc` and `dagger` produce networks; `tree` and `qbn` produce interpretable policies. `qbn` requires demonstrations that include hidden states; older demonstrations without them must be re-saved with `simulation.py` (`TRAIN=False`).

---

## 1. Usage

```bash
cd rl_fsm
source .venv/bin/activate

# 1. Train the teacher and save its demonstrations in the run's eval/ folder (TRAIN=False to evaluate only)
python src/simulation/simulation.py

# 2. Distil
python src/fsm_distillation/fsm_distillation.py
```

**Teacher selection.** Distillation uses the run in `EXPERT_RUN` (`.fsm_env`), e.g. `output/3m/blue/vdn/2026-11-13_122905`, relative to `src/`. If it is unset, the newest blue run with weights and demonstrations is used, regardless of map or algorithm. The map and algorithm are read from the folder, and the environment and network settings from its `run.json`; `.sim_env`, `.blue_env` and `.red_env` do not affect distillation. The run's `eval/demos.npz` and weights are read, and each distillation is saved to a new folder, `students/<kind>/<YYYY-MM-DD_HHMMSS>[_<STUDENT_LABEL>]/`. The kind is derived from the settings: `qbn-h<QBN_HIDDEN_LATENT>o<QBN_OBS_LATENT>`, `tree-d<TREE_MAX_DEPTH>`, `bc` or `dagger` (e.g. `students/qbn-h4o5/2026-11-20_101500/`). `STUDENT_LABEL` is optional and should only add information not given by the kind (e.g. `lowlr`).

| File | Method |
|---|---|
| `<METHOD>_<ALG>_<MAP>_metrics.json` | all: settings, per-epoch BC and per-round DAgger metrics, final results |
| `<METHOD>_<ALG>_<MAP>.zip` | `bc`, `dagger`: the network student |
| `<METHOD>_<ALG>_<MAP>.pkl`, `_rules.txt` | `tree`: the fitted tree and its rules |
| `<METHOD>_<ALG>_<MAP>_fsm.json`, `_qbn.pt` | `qbn`: the FSM and its QBNs and code books |
| `<METHOD>_ep<i>.json` | replays of the student playing alone |

**Training history.** `_metrics.json` is rewritten after every epoch and round, so runs in progress or interrupted runs can be followed in the viewer (Distillation tab → *Training history* → **Refresh**). In addition to `bc` (per BC epoch), `dagger` (per round) and `qbn_dagger` (per QBN DAgger round), it contains a `history` list with one row per epoch of the `qbn` phases: `{"phase": "hidden_qbn" | "obs_qbn" | "finetune" | "qbn_dagger_finetune", "epoch", ...metrics}`. `final.status` is `running` until the run completes.

Students saved before per-student folders existed remain directly in `students/`. Students of demonstrations saved before run folders existed are stored in `fsm_distillation/results/models/`.

A network student can be loaded as follows (`ActorCriticPolicy.load` fails with recent PyTorch, whose `torch.load` defaults to `weights_only=True`):

```python
import torch as th
from stable_baselines3.common.policies import ActorCriticPolicy
saved = th.load("src/output/3m/blue/vdn/<run>/students/dagger/<time>/dagger_vdn_3m.zip",
                weights_only=False)
policy = ActorCriticPolicy(**saved["data"])
policy.load_state_dict(saved["state_dict"])
```

---

## 2. Data

`simulation.py` (with `EVALUATE=True`) plays the teacher against the heuristic red team and saves `<run>/eval/demos.npz`, with **one row per surviving blue unit per step**:

| Key | Shape | Meaning |
|---|---|---|
| `obs` | (N, obs_dim) | The unit's observation, preprocessed as for the teacher (for IQL/VDN/QMIX, with a one-hot agent ID). |
| `avail` | (N, n_actions) | Legal-action mask (1 = legal). On `5m_vs_6m` there are 11 actions: 4 moves, stop, and an attack on each of the 6 enemies. |
| `acts` | (N,) | The teacher's action: the **label** the student learns. |
| `episode` | (N,) | Episode index of the row. |
| `hidden` | (N, hidden_dim) | The teacher's GRU state after the step, from which it selected `acts` (512 for VDN). Used by `qbn`. |
| `agent` / `step` | (N,) | Blue unit index and time step, used to reconstruct each unit's trajectory for `qbn`. |
| `episode_won` | (episodes,) | Whether the teacher won each episode. |
| `feature_names` | (obs_dim,) | Name of each observation column, e.g. `enemy2_health`, `ally1_position_x`, `own_weapon_cooldown`, `is_agent_3`. `allyK` is the K-th *other* ally in index order. |
| `action_names` | (n_actions,) | `move_0`–`move_3`, `stop`, `attack_enemy0`, ... |

Dead units are excluded, since the environment ignores their actions. Because every unit contributes rows, **one shared student** is learned for all units, as the teacher shares one network.

**Train/validation split.** `VAL_FRACTION` of the **episodes** (not rows) is held out. Consecutive steps of an episode are near-duplicates, so a random row split would validate the student on copies of its training data and overstate generalisation.

---

## 3. Behaviour cloning (BC)

BC treats imitation as supervised classification: given an observation, predict the teacher's action.

1. A student `ActorCriticPolicy` (stable-baselines3) is built with hidden layers `BC_HIDDEN_SIZES` (e.g. `[128, 128]`). Only its action head is used.
2. imitation's `bc.BC` trains it for `BC_EPOCHS` passes over the training rows, in batches of `BC_BATCH_SIZE`, with Adam at `BC_LR`. The loss is:

   ```
   loss = −log π(teacher action | obs)  −  BC_ENT_WEIGHT · entropy(π)  +  BC_L2_WEIGHT · ½‖weights‖²
   ```

   The first term increases the probability of the teacher's action, the entropy bonus prevents over-confidence, and the L2 term penalises large weights.
3. After every epoch, agreement with the teacher is measured on the held-out episodes (section 5).

The loss is computed over **all** actions, without the legal-action mask, so the student must learn which actions are legal; the mask is applied only when it acts (see `masked_accuracy` and `illegal_rate`).

### Limitation: compounding errors

BC only sees states visited by the **teacher**. When the student makes a small mistake in play, it moves into states the teacher never reached (e.g. a unit too far forward, or a different target alive). Without training data for those states it makes further mistakes, and errors compound over the episode. A student can agree with the teacher on 90% of validation rows and still lose most battles.

---

## 4. DAgger

DAgger (Dataset Aggregation; Ross, Gordon & Bagnell, 2011) addresses this by collecting training data in the states the **student** reaches, labelled with the **teacher's** actions.

Starting from the BC student, it repeats for `DAGGER_ROUNDS` rounds:

1. **Play.** Run `DAGGER_EPISODES_PER_ROUND` episodes. At every step, each unit independently executes the teacher's action with probability **β**, and otherwise the student's most likely legal action.
2. **Label.** For every surviving unit at every step, record the observation with the **teacher's** action. The teacher runs every step, even when the student's action is executed, so that its GRU memory follows the visited states.
3. **Aggregate.** Append the new rows to all data collected so far (the original demonstrations and all earlier rounds).
4. **Retrain.** Continue training the student for `DAGGER_EPOCHS_PER_ROUND` epochs on the aggregated data.

**β schedule** (imitation's `LinearBetaSchedule`): β = max(0, 1 − round / `DAGGER_BETA_RAMPDOWN`). With `DAGGER_BETA_RAMPDOWN=5`:

| Round | 1 | 2 | 3 | 4 | 5+ |
|---|---|---|---|---|---|
| β (probability the teacher acts) | 0.8 | 0.6 | 0.4 | 0.2 | 0.0 |

Early rounds remain close to the teacher's behaviour, so episodes do not collapse while the student is weak; later rounds are played by the student alone, matching the state distribution at test time. `DAGGER_BETA_RAMPDOWN=0` makes the student act alone from round 1.

Finally, the student plays `DAGGER_EVAL_EPISODES` episodes alone (β = 0) to measure its win rate.

imitation's `DAggerTrainer` requires a single-agent gymnasium environment. SMAX is a multi-agent JAX environment, so the DAgger loop is implemented on top of the simulation's episode runner, reusing imitation's `bc.BC` and `LinearBetaSchedule`.

---

## 5. Metrics

### During BC (per epoch)

```
epoch  12 | val accuracy 0.842 | masked 0.861 | illegal 0.021
```

All three are measured on the **held-out validation episodes**, i.e. on states visited by the teacher.

| Metric | Definition | Interpretation |
|---|---|---|
| `val accuracy` | Fraction of rows on which the student's top action (over all actions) equals the teacher's. | Raw agreement. An early plateau at a low value suggests the student is too small or the learning rate too low. |
| `masked` (`masked_accuracy`) | As above, with the student choosing only among **legal** actions. | **The main BC metric**: it reflects the student's behaviour in SMAX, where illegal actions are masked. Always ≥ `val accuracy`. |
| `illegal` (`illegal_rate`) | Fraction of rows on which the student's top action (over all actions) is illegal. | How well the student has learned the action rules (e.g. not attacking a dead or out-of-range enemy). It should approach 0. A large gap between `masked` and `val accuracy` means the mask does much of the work. |

The data sizes are printed at the start:

```
Training on 180 episodes (21345 rows), validating on 20 (2410 rows)
```

### During DAgger (per round)

```
round   3 | beta 0.40 | rollout win_rate 0.650 | rows  31820 | val accuracy 0.851 | masked 0.870 | illegal 0.015
```

| Metric | Definition | Interpretation |
|---|---|---|
| `beta` | Probability that each unit executes the teacher's action in this round. | Follows the schedule above. |
| `rollout win_rate` | Fraction of the round's episodes won by blue. | While β > 0 it measures a **mixture** of teacher and student. Once β = 0 it is the student's own (noisy) win rate; with 20 episodes, one win changes it by 0.05. |
| `rows` | Total aggregated training rows. | Grows by roughly episodes × steps × surviving units per round. |
| `val accuracy` / `masked` / `illegal` | As in BC, on the **same fixed validation episodes**. | Comparable across rounds, but they measure agreement on **teacher** states only and may remain flat while DAgger improves the student on its **own** states. Assess DAgger by win rate. |

### Final result

```
Student alone: win_rate 0.700 over 20 episodes
```

| Metric | Definition | Interpretation |
|---|---|---|
| `win_rate` | Fraction of episodes won by the student alone (β = 0) against the heuristic red team. | **The main result**, to be compared with the teacher's win rate in `<run>/eval/summary.json`. With 20 episodes the uncertainty is large (about ±0.1 at 70%); use more episodes for reported results. |

`METHOD=bc` plays `BC_EVAL_EPISODES` solo episodes after training (0 skips this and keeps BC fully offline).

### Factors limiting agreement

- **No memory.** The teacher's GRU retains information from earlier steps, while the student sees only the current observation. Where the teacher acted on information no longer present in the observation, the student cannot match it, which bounds accuracy below 100%.
- **Near-ties.** Q-learning teachers often value several actions almost equally (e.g. two moves), so some disagreements are harmless. The win rate shows whether they matter.

---

## 6. Settings (`config/fsm_distill/.fsm_env`)

Current values are set and commented in `.fsm_env`; the defaults below are those of the settings class.

| Setting | Default | Meaning |
|---|---|---|
| `EXPERT_RUN` | unset | The teacher's run folder (`output/<MAP>/blue/<ALG>/<run>`), relative to `src/` (`src/output/...` and absolute paths are also accepted). Its demonstrations, weights and `run.json` are used, and students are saved in its `students/`. Unset: the newest blue run with weights and demonstrations. |
| `BC_HIDDEN_SIZES` | [64, 64] | Student hidden layers. Larger networks imitate more closely but are harder to convert to an FSM. |
| `BC_EPOCHS` | 100 | Passes over the demonstrations in the initial BC phase. |
| `BC_BATCH_SIZE` | 256 | Rows per gradient step. |
| `BC_LR` | 0.0003 | Adam learning rate. |
| `BC_ENT_WEIGHT` | 0.001 | Entropy bonus; higher values keep the student less certain. |
| `BC_L2_WEIGHT` | 0.0 | Weight penalty. |
| `BC_EVAL_EPISODES` | 20 | `bc`: solo episodes for the final win rate (0 = skip). |
| `VAL_FRACTION` | 0.1 | Fraction of episodes held out for validation. |
| `SEED` | 0 | Seed for the split, initialisation and DAgger episodes. |
| `METHOD` | tree | `bc`, `dagger`, `tree` or `qbn`. |
| `STUDENT_LABEL` | empty | Optional suffix for the student folder. |
| `DAGGER_ROUNDS` | 10 | Rounds of play, labelling, aggregation and retraining. |
| `DAGGER_EPISODES_PER_ROUND` | 20 | Episodes per round. |
| `DAGGER_EPOCHS_PER_ROUND` | 20 | Training epochs on the aggregated data after each round. |
| `DAGGER_BETA_RAMPDOWN` | 5 | Rounds over which β decreases to 0 (0 = student only from the start). |
| `DAGGER_EVAL_EPISODES` | 20 | Episodes for the final solo win rate. |
| `TREE_MAX_DEPTH` | 8 | `tree`: maximum depth (comment out for unlimited). |
| `TREE_MIN_SAMPLES_LEAF` | 20 | `tree`: minimum rows per leaf. |
| `QBN_HIDDEN_LATENT` | 8 | `qbn`: ternary units for the hidden state (at most 3^units FSM states). |
| `QBN_OBS_LATENT` | 8 | `qbn`: ternary units for the observation (at most 3^units symbols). |
| `QBN_QUANTISER` | tanh | `qbn`: activation rounded to −1, 0 or +1: `tanh`, or `koul` (Koul et al., 2019). |
| `QBN_OBS_INPUT` | raw | `qbn`: Input of the observation QBN: `features` (the teacher's f_t, Koul et al., 2019; needs `QBN_MMN`) or `raw` (o_t). |
| `QBN_USE_ACTION_LOSS` | True | `qbn`: `False` switches off the action loss (`QBN_ACTION_WEIGHT` = 0). |
| `QBN_USE_Q_WEIGHTING` | True | `qbn`: `False` switches off Q-weighting (`QBN_Q_TEMPERATURE` = 0). |
| `QBN_USE_DAGGER` | True | `qbn`: `False` switches off DAgger for the MMN (`QBN_DAGGER_ROUNDS` = 0). |
| `QBN_WIDTH` | 256 | `qbn`: QBN layer width. |
| `QBN_EPOCHS` / `QBN_BATCH_SIZE` / `QBN_LR` | 30 / 512 / 0.001 | `qbn`: QBN training. |
| `QBN_ACTION_WEIGHT` | 0.0 | `qbn`: weight of the hidden QBN's action loss (section 8); 0 = reconstruction only. |
| `QBN_Q_TEMPERATURE` | 0.0 | `qbn`: Q-weighted action loss for the action head and MMN fine-tuning; 0 = cross-entropy. Requires an IQL, VDN or QMIX teacher. |
| `QBN_MMN` | True | `qbn`: build the FSM from a Moore machine network (section 8.1); False = table method. |
| `QBN_FINETUNE_EPOCHS` / `QBN_FINETUNE_BATCH_SIZE` / `QBN_FINETUNE_LR` | 20 / 128 / 0.0001 | `qbn` with `QBN_MMN`: fine-tuning (batch in trajectories); 0 epochs = skip. |
| `QBN_MAX_GRAD_NORM` | 1.0 | `qbn`: gradient clipping for MMN fine-tuning (0 = none). Non-finite steps are always skipped. |
| `QBN_DAGGER_ROUNDS` / `_EPISODES_PER_ROUND` / `_EPOCHS_PER_ROUND` / `_BETA_RAMPDOWN` / `_EVAL_EPISODES` | 0 / 20 / 5 / 3 / 10 | `qbn` with `QBN_MMN`: DAgger for the MMN (section 8.2); 0 rounds = off. |
| `QBN_DAGGER_LR` | unset | `qbn`: QBN DAgger learning rate (unset = `QBN_FINETUNE_LR`); one optimiser is kept across rounds. |
| `QBN_DAGGER_KEEP_BEST` | True | `qbn`: extract the FSM from the round with the best solo win rate. |
| `QBN_MINIMISE` | True | `qbn`: merge equivalent states. |
| `FSM_EVAL_EPISODES` | 20 | `qbn`: solo episodes for the FSM's win rate (0 = skip). |
| `REPLAY_EPISODES` | 5 | Final solo episodes saved as replays. |

**Tuning**
- `masked` is still rising when BC ends: increase `BC_EPOCHS` or `BC_LR`.
- High training agreement but low validation agreement (overfitting): record more demonstration episodes (`EPISODES` in `.sim_env`), use a smaller student, or add `BC_L2_WEIGHT`.
- Solo win rate far below the teacher's: increase `DAGGER_ROUNDS` or `DAGGER_EPISODES_PER_ROUND`.
- Increase `DAGGER_EVAL_EPISODES` to 100 or more for reported results.

---

## 7. Decision-tree student (`METHOD=tree`)

`tree_policy.py` implements VIPER-style distillation (Bastani, Pu & Solar-Lezama, 2018): the DAgger loop of section 4 with a scikit-learn `DecisionTreeClassifier` as the student.

1. Fit a tree to the training demonstrations.
2. Run the DAgger rounds. Trees cannot be trained incrementally, so each round **refits** on all aggregated rows.
3. When acting, a unit takes the most frequent legal action in its leaf.

**Output:** `<run>/students/tree-d<depth>/<time>/tree_<ALG>_<MAP>_rules.txt`, containing rules such as:

```
|--- ally1_health <= 0.90
|   |--- enemy3_weapon_cooldown <= 0.17
|   |   |--- enemy5_position_y >  -0.52
|   |   |   |--- class: attack_enemy5
```

The fitted tree is saved as `tree_<ALG>_<MAP>.pkl`. Positions are relative to the observing unit and normalised by its sight range.

**Limitations.**
- **No memory.** A tree is equivalent to a single-state machine; its value lies in readable rules rather than states.
- **No Q-weighting.** VIPER also weights rows by the cost of a wrong action (the Q-value gap); this is not implemented.

**Metrics** are as for DAgger (section 5), with `depth` and `leaves` printed each round. More leaves give a more accurate but less readable tree; `TREE_MAX_DEPTH` and `TREE_MIN_SAMPLES_LEAF` control the trade-off.

---

## 8. FSM from the teacher's memory (`METHOD=qbn`)

A detailed description of the implementation (QBN architecture, losses, MMN, minimisation, output files and results) is given in [QBN_README.md](QBN_README.md).

`qbn_fsm.py` follows Koul, Greydanus & Fern (2019), *Learning Finite State Representations of Recurrent Policy Networks*. The VDN teacher's memory is a 512-dimensional continuous GRU state; this method compresses it into a finite set of states.

1. **Quantised bottleneck networks (QBNs).** Two autoencoders whose bottleneck units output only −1, 0 or +1: one reconstructs the teacher's hidden state (`QBN_HIDDEN_LATENT` units), the other the observation (`QBN_OBS_LATENT` units). Each hidden state and observation becomes a short code such as `+0-0++0-`.

   **Action loss (`QBN_ACTION_WEIGHT`).** Reconstruction alone preserves what the hidden state looks like, not what the teacher decides: small reconstruction errors can change the teacher's choice when its Q-values are close, which limited teacher-forced accuracy to about 0.66. With a positive weight, a small head also predicts the teacher's legal action from the hidden code, adding `QBN_ACTION_WEIGHT × cross-entropy` to the loss, so memories that lead to different actions receive different codes. The head is a training aid only; its validation accuracy is reported as `hidden_code_action_accuracy`.

   **Q-weighted loss (`QBN_Q_TEMPERATURE`).** Cross-entropy to the teacher's action treats all wrong actions as equally wrong. With a positive temperature, the target is instead `softmax(Q / temperature)` over the legal actions, following policy distillation (Rusu et al., 2016) and VIPER's Q-weighting. Near-tied actions share the target, while clearly worse actions receive almost none, so codes need not separate situations that differ only by harmless ties.
   - Q-values come from a **frozen copy of the original teacher** (PyTorch port, taken before fine-tuning), replayed along each trajectory's observations, including the DAgger games.
   - They are divided by the **typical Q gap**, the median difference between the best and second-best legal action on the training rows (printed and saved as `q_scale`), so the temperature is dimensionless. At 0.3 a typical second-best action receives about e^−3.3 ≈ 4% of the best action's weight, and a near-tie about half. Values near 0 approach plain cross-entropy; values of 1 or more may make the targets too soft.
   - It applies to the action head (when `QBN_ACTION_WEIGHT > 0`) and to MMN fine-tuning and QBN DAgger, not to the observation QBN.
   - With a positive temperature, `train CE` includes the entropy of the soft targets and does not approach 0; compare runs by accuracy, Q regret and win rate.
   - **Q regret** is reported with accuracy: the teacher's best legal Q-value minus its Q-value for the chosen action, averaged over rows, in units of the typical Q gap. 0 means every choice is valued as highly as the teacher's own; harmless near-ties contribute little. Reported as `val Q regret` (`hidden_code_q_regret` for the head, `mmn_q_regret_before_finetune` / `mmn_q_regret` for the MMN, `on_policy_q_regret` per DAgger round).
2. **States and symbols.** Every distinct hidden-state code is an **FSM state** and every distinct observation code an **input symbol**. An additional start state represents the teacher's initial zero memory.
3. **Transitions.** Each unit's trajectory is traversed to record `(state at t−1, symbol at t) → state at t`. When a pair leads to different states, the most frequent is kept.
4. **Actions.** Each state records the frequency of each teacher action. This is a Moore machine: the action depends only on the state. A unit takes the state's most frequent **legal** action.
5. **Minimisation.** States with the same main action and equivalent transitions are merged (partition refinement); the merged machine behaves identically on the observed data.

**Playing.** Each step, the FSM encodes the observation into a symbol, follows the transition and acts. For a `(state, symbol)` pair not seen in training, it follows the transition of the most similar known symbol from that state, or keeps its state if there is none. Such steps count as **fallbacks**.

**Output** (`<run>/students/qbn-h<H>o<O>/<time>/qbn_<ALG>_<MAP>_…`):
- `_fsm.json`: start state, states with their action counts, observation symbols, every transition with its frequency, and the metrics.
- `_qbn.pt`: the two QBNs and code books, required to convert new observations into symbols.

The most visited states are also printed, e.g.:

```
  state   26 | visits     78 | move_0 63%, stop 26%, move_3 8%
```

### Metrics (`qbn`)

| Metric | Definition | Interpretation |
|---|---|---|
| `hidden QBN … val MSE` / `obs QBN … val MSE` | Reconstruction error of each QBN on held-out episodes. | Information retained by the codes. If high, add latent units or epochs. |
| `val action acc` (`hidden_code_action_accuracy`) | With `QBN_ACTION_WEIGHT > 0`: how often the training head selects the teacher's action from the hidden code on held-out rows. | How much of the teacher's decision the code retains; `teacher-forced accuracy` should approach it. |
| `states A -> B` | Distinct hidden codes (plus the start state), before and after minimisation. | FSM size; fewer states are easier to interpret. |
| `obs symbols` | Distinct observation codes. | The input alphabet; many symbols lead to many sparse transitions. |
| `transitions` | Distinct `(state, symbol) → state` entries. | Size of the transition table. |
| `determinism` | Fraction of observed transitions that agree with the retained (most frequent) one. | 1.0 means the quantised memory is fully predictable from the codes; low values mean quantisation discards information the teacher used. |
| `teacher-forced accuracy` | On held-out episodes, with the state taken from the **teacher's** hidden state: how often the state's action equals the teacher's. | Tests the state-to-action rule alone; an upper bound for the FSM. |
| `closed-loop accuracy` | On the same episodes, with the FSM tracking its **own** state from observations alone. | Tests the FSM as a standalone policy on teacher states; the gap to teacher-forced accuracy is the cost of the transition table. |
| `fallback` | Fraction of closed-loop steps with an unseen `(state, symbol)` pair. | High values mean the training data does not cover the table; record more episodes or reduce `QBN_OBS_LATENT`. |
| `unseen states` / `unseen obs` | Fraction of held-out rows whose hidden or observation code did not appear in training (mapped to the nearest known code). | Generalisation of the codes. |
| `FSM alone: win_rate` | Win rate of the FSM over `FSM_EVAL_EPISODES` solo episodes. | **The main result**, comparable with the teacher's win rate. The online fallback rate is also printed. |

**Tuning** involves a trade-off between faithfulness and size:
- Accuracy too low: increase `QBN_HIDDEN_LATENT` / `QBN_OBS_LATENT` or `QBN_EPOCHS`.
- Too many states or a high fallback rate: reduce the latent sizes, or record **more demonstration episodes**, which matters most because sparse data leaves most table entries unseen.

A 12-episode test produced 71 states, 90 symbols, a fallback rate of 0.38 and no wins, as expected with so little data. Use 200 or more episodes in practice.

### 8.1 Moore machine network (`QBN_MMN=True`, default)

`mmn.py`. The table method above quantises the teacher's hidden states as recorded. Because the teacher's memory evolves continuously, the same `(state code, symbol)` can lead to different next codes (determinism of about 0.7), and more than half of the pairs encountered in play were never observed. With 4,000 episodes it reached only about 0.5 closed-loop accuracy and a win rate near 0.

The MMN follows the paper more closely: the QBNs are **inserted into the teacher's GRU**, giving it a discrete memory:

```
state code --decode--> h       obs --obs QBN--> o
h' = GRU(h, embed(o))          next state code = encode(h')
action = best legal action under the teacher's Q head on decode(next state code)
```

Each step depends on the observation only through its symbol and on the past only through the state code, so the transition is a **fixed function** of `(state, symbol)` and determinism is 1.0 by construction.

1. **Port the teacher.** The IQL/VDN/QMIX agent (Dense → ReLU → GRU → Dense) is loaded from `train/weights.safetensors` into PyTorch. As a check, it replays the validation demonstrations and must reproduce at least 95% of the recorded actions (about 0.999 with greedy demonstrations). Demonstrations recorded with `GREEDY=False` fail this check because they include exploratory actions.
2. **Train the QBNs** as above (including `QBN_ACTION_WEIGHT`).
3. **Insert and fine-tune.** The MMN's accuracy is printed before fine-tuning. The whole MMN (QBNs and teacher weights) is then trained for `QBN_FINETUNE_EPOCHS` to reproduce the teacher's actions along its trajectories, through the straight-through quantisers, so that it adapts to its quantised memory.
4. **Extract.** The MMN is run over the training trajectories, and every state, symbol and transition visited is recorded. Each state's output is its **action ranking** by Q-value; it takes the first legal action.
5. **Minimise.** States with the same action ranking and equivalent transitions are merged.

**Playing.** The FSM follows its table. For a `(state, symbol)` pair not in the table, the MMN computes the transition. This is the same finite machine (the codes are finite), so no approximation is involved; such steps are counted as **table misses**.

**Additional metrics** (`qbn` with `QBN_MMN`):

| Metric | Meaning |
|---|---|
| `PyTorch expert reproduces …` | Port check (step 1). |
| `mmn_accuracy_before_finetune` / `val MMN accuracy` | How often the MMN, tracking its own discrete memory, selects the teacher's action on validation trajectories, before and during fine-tuning. |
| `closed-loop accuracy` | The extracted FSM on the validation trajectories; equal to the MMN's accuracy, because misses are computed exactly. |
| `table_miss_rate` / `online_table_miss_rate` | Fraction of steps (offline / playing SMAX) whose transition was not in the extracted table. The listed FSM covers `1 − miss rate` of the steps. |
| `teacher-forced accuracy` | State taken from the encoded hidden state of the *original* teacher. After fine-tuning the GRU has changed, so this can be lower than closed-loop accuracy; for reference only. |

`_fsm.json` also lists each state's `action_ranking`. `_qbn.pt` contains the fine-tuned MMN (`"mmn"`: teacher and both QBNs) and the code books.

### 8.2 DAgger for the MMN (`QBN_DAGGER_ROUNDS > 0`)

The MMN is fine-tuned only on the teacher's games. When it plays alone, one wrong move leads to situations absent from the teacher's data, and errors compound; this is why about 70% per-step accuracy yields only about 60% wins. QBN DAgger applies DAgger (Ross, Gordon & Bagnell, 2011; section 4) with the **MMN as the student**, after the initial fine-tuning:

1. **Play** `QBN_DAGGER_EPISODES_PER_ROUND` games. Each unit follows the teacher with probability β, which decreases from 1 to 0 over `QBN_DAGGER_BETA_RAMPDOWN` rounds, and the MMN otherwise.
2. **Label** every step with the teacher's action. The teacher runs alongside, with its memory following the actual game.
3. **Aggregate** the games, as complete per-unit trajectories (the MMN has memory), with the demonstrations and all earlier rounds.
4. **Fine-tune** the MMN on all data for `QBN_DAGGER_EPOCHS_PER_ROUND` epochs, with the `QBN_FINETUNE_*` batch size and `QBN_DAGGER_LR`.

The FSM is then extracted from the demonstrations **and** the DAgger games, so its table also covers situations the FSM reaches through its own errors. The latent sizes still bound its size. The discovery curve counts the DAgger games after the demonstration episodes.

**Per-round metrics** are printed, saved under `qbn_dagger` in `_metrics.json`, and shown in the viewer's "QBN DAgger" chart (Distillation tab):

| Metric | Meaning |
|---|---|
| `alone_win_rate` | The MMN playing alone after the round, on the same `QBN_DAGGER_EVAL_EPISODES` games every round (round 0 is before DAgger). The main curve. With `QBN_DAGGER_KEEP_BEST=True`, the FSM is extracted from the round where it is highest (`final.qbn_dagger_best_round`). |
| `on_policy_accuracy` | Agreement with the teacher on the round's games, measured **before** training on them: whether the MMN acts like the teacher in the states it now reaches. |
| `val_mmn_accuracy` | Accuracy on the held-out teacher demonstrations after fine-tuning. It should remain stable; a decrease indicates forgetting. |
| `rollout_win_rate` | Win rate of the collected mixed teacher/MMN games (partly teacher play while β > 0). |
| `states_visited` / `symbols_visited` | Distinct state codes and observation symbols in the round's games, indicating whether the machine grows. |
| `train_ce`, `rows`, `new_rows`, `beta` | Final fine-tuning loss of the round, total training rows, rows added, and β. |

**Data balance.** One game yields roughly 40–60 labelled rows, against about 140,000 in the demonstrations. With 20 games per round, each round adds less than 1% to the training set and has little effect on the loss. Use **100 or more episodes per round**, over several rounds.
