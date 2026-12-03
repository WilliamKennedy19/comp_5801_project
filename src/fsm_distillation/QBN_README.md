# Quantised bottleneck networks: extracting an FSM from the teacher

This document describes how `METHOD=qbn` converts the trained blue-team teacher, a recurrent Q-network, into a **finite-state machine** (FSM). It follows Koul, Greydanus & Fern (2019), *Learning Finite State Representations of Recurrent Policy Networks*.

| File | Contents |
|---|---|
| [`qbn_fsm.py`](qbn_fsm.py) | The QBN itself, its training losses, code books, and the **table method** of building an FSM |
| [`mmn.py`](mmn.py) | A PyTorch port of the teacher, the **Moore machine network (MMN)**, fine-tuning, DAgger, and extracting the FSM from the MMN |
| [`fsm_distillation.py`](fsm_distillation.py) | `run_qbn_fsm`, `run_mmn` and `run_qbn_dagger`: the order the steps run in, metrics and saving |

Settings are in `src/config/fsm_distill/.fsm_env` (section 9). Run with `METHOD=qbn` and `python src/fsm_distillation/fsm_distillation.py`.

---

## 1. The problem

The teacher (VDN, IQL or QMIX from JaxMARL) is the same small network for every blue unit:

```
obs ──Dense──ReLU──▶ GRU(h) ──▶ h' ──Dense──▶ Q-values ──▶ best legal action
```

Its memory `h` is a vector of 512 continuous numbers, so in principle it has infinitely many internal states. An FSM needs a **finite** set of states and a **finite** set of inputs. QBNs give both by squeezing the memory and the observation into short codes made only of −1, 0 and +1:

- every distinct memory code is an **FSM state**;
- every distinct observation code is an **input symbol**;
- the teacher's behaviour then becomes a transition table, `(state, symbol) → next state`, plus an action for each state.

Because the action depends only on the state, the result is a **Moore machine**.

---

## 2. The quantised bottleneck network

`QBN` in `qbn_fsm.py` is an autoencoder with a ternary bottleneck:

```
x ──Linear(in, W)──tanh──Linear(W, k)──▶ ternary ──▶ code ∈ {−1, 0, +1}^k
code ──Linear(k, W)──tanh──Linear(W, in)──[tanh]──▶ x̂
```

- `W` is `QBN_WIDTH` and `k` is the latent size (`QBN_HIDDEN_LATENT` or `QBN_OBS_LATENT`).
- The hidden-state QBN ends with an extra `tanh`, because GRU states lie in (−1, 1). The observation QBN's output is unbounded.

**The quantiser** (`ternary`):

```python
soft = tanh(x)                              # QBN_QUANTISER=tanh
soft = 1.5 * tanh(x) + 0.5 * tanh(-3 * x)   # QBN_QUANTISER=koul
code = soft + (round(soft) - soft).detach()
```

On the forward pass this is `round(soft)`: −1, 0 or +1. With `tanh`, the output is 0 whenever |x| < 0.55. The `koul` activation is flat around 0, which makes the level 0 easier to learn (Koul et al., 2019, section 4.1). On the backward pass the `detach()` makes the rounding invisible, so gradients flow as if the output were `soft`. The choice is saved in `_qbn.pt` and read when red trains against the FSM; files without it use `tanh`. This is a **straight-through estimator**, and it lets the network be trained end to end despite the rounding.

A code with `k` units can take at most 3^k values. `k` therefore caps the number of FSM states (hidden QBN) and input symbols (observation QBN): `k = 4` allows 81, and `k = 8` allows 6,561.

### Two QBNs

| QBN | Input (from `eval/demos.npz`) | Latent | Output |
|---|---|---|---|
| Hidden | `hidden`: the teacher's GRU state after each step (512 numbers for VDN) | `QBN_HIDDEN_LATENT` | Bounded (tanh) |
| Observation | `QBN_OBS_INPUT=features`: the teacher's features f_t (512 numbers). `raw`: `obs`, what the unit observed, including its one-hot agent id | `QBN_OBS_LATENT` | Unbounded |

Each is trained separately by `train_qbn` with Adam, for `QBN_EPOCHS` epochs, on the training episodes. Whole episodes are held out for validation (`VAL_FRACTION`), because neighbouring steps of one episode are near-duplicates.

### The loss

For the observation QBN the loss is just reconstruction error:

```
loss = MSE(x̂, x)
```

The hidden QBN can add an **action loss** (`QBN_ACTION_WEIGHT > 0`):

```
loss = MSE(ĥ, h) + QBN_ACTION_WEIGHT · action_loss(ActionHead(code), expert action)
```

Reconstruction alone keeps what the memory *looks like*, not what the teacher *decides*. When the teacher's Q-values are close, a small reconstruction error is enough to flip its choice; in early runs this capped accuracy near 0.66. So a small `ActionHead`, an MLP with 64 hidden units and illegal actions masked to −10⁹, learns to predict the teacher's action from the code alone. Memories that lead to different actions are then pushed to different codes. The head is only a training aid: it is saved, but the FSM never uses it.

`action_loss` comes in two forms:

| `QBN_Q_TEMPERATURE` | Target | Effect |
|---|---|---|
| `0` | The teacher's action (plain cross-entropy) | Every wrong action costs the same |
| `> 0` | `softmax(Q / temperature)` over the legal actions, from the teacher's own Q-values | Wrong actions cost in proportion to the Q-value they give up |

The Q-weighted form treats near-tied actions, such as two enemies that are equally good to shoot, as almost interchangeable. The codes, and so the FSM's states, then do not have to separate situations that differ only by a harmless tie.

- **Where the Q-values come from.** `ExpertQ` in `mmn.py` keeps a **frozen copy** of the teacher, taken before any fine-tuning. It is replayed along each trajectory.
- **Scaling.** The Q-values are divided by the **typical Q gap**: the median difference between the best and second-best legal action on the training rows, saved as `q_scale`. That makes the temperature unitless. At 0.3, a typical runner-up gets about e^−3.3 ≈ 4% of the best action's weight.
- **Q regret** (`q_regret`) is reported alongside accuracy. It is the best legal Q-value minus the Q-value of the action chosen, in typical Q gaps. 0 means every choice is one the teacher rates as highly as its own.

---

## 3. Two ways to build the FSM

Once both QBNs are trained, `QBN_MMN` chooses how the machine is built:

| | Table method (`QBN_MMN=False`) | Moore machine network (`QBN_MMN=True`, default) |
|---|---|---|
| Where it lives | `qbn_fsm.py` | `mmn.py` |
| Idea | Quantise the teacher's hidden states **as it played**, and count the transitions | **Insert** the QBNs into the teacher's GRU, so its memory really is discrete, then read off the machine |
| Determinism | ~0.7: the same `(state, symbol)` can lead to different next states | 1.0 by construction |
| Unseen `(state, symbol)` when playing | Guessed: nearest known symbol from that state, else stay put | Computed exactly by the MMN |
| Teachers supported | Any algorithm | IQL, VDN, QMIX only (needs the PyTorch port) |
| Typical result | ≈ 0.5 closed-loop accuracy, win rate near 0, even with 4,000 episodes | 0.6–0.75 closed-loop accuracy, win rate 0.55–0.76 (section 8) |

The table method is retained as a baseline; the MMN produces the usable machines.

---

## 4. The table method (`qbn_fsm.py`)

1. **Code books.** `encode` turns every training row into a code, and a `CodeBook` gives each distinct code an integer id. An extra **start state** is the code of an all-zero memory, which is how the teacher starts each episode. Codes never seen in training map to the known code with the fewest differing units (Hamming distance).
2. **Transitions** (`build_fsm`). Each unit's trajectory is rebuilt from the `episode`, `agent` and `step` columns (`trajectories`). Walking it records `(state at t−1, symbol at t) → state at t` and the teacher's action in each state. When a pair has led to several next states, the most frequent one is kept. `determinism` is the fraction of steps that agree with the kept transition.
3. **Outputs.** Each state's output is its most frequent action.
4. **Minimisation.** See section 6.
5. **Playing** (`FSMPolicy`). Each step, the unit's observation is encoded to a symbol, the transition is followed, and the unit takes the state's most frequent **legal** action. If no action seen in that state is legal, it falls back to the most frequent legal action overall. A `(state, symbol)` pair missing from the table follows the transition of the most similar known symbol from that state, or stays put; each such step counts as a **fallback**.

The weakness is in step 2. The real memory moves continuously, so the next code is not a function of the current code and symbol. Most pairs met at play time were never seen in training, and the fallbacks compound.

---

## 5. The Moore machine network (`mmn.py`)

### 5.1 Porting the teacher to PyTorch

`TorchRNNQ` rebuilds JaxMARL's `RNNQNetwork` from `train/weights.safetensors`: `Dense_0` → ReLU → flax `GRUCell` → `Dense_1`. The details that matter:

- Flax kernels are `(in, out)`, so they are transposed into PyTorch's `(out, in)`.
- Flax's GRU gives its input gates (`ir`, `iz`, `in`) biases, but of the hidden gates only `hn` has one. The port packs the gates into two `Linear` layers and sets the `hr`/`hz` biases to zero.
- `step` uses flax's equations: `n = tanh(in + r ⊙ hn)` and `h' = (1 − z) ⊙ n + z ⊙ h`.

`check_port` replays the validation demos through the port, and it must reproduce at least **95%** of the recorded actions (about 0.999 is typical). If not, the run stops. The usual cause is demos recorded with `GREEDY=False`, whose actions include exploration.

### 5.2 Inserting the QBNs

![Figure 1 of Koul et al. (2019): stage 1 learns an RNN policy (O, R, π); stage 2 learns QBNs b_f and b_h that encode (E) and decode (D) the features f_t and the memory h_t; stage 3 inserts the QBNs into the RNN and fine-tunes it.](figures/koul2019_fig1_mmn.png)

*Figure 1 from Koul, Greydanus & Fern (2019), [arXiv:1811.12530](https://arxiv.org/abs/1811.12530): "Learning Moore Machine Networks. (1.) Learn an RNN policy. (2.) Learn QBN's to quantize memory and observations. (3.) Insertion and Fine Tuning. The modules labelled O, R are observation feature-extraction and recurrent modules, respectively."*

In this implementation:

| Paper | Here |
|---|---|
| Stage 1: the RNN policy | The trained JaxMARL teacher, ported to PyTorch (section 5.1) |
| O (feature extraction) | The teacher's `Dense_0` → ReLU (`TorchRNNQ.embed`) |
| R (recurrent module) | The teacher's GRU cell (`TorchRNNQ.step`) |
| π (policy) | The teacher's Q head (`Dense_1`), then the best legal action |
| Stage 2: b_f, b_h | The observation QBN and the hidden QBN (section 2) |
| Stage 3: insertion and fine-tuning | `MMN` and `finetune` (this section and 5.3) |

`QBN_OBS_INPUT` selects where b_f sits. `features` follows the paper: b_f quantises the features f_t, after O (the teacher's first layer, Dense + ReLU), and the decoded features go straight to R. `raw` quantises the observation o_t before O, and the decoded observation then goes through O and R. Either way the input symbol is a ternary code. The setting is saved in `_qbn.pt`; files without it use `raw`.

`MMN` wraps the teacher and both QBNs. The FSM's **transition function** is `step_codes`:

```
state code ──hidden decoder──▶ h          obs ──obs encoder──▶ symbol ──obs decoder──▶ ô
                     h' = GRU(h, ô)
                     next state code = hidden encoder(h')
```

Its **output function** is `q(state code) = expert Q head(hidden decoder(state code))`.

The past reaches the next step only through the state code, and the observation only through its symbol. So the next state is a **fixed function** of `(state, symbol)`, and the machine is finite by construction. Its start state is `hidden encoder(zeros)`.

### 5.3 Fine-tuning

Inserting the QBNs damages the teacher: on 5m_vs_6m the MMN agreed with the teacher on only 0.22 of validation steps before fine-tuning. `finetune` therefore trains the **whole MMN** (both QBNs and the teacher's own weights) for `QBN_FINETUNE_EPOCHS`:

- each batch holds `QBN_FINETUNE_BATCH_SIZE` whole trajectories, padded and masked (`sequences`);
- the MMN is unrolled along each trajectory from its start state, through the straight-through quantisers;
- the loss is `action_loss` on the teacher's recorded actions (Q-weighted when `QBN_Q_TEMPERATURE > 0`).

The teacher's weights learn to work with a quantised memory, which lifts agreement to 0.6–0.75.

### 5.4 DAgger for the MMN (`QBN_DAGGER_ROUNDS > 0`)

Fine-tuning only ever shows the MMN the teacher's own games. Playing alone, one wrong move takes it into situations the teacher never visited, and mistakes compound. `run_qbn_dagger` applies DAgger (Ross et al., 2011) with the MMN as the student:

1. **Play** `QBN_DAGGER_EPISODES_PER_ROUND` games in SMAX. Each unit follows the teacher with probability β and the MMN (`MMNStudent`) otherwise. β falls from 1 to 0 over `QBN_DAGGER_BETA_RAMPDOWN` rounds.
2. **Label.** The real teacher runs alongside every step, its memory following the actual game, and records what it would have done.
3. **Aggregate** the new games as whole per-unit trajectories, because the MMN has memory, with the demos and all earlier rounds. DAgger games get their own episode ids, starting at one million.
4. **Fine-tune** on everything so far for `QBN_DAGGER_EPOCHS_PER_ROUND` epochs.

Before training on each round's games, the MMN's agreement with the teacher on them is recorded (`on_policy_accuracy`): this measures whether it acts like the teacher where it now goes. After each round, the MMN plays the same `QBN_DAGGER_EVAL_EPISODES` games alone (`alone_win_rate`). Fine-tuning can make this swing a lot from one round to the next (e.g. 0.88, then 0.00), so with `QBN_DAGGER_KEEP_BEST=True` (the default) the weights of the best round are restored after the last round, and the FSM is extracted from them. That round is saved as `qbn_dagger_best_round` in the final metrics.

### 5.5 Extraction

`extract` runs the finished MMN over every training trajectory (the demos plus any DAgger games). It records each state code, symbol and `(state, symbol) → next state` it visits, and the action it chose in each state. Each state's output is its **action ranking** by Q-value. In play, a unit takes the first legal action in that ranking, so one state behaves sensibly under any legal-action mask.

`determinism` is checked and is always 1.0. `events` keeps the visit order for the **discovery curve**: how many states, symbols and transitions the first *n* episodes reveal. A curve that has flattened means the data covers the machine.

### 5.6 Playing (`MMNPolicy`)

Each step, every unit encodes its observation, looks up `(its state, symbol)` in the table and takes the best legal action of the new state. If the pair is missing from the table, the MMN computes the transition with `step_codes`: the same machine, just not listed. The new state and transition are added to the table and counted as a **table miss**. There is no guessing.

---

## 6. Minimisation (`minimise`)

With `QBN_MINIMISE=True`, equivalent states are merged by **partition refinement**:

1. Start with blocks of states that have the same output.
   - Table method: the same most frequent action. The start state, which never acts, gets its own block.
   - MMN: the same full action ranking, so merged states act alike under every legal-action mask.
2. Split each block until all its states, for every symbol, either all have no transition or all move into the same block.
3. Stop when nothing splits.

The machine is only *partially* specified, because only pairs seen in training have transitions. "Has no transition" is therefore treated as part of a state's signature, and merging never changes behaviour on the observed data. Action counts and visit counts are summed over each merged block.

---

## 7. Outputs

Each run writes to `<run>/students/qbn-h<QBN_HIDDEN_LATENT>o<QBN_OBS_LATENT>/<YYYY-MM-DD_HHMMSS>[_<STUDENT_LABEL>]/`, e.g. `students/qbn-h4o5/2026-11-30_120027/`.

**`qbn_<ALG>_<MAP>_fsm.json`**: the machine, readable on its own and drawn by the viewer (tab 3).

| Key | Contents |
|---|---|
| `start_state` | Id of the start state (after merging) |
| `states` | Per state: `id`, `visits`, `action_counts` (actions taken there) and, for the MMN, `action_ranking` |
| `obs_symbols` | Each symbol's code as a string, e.g. `"+0-+"` |
| `transitions` | `{"from", "obs", "to", "count"}` for every listed transition |
| `metrics`, `expert`, `action_names` | The run's results, which teacher it came from, and the action names |

**`qbn_<ALG>_<MAP>_qbn.pt`**: the components required to run the machine on new observations.

- MMN: `mmn` (the fine-tuned teacher and both QBNs), `state_codes`, `state_block` (raw state → merged state), `obs_codes`, and the latent and width settings.
- Table method: `hidden_qbn`, `obs_qbn`, `action_head`, the code books, `state_block`, and the input sizes.

**`qbn_<ALG>_<MAP>_metrics.json`**: the settings used and a `history` row for every epoch of every phase (`hidden_qbn`, `obs_qbn`, `finetune`, `qbn_dagger_finetune`). It also holds `qbn_dagger` (one row per round), `discovery` and `final`. It is rewritten after every row, so a running job can be followed in the viewer.

**`qbn_ep<i>.json`**: replays of the FSM playing alone, with each unit's FSM state recorded at every step.

### Metrics

| Metric | Meaning |
|---|---|
| `hidden_val_mse`, `obs_val_mse` | Each QBN's validation reconstruction error |
| `hidden_code_action_accuracy` / `hidden_code_q_regret` | How well the action head, reading only the hidden code, matches the teacher |
| `mmn_accuracy_before_finetune`, `val_mmn_accuracy` | How often the MMN, tracking its own discrete memory, picks the teacher's action on validation trajectories |
| `raw_states` → `states` | Machine size before and after minimisation |
| `obs_symbols`, `transitions` | Input alphabet size and number of listed transitions |
| `determinism` | Fraction of observed steps agreeing with the kept transition (1.0 for the MMN) |
| `closed_loop_accuracy` | The FSM tracks its own state from observations alone, on held-out teacher episodes, and is compared with the teacher's actions. **The main offline number.** |
| `teacher_forced_accuracy` | Same, but the state comes from encoding the *original* teacher's hidden state. For the MMN this is a reference only: after fine-tuning the GRU has changed, so it can be lower than closed-loop accuracy. |
| `fallback_rate` / `table_miss_rate` | Fraction of closed-loop steps whose `(state, symbol)` was not in the table (`online_…` when playing SMAX) |
| `unseen_state_rate`, `unseen_obs_rate` | Table method: held-out rows whose code never appeared in training |
| `win_rate` | The FSM playing `FSM_EVAL_EPISODES` games alone against the heuristic red team. **The headline result.** |

---

## 8. Results so far

Both runs used the MMN with minimisation, 150 QBN epochs, 150 fine-tuning epochs, an action weight of 0.1, and 200-game DAgger rounds.

| | VDN on `3m` | VDN on `5m_vs_6m` |
|---|---|---|
| Run | `blue/vdn/2026-11-19_202654/students/qbn-h5o4/2026-11-20_201853` | `blue/vdn/2026-11-26_174037/students/qbn-h4o4/2026-11-26_211502` |
| Teacher win rate | 0.92 | 0.97 |
| Latents (hidden / obs) | 5 / 4 | 4 / 4 |
| Q temperature | 0 | 0.3 |
| DAgger rounds | 5 | 10 |
| MMN accuracy before → after fine-tuning | 0.31 → 0.74 | 0.22 → 0.61 |
| States (after minimisation) | 148 (no merges) | 15 |
| Observation symbols | 81 | 81 |
| Transitions | 5,734 | 773 |
| Online table misses | 0.8% | 0% |
| **FSM win rate** (100 games) | **0.76** | **0.55** |

How to read them:

- **The observation alphabet is full.** With 4 observation units, at most 3⁴ = 81 symbols are possible, and both runs use all 81. The observation QBN is probably the bottleneck, so `QBN_OBS_LATENT=5` is worth trying.
- **Minimisation merged nothing on 3m.** All 148 states had distinct action rankings or transitions.
- **The 5m_vs_6m machine is small.** 15 states and 773 transitions are few enough to inspect by hand in the viewer, for 0.55 wins against an teacher's 0.97.
- **DAgger was unstable on 5m_vs_6m.** The MMN's solo win rate after each round was 0, 0.04, 0.04, 0.46, 0, 0.30, 0.44, **0.88**, 0, 0.72 and 0.58. This run predates `QBN_DAGGER_KEEP_BEST`, so the FSM was extracted from the last round and the round 7 peak was lost. Later runs keep the best round, use one optimiser across rounds (`QBN_DAGGER_LR`) and clip gradients (`QBN_MAX_GRAD_NORM`).

---

## 9. Settings (`.fsm_env`)

| Setting | Default | Meaning |
|---|---|---|
| `QBN_HIDDEN_LATENT` | 8 | Ternary units in the hidden code; at most 3^k FSM states |
| `QBN_OBS_LATENT` | 8 | Ternary units in the observation code; at most 3^k input symbols |
| `QBN_QUANTISER` | tanh | Activation rounded to −1, 0 or +1: `tanh`, or `koul` (section 2) |
| `QBN_OBS_INPUT` | raw | Input of the observation QBN: `features` (the teacher's f_t, Koul et al., 2019; needs `QBN_MMN`) or `raw` (o_t) |
| `QBN_USE_ACTION_LOSS` | True | `False` switches off the action loss (`QBN_ACTION_WEIGHT` = 0) |
| `QBN_USE_Q_WEIGHTING` | True | `False` switches off Q-weighting (`QBN_Q_TEMPERATURE` = 0) |
| `QBN_USE_DAGGER` | True | `False` switches off DAgger for the MMN (`QBN_DAGGER_ROUNDS` = 0) |
| `QBN_WIDTH` | 256 | Width of the QBN layers |
| `QBN_EPOCHS`, `QBN_BATCH_SIZE`, `QBN_LR` | 30, 512, 0.001 | QBN training |
| `QBN_ACTION_WEIGHT` | 0.0 | Weight of the hidden QBN's action loss; 0 = reconstruction only |
| `QBN_Q_TEMPERATURE` | 0.0 | > 0 makes the action and fine-tuning losses Q-weighted (IQL/VDN/QMIX only) |
| `QBN_MMN` | True | MMN (`True`) or table method (`False`) |
| `QBN_FINETUNE_EPOCHS`, `QBN_FINETUNE_BATCH_SIZE`, `QBN_FINETUNE_LR` | 20, 128, 0.0001 | MMN fine-tuning; batch size counts trajectories; 0 epochs = skip |
| `QBN_MAX_GRAD_NORM` | 1.0 | Gradient clipping for all MMN fine-tuning (0 = off). Steps with a NaN / infinite loss are skipped, and an epoch that leaves the weights non-finite is undone |
| `QBN_DAGGER_LR` | unset (= `QBN_FINETUNE_LR`) | Learning rate of the DAgger fine-tuning. One Adam optimiser is kept across all rounds instead of a new one per round |
| `QBN_DAGGER_ROUNDS` | 0 | DAgger rounds for the MMN; 0 = off |
| `QBN_DAGGER_EPISODES_PER_ROUND`, `QBN_DAGGER_EPOCHS_PER_ROUND` | 20, 5 | Games and fine-tuning epochs per round |
| `QBN_DAGGER_BETA_RAMPDOWN`, `QBN_DAGGER_EVAL_EPISODES` | 3, 10 | Rounds for β to reach 0; solo games after each round |
| `QBN_DAGGER_KEEP_BEST` | True | Extract the FSM from the round with the best solo win rate instead of the last round |
| `QBN_MINIMISE` | True | Merge equivalent states |
| `FSM_EVAL_EPISODES` | 20 | Games the final FSM plays alone; 0 = skip SMAX entirely |

Tuning:

- **Accuracy too low:** raise the latents, `QBN_EPOCHS` or `QBN_FINETUNE_EPOCHS`, or turn on `QBN_ACTION_WEIGHT`.
- **Machine too big to read:** lower `QBN_HIDDEN_LATENT`. A Q temperature of about 0.3 also lets near-ties share states.
- **Many table misses, or a rising discovery curve:** record more demonstration episodes (`EPISODES` in `.sim_env`), or add DAgger rounds.
- **DAgger data barely matters:** one game gives roughly 40–60 rows against about 140,000 in the demos, so use 100+ games per round.

---

## 10. Differences from the paper and known limitations

- **Quantiser.** Koul et al. round 1.5·tanh(x) + 0.5·tanh(−3x). The default here is plain `tanh`; `QBN_QUANTISER=koul` selects the paper's activation.
- **Observation QBN placement.** `QBN_OBS_INPUT=features` follows the paper (b_f on f_t in Figure 1). `raw`, the code default and the only option for the table method, quantises the raw observation before the teacher's first layer.
- **Action loss and Q-weighting are additions.** The paper trains QBNs on reconstruction alone. `QBN_ACTION_WEIGHT`, `QBN_Q_TEMPERATURE` and DAgger for the MMN were added here, because reconstruction alone left accuracy too low on SMAX. Each can be switched off in `.fsm_env` with `QBN_USE_ACTION_LOSS`, `QBN_USE_Q_WEIGHTING` and `QBN_USE_DAGGER`.
- **Legal actions.** SMAX masks illegal actions, so states output a *ranking* (MMN) or action counts (table method) instead of a single action, and act with the best legal one.
- **One machine for all units.** As with the teacher, every blue unit runs the same FSM with its own current state. Unit identity can only enter through the one-hot agent id in the observation, and so through the symbol.
- **The MMN needs an RNN Q-network teacher.** IQL, VDN and QMIX only, and only with greedy demos. IPPO, PQN-VDN, TransfQMIX and SHAQ teachers can only use the table method with `QBN_Q_TEMPERATURE=0`.
- **Small evaluations.** Win rates come from 20–100 games, so they are uncertain by roughly ±0.1. Use more episodes before reporting a number.
