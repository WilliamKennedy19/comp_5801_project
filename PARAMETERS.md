# Training Parameters

This guide describes how the training parameters affect optimisation and final policy quality when the blue team is trained against the `HeuristicEnemySMAX` red team. `ALG` selects one of seven JaxMARL baselines.

- Current values are set and commented in the env files: `src/simulation/simulation_config/.sim_env`, `src/policy/policy_config/envs/<alg>/.<team>_<alg>_env` for IQL, VDN and QMIX (separate blue and red files, selected by the training team), and `src/policy/policy_config/envs/.<alg>_env` for the other algorithms.
- **Default** is the value in the algorithm's JaxMARL configuration (`JaxMARL/baselines/*/config/...yaml`). Where `src/policy/policy_config/policy_config.py` uses a different fallback, it is noted as "code".

---

## Contents

1. [Choosing an algorithm](#1-choosing-an-algorithm)
2. [Shared settings](#2-shared-settings)
3. [How a run is structured](#3-how-a-run-is-structured)
4. [IPPO](#4-ippo-algippo)
5. [Q-learning concepts](#5-q-learning-concepts)
6. [IQL / VDN / QMIX (`QL_`)](#6-iql--vdn--qmix-ql_)
7. [PQN-VDN (`PQN_`)](#7-pqn-vdn-pqn_)
8. [TransfQMIX (`TQMIX_`)](#8-transfqmix-tqmix_)
9. [SHAQ (`SHAQ_`)](#9-shaq-shaq_)
10. [GPU memory](#10-gpu-memory)
11. [Reading the training metrics](#11-reading-the-training-metrics)
12. [Suggested tuning order](#12-suggested-tuning-order)

---

## 1. Choosing an algorithm

| `ALG` | Family | Training | How team credit is assigned | Settings |
|---|---|---|---|---|
| `ippo` | Policy gradient (PPO) | On-policy, many parallel envs | None: each agent learns from its own reward | unprefixed |
| `iql` | Value-based (Q-learning) | Off-policy, replay buffer | None: each agent learns its own Q-values | `QL_` |
| `vdn` | Value-based, centralised training | Off-policy, replay buffer | Team value is the **sum** of agent Q-values | `QL_` |
| `qmix` | Value-based, centralised training | Off-policy, replay buffer | A **mixing network** combines agent Q-values using the global state | `QL_` (+ `QL_MIXER_*`) |
| `pqn_vdn` | Value-based, centralised training | On-policy-style, many parallel envs, no buffer | Sum, as VDN | `PQN_` |
| `transf_qmix` | Value-based, centralised training | Off-policy, replay buffer | **Transformer** mixer; agents are transformers over per-unit features | `TQMIX_` |
| `shaq` | Value-based, centralised training | Off-policy, replay buffer | **Shapley-value** estimates of each agent's contribution | `SHAQ_` |

All algorithms execute **decentrally**: during play, each blue unit selects its action from its own observation. Centralised information (global state, mixers) is used only during training.

Every run is saved to `src/output/<MAP>/blue/<ALG>/<run>/` (weights in `train/weights.safetensors`, metrics in `train/metrics.csv`), so runs can be compared directly.

---

## 2. Shared settings

These settings apply to every algorithm.

| Parameter | Default | What it controls | Effect on the policy |
|---|---|---|---|
| `ALG` | ippo (code) | Which algorithm trains blue. | See section 1. |
| `MAP_NAME` | varies | Scenario. | Determines the difficulty. `3m` and `2s3z` are easy (learnable in about 1–2M steps); `5m_vs_6m` is hard, as blue is outnumbered and requires focus fire. **Test new configurations on an easy map first.** |
| `ENV_KWARGS.see_enemy_actions` | True | Includes enemies' last movements in observations (zeros otherwise). | More information for blue. Does not change the observation size, but policies should be evaluated with the setting used in training. |
| `ENV_KWARGS.walls_cause_death` | True | Units that walk off the map die. | Early, random-acting policies lose units this way, making early learning harder. |
| `ENV_KWARGS.attack_mode` | closest | How the red heuristic chooses targets. | `random` makes red weaker and less predictable. |
| `TOTAL_TIMESTEPS` | 1e7 (most) | Total env steps across all parallel battles. | **The biggest single factor** for final performance. Determines the number of updates (section 3). |
| `GAMMA` | 0.99 | Discount factor. Effective horizon is about 1 ÷ (1 − γ) steps (100 here). | SMAX's win bonus arrives only at the end of a battle, so γ must be high enough for it to matter. At γ = 0.7 a win 20 steps away is worth 0.0008, and the policy pursues immediate damage rather than victory. **Keep 0.99.** |
| `SEED` | 0 | Network initialisation, env resets and action sampling. | Makes runs reproducible. |
| `NUM_SEEDS` | 1 | Independent runs. | RL results vary considerably between seeds. **Report the mean ± standard deviation over 3–5 seeds.** |

`ENV_KWARGS` is set as JSON in `.sim_env`.

---

## 3. How a run is structured

Every algorithm repeats one **update** loop:

1. Play `NUM_STEPS` steps in each of `NUM_ENVS` parallel battles.
2. Learn from data (the new rollout for IPPO and PQN-VDN; samples from the replay buffer for the others).
3. Periodically, run a greedy evaluation (Q-learning algorithms only).

Number of updates = `TOTAL_TIMESTEPS` ÷ (`NUM_ENVS` × `NUM_STEPS`). Example for `TOTAL_TIMESTEPS` = 8M with the settings shown:

| `ALG` | Env steps per update | Updates | Gradient steps per update | Greedy test every |
|---|---|---|---|---|
| `ippo` | 256 × 1024 = 262,144 | **30** | `UPDATE_EPOCHS` × `NUM_MINIBATCHES` = 16 | — (no greedy test) |
| `iql` / `vdn` / `qmix` | 16 × 128 = 2,048 | 3,906 | `QL_NUM_EPOCHS` = 8 | 3% of updates ≈ every 117 updates (~33 tests) |
| `pqn_vdn` | 128 × 128 = 16,384 | 488 | `PQN_NUM_EPOCHS` × `PQN_NUM_MINIBATCHES` = 64 | 5% ≈ every 24 updates (~20 tests) |
| `transf_qmix` | 16 × 128 = 2,048 | 3,906 | `TQMIX_N_MINI_UPDATES` = 4 | 100,000 env steps ≈ every 48 updates (~81 tests) |
| `shaq` | 8 × 100 = 800 | 10,000 | 1 | 100,000 env steps = every 125 updates (80 tests) |

Changing `NUM_ENVS` or `NUM_STEPS` with `TOTAL_TIMESTEPS` fixed changes the number of updates. Learning-rate and exploration schedules are tied to updates or steps, so they stretch or compress accordingly.

---

## 4. IPPO (`ALG=ippo`)

`JaxMARL/baselines/IPPO/ippo_rnn_smax.py`. One shared actor-critic network (GRU) for all blue units, trained with PPO. Settings are **unprefixed**.

### 4.1 Data collection

| Parameter | Default | What it controls | Effect on the policy |
|---|---|---|---|
| `NUM_ENVS` | 128 | Parallel battles. | More varied data per update and lower-variance gradients, but fewer updates for the same `TOTAL_TIMESTEPS`. More GPU memory. |
| `NUM_STEPS` | 128 | Rollout length per env per update; also the length of the GRU training sequence. | Longer rollouts give GAE more observed rewards and the GRU longer sequences, but reduce the number of updates. **At 1024 (ten times the 100-step episode limit) with 8M steps there are only 30 updates**, so the policy changes only 30 times and `ANNEAL_LR` decays over those 30. Each update also holds 1,280 actors × 1,024 steps of data in GPU memory. 128 is the usual value. |

`NUM_ACTORS` (blue units × `NUM_ENVS`, e.g. 1,280), `NUM_UPDATES` and `MINIBATCH_SIZE` are computed inside `make_train` and cannot be set.

### 4.2 PPO optimisation

| Parameter | Default | What it controls | Too low | Too high |
|---|---|---|---|---|
| `LR` | 0.004 | Adam learning rate (starting value if annealing). | Slow learning. | Unstable training: the win rate rises and then collapses, with loss spikes. If training is unstable, use 0.004 or lower. |
| `ANNEAL_LR` | True | Linearly decays `LR` to ~0 over the updates. | — | Helps the policy settle. With few updates it decays fast. |
| `UPDATE_EPOCHS` | 4 | Passes over each rollout. | Wastes data. | Overfits to stale data; `approx_kl` and `clip_frac` rise. Typical 3–10. |
| `NUM_MINIBATCHES` | 4 | Gradient steps per epoch. | Few large steps. | Many small noisy steps. **Must divide `NUM_ACTORS`** (1,280). |
| `CLIP_EPS` | 0.05 | PPO trust region: how far action probabilities can move per update. Also clips value updates. | Conservative, slow. | Large, risky changes. Single-agent PPO uses 0.2; the SMAX default is tighter because many agents update at once. |
| `SCALE_CLIP_EPS` | False | Divides `CLIP_EPS` by the number of agents. | — | Even more conservative as the team grows. |
| `MAX_GRAD_NORM` | 0.25 | Caps the size of each gradient step. | Slow. | Occasional huge steps that break the policy. |
| `GAE_LAMBDA` | 0.95 | Advantage estimation: 0 trusts the critic, 1 uses actual returns. | Smoother but biased. | Noisier but unbiased. Usual range 0.9–0.97. |
| `ENT_COEF` | 0.01 | Entropy bonus: rewards randomness, i.e. exploration. | Policy locks onto a poor strategy early; entropy drops to ~0. | The policy remains random and the win rate plateaus. The usual range is 0.005–0.05. |
| `VF_COEF` | 0.5 | Weight of the critic's loss. | Poor critic, noisy advantages. | Critic dominates the shared encoder and GRU. |

### 4.3 Network

| Parameter | Default | What it controls |
|---|---|---|
| `GRU_HIDDEN_DIM` | 128 | Size of the GRU memory and of the embedding before it. Smaller networks train faster but retain less (e.g. enemies that have left sight range); 64–256 is a reasonable range. |
| `FC_DIM_SIZE` | 128 | Width of the actor and critic heads. |
| `ACTIVATION` | relu | **Not used**; the network always uses ReLU. |

---

## 5. Q-learning concepts

These ideas recur in sections 6–9.

- **Exploration (ε-greedy).** With probability ε a unit takes a random legal action; otherwise its highest-value action. ε decays from `EPS_START`/`EPSILON_START` to `EPS_FINISH`/`EPSILON_FINISH`. Too fast a decay and agents commit to poor strategies; too slow and training data stays mostly random. Exploration is the Q-learning counterpart of IPPO's `ENT_COEF`.
- **Replay buffer.** Stores past rollouts (`BUFFER_SIZE`) and samples `BUFFER_BATCH_SIZE` of them per gradient step. A larger buffer gives more varied, less correlated data and less forgetting, but older (staler) data and more GPU memory (section 10).
- **Target network.** A slowly updated copy of the Q-network used to compute learning targets, which stabilises training. `TARGET_UPDATE_INTERVAL` sets how often it is updated; for `QL_`, `TAU` sets how much (1.0 = full copy, small values such as 0.005 = gradual drift).
- **Reward scale (`REW_SCALE`).** Rewards are multiplied by this before learning (10 restores SMAC's original reward scale). It changes the size of Q-values and losses, not the optimal policy.
- **Greedy evaluation.** Periodically plays test battles with ε = 0. This produces `win_rate` (section 11).

---

## 6. IQL / VDN / QMIX (`QL_`)

`JaxMARL/baselines/QLearning/{iql,vdn,qmix}_rnn.py`, sharing `config/alg/ql_rnn_smax.yaml`. Each unit uses a shared GRU Q-network with a one-hot agent ID appended to its observation.

- **IQL** trains each agent's Q-values independently. It is simple, but teammates' learning makes each agent's environment non-stationary, so the win rate often oscillates.
- **VDN** trains the **sum** of agent Q-values against the team reward.
- **QMIX** combines agent Q-values with a mixing network whose weights come from the global state. It can represent more complex coordination than VDN.

| Parameter | Default | What it controls | Effect / guidance |
|---|---|---|---|
| `QL_NUM_ENVS` | 16 | Parallel battles. | Fewer than IPPO needs: data is reused from the buffer. |
| `QL_NUM_STEPS` | 128 | Steps per env per update; also the length of each stored rollout. | Longer rollouts give the GRU longer sequences; memory scales with it. |
| `QL_BUFFER_SIZE` | 5000 (code: 1500) | Buffer capacity, in rollouts (`BUFFER_SIZE // NUM_ENVS` per environment). | Larger buffers give more varied data and less forgetting. **Main GPU memory cost**: about 0.7 GiB per 1000 on `5m_vs_6m`; 5000 does not fit on a 6 GB GPU. |
| `QL_BUFFER_BATCH_SIZE` | 32 | Rollouts sampled per gradient step. | Larger means smoother gradients and more compute. |
| `QL_HIDDEN_SIZE` | 512 | GRU size of the Q-network. | Smaller trains faster and frees memory for the buffer; larger has more capacity. |
| `QL_MIXER_EMBEDDING_DIM` | 64 | **QMIX only.** Mixing network width. | More capacity to represent how agents' values interact. |
| `QL_MIXER_HYPERNET_HIDDEN_DIM` | 256 | **QMIX only.** Size of the hypernetwork that generates the mixer weights from the global state. | |
| `QL_MIXER_INIT_SCALE` | 0.001 | **QMIX only.** Initial mixer weight scale. | Small values start the mixer close to neutral. |
| `QL_EPS_START` | 1.0 | Initial ε. | |
| `QL_EPS_FINISH` | 0.05 | Final ε. | Higher keeps exploring; may help if agents get stuck. |
| `QL_EPS_DECAY` | 0.1 | Fraction of updates over which ε decays. | 0.1 = random-heavy for the first 10% of training. Raise if learning commits too early. |
| `QL_LR` | 0.00005 | Adam learning rate. | Lower means slower but steadier learning (less oscillation). |
| `QL_LR_LINEAR_DECAY` | False | Linearly decays `QL_LR` to ~0. | Can help late-training stability. |
| `QL_NUM_EPOCHS` | 8 | Gradient steps per update. | More reuse of the buffer per env step; too many overfits recent data. |
| `QL_MAX_GRAD_NORM` | 10 | Gradient clipping. | Lower if loss spikes. |
| `QL_TARGET_UPDATE_INTERVAL` | 10 | Updates between target-network updates. | |
| `QL_TAU` | 1.0 | Fraction of the online network copied into the target at each update. | 1.0 = hard copy (Q-values can jump). For stability try `QL_TAU=0.005` with `QL_TARGET_UPDATE_INTERVAL=1`. |
| `QL_LEARNING_STARTS` | 10000 | Env steps collected before learning begins. | Fills the buffer first. |
| `QL_REW_SCALE` | 10 | Reward multiplier. | Section 5. |
| `QL_TEST_DURING_TRAINING` | True | Enables the greedy evaluation (`win_rate`). | |
| `QL_TEST_INTERVAL` | 0.05 | Fraction of updates between evaluations. | Smaller gives more `win_rate` points. `QL_TEST_INTERVAL` × updates must be ≥ 1. |
| `QL_TEST_NUM_STEPS` | 128 | Steps per evaluation rollout. | SMAX episodes end within 100 steps, so 128 is sufficient; 256 lets each test environment complete two or more battles. |
| `QL_TEST_NUM_ENVS` | 512 (code: 128) | Parallel test battles. | More means a less noisy `win_rate`: the standard error at 50% is about ±0.03 with 256. Costs memory at test time. |

---

## 7. PQN-VDN (`PQN_`)

`JaxMARL/baselines/QLearning/pqn_vdn_rnn.py`. VDN-style team value, but trained like PPO: many parallel envs, **no replay buffer and no target network**, with Q(λ) targets and normalisation layers for stability. Lighter on memory than buffer-based methods, and usually fast.

| Parameter | Default | What it controls | Effect / guidance |
|---|---|---|---|
| `PQN_NUM_ENVS` | 128 | Parallel battles. | Data diversity comes from parallelism instead of a buffer. **Must be divisible by `PQN_NUM_MINIBATCHES`.** |
| `PQN_NUM_STEPS` | 128 | Rollout length per update. | |
| `PQN_MEMORY_WINDOW` | 4 | Earlier rollout steps replayed to warm up the GRU hidden state when learning. | |
| `PQN_HIDDEN_SIZE` | 512 | Width of the dense layers and GRU. | |
| `PQN_NUM_LAYERS` | 2 | Dense layers before the GRU. | |
| `PQN_NORM_INPUT` | True | Batch-normalises observations. | Stabilises learning without a target network. |
| `PQN_NORM_TYPE` | batch_norm | `layer_norm`, `batch_norm` or `none` between layers. | Normalisation is what keeps PQN stable; avoid `none`. |
| `PQN_EPS_START` / `PQN_EPS_FINISH` / `PQN_EPS_DECAY` | same | ε-greedy schedule (decay over a fraction of updates). | |
| `PQN_LR` | 0.00025 | RAdam learning rate. | |
| `PQN_LR_LINEAR_DECAY` | True | Linear decay to ~0. | |
| `PQN_NUM_EPOCHS` | 4 | Passes over each rollout. | Like IPPO's `UPDATE_EPOCHS`. |
| `PQN_NUM_MINIBATCHES` | 16 | Minibatches per epoch (split over envs). | |
| `PQN_MAX_GRAD_NORM` | 1 | Gradient clipping. | |
| `PQN_LAMBDA` | 0.85 | Q(λ) mix of short- and long-horizon returns. | Like IPPO's `GAE_LAMBDA`. Higher uses more real rewards (less bias, more variance). |
| `PQN_REW_SCALE` | 10 | Reward multiplier. | |
| `PQN_TEST_*` | same | Greedy evaluation; same meaning as the `QL_TEST_` settings. | |

---

## 8. TransfQMIX (`TQMIX_`)

`JaxMARL/baselines/QLearning/transf_qmix.py`. Observations are turned into one feature row per unit (allies, enemies, self). Agents are transformers that attend over those units; Q-values for attacking an enemy are computed from that enemy's embedding. The mixer is also a transformer over agents' hidden states and the global state.

| Parameter | Default | What it controls | Effect / guidance |
|---|---|---|---|
| `TQMIX_NUM_ENVS` / `TQMIX_NUM_STEPS` | same | Parallel battles; rollout length. | |
| `TQMIX_N_MINI_UPDATES` | 4 | Gradient steps per update. | |
| `TQMIX_BUFFER_SIZE` | 3000 (code: 1500) | Replay buffer, in rollouts. | Same trade-off and similar memory cost as `QL_BUFFER_SIZE`. |
| `TQMIX_BUFFER_BATCH_SIZE` | 32 | Rollouts per gradient step. | |
| `TQMIX_AGENT_HIDDEN_DIM` | 32 | Transformer embedding size (agents and mixer). | Must be divisible by the number of heads. |
| `TQMIX_AGENT_TRANSF_NUM_LAYERS` / `_NUM_HEADS` / `_DIM_FF` | same | Agent transformer depth, attention heads, feed-forward width. | |
| `TQMIX_MIXER_TRANSF_NUM_LAYERS` / `_NUM_HEADS` / `_DIM_FF` | same | Mixer transformer. | |
| `TQMIX_AGENT_INIT_SCALE` / `TQMIX_MIXER_INIT_SCALE` | same | Initial weight scales. | |
| `TQMIX_USE_FAST_ATTENTION` | True | Performer-style approximate attention. | Set to False here: True requires an additional import path, and exact attention is inexpensive with about 11 units. |
| `TQMIX_SCALE_INPUTS` | True | Batch-normalises per-unit features. | |
| `TQMIX_EMBEDDER_USE_RELU` | True | ReLU on the unit embeddings. | |
| `TQMIX_EPSILON_START` / `_FINISH` | same | ε-greedy range. | |
| `TQMIX_EPSILON_ANNEAL_TIME` | 100000 | ε decays linearly over this many steps **per env** (× 16 envs = 1.6M total env steps). | |
| `TQMIX_LR` | 0.005 | Adam learning rate. | High for a Q-learner; reduce it if the loss diverges (a short test run reached losses near 1e5). |
| `TQMIX_LR_DECAY_TYPE` | exp | `exp`, `cos` or `linear` decay. | `exp`: LR × (1 − rate)^step. |
| `TQMIX_LR_EXP_DECAY_RATE` | 0.00002 | Decay per gradient step for `exp`. | Over ~15,600 gradient steps here, LR falls to about 73% of its start. |
| `TQMIX_LR_WARMUP` | 10 | Warm-up updates for `cos` only. | |
| `TQMIX_EPS_ADAM` | 1e-10 | Adam's numerical-stability term. | |
| `TQMIX_MAX_GRAD_NORM` | 1 | Gradient clipping. | |
| `TQMIX_TARGET_UPDATE_INTERVAL` | 10 | Updates between hard target-network copies. | |
| `TQMIX_TD_LAMBDA_LOSS` / `TQMIX_TD_LAMBDA` | same | Use TD(λ) targets instead of one-step targets. | TD(λ) propagates the end-of-battle win reward faster. |
| `TQMIX_NUM_TEST_EPISODES` | 32 | Greedy test battles (first battle per env counts). | Few battles, so `win_rate` is noisy (±0.09 at 50%). |
| `TQMIX_TEST_INTERVAL` | 100000 | Total env steps between tests. | Must be ≥ `NUM_STEPS` × `NUM_ENVS`. |
| `TQMIX_REW_SCALE` | 10 | Reward multiplier. | |

---

## 9. SHAQ (`SHAQ_`)

`JaxMARL/baselines/QLearning/shaq.py`. Agents are GRU Q-networks as in IQL; the mixer estimates each agent's **Shapley value** (its average marginal contribution to the team) to assign credit.

| Parameter | Default | What it controls | Effect / guidance |
|---|---|---|---|
| `SHAQ_NUM_ENVS` | 8 | Parallel battles. | |
| `SHAQ_NUM_STEPS` | episode limit (100) | Rollout length; JaxMARL uses one full episode. | |
| `SHAQ_BUFFER_SIZE` | 3000 (code: 1500) | Replay buffer, in rollouts. | Memory as `QL_BUFFER_SIZE`, scaled by 100/128 steps. |
| `SHAQ_BUFFER_BATCH_SIZE` | 32 | Rollouts per gradient step. | |
| `SHAQ_AGENT_HIDDEN_DIM` | 256 | Agent GRU size. | |
| `SHAQ_AGENT_INIT_SCALE` | 1.0 | Initial weight scale. | |
| `SHAQ_PARAMETERS_SHARING` | True | One network for all agents (True) or one per agent (False). | False lets units specialise but multiplies parameters and memory by the number of agents. |
| `SHAQ_MIXER_EMBEDDING_DIM` / `_HYPERNET_HIDDEN_DIM` / `_INIT_SCALE` | same | Mixer network sizes and initial scale. | |
| `SHAQ_SAMPLE_SIZE` | 1 | Coalitions sampled per Shapley estimate. | More samples give better credit estimates at more compute (1, 5 or 10 suggested). |
| `SHAQ_LR_ALPHA` | 0.0005 | Learning rate of the mixer's Shapley estimates. | |
| `SHAQ_MANUAL_ALPHA_ESTIMATES` | null | Fixed Shapley weights instead of learned ones. | Leave unset to learn them. |
| `SHAQ_EPSILON_START` / `_FINISH` | same | ε-greedy range. | |
| `SHAQ_EPSILON_ANNEAL_TIME` | 100000 | ε decay length, in steps **per env** (× 8 envs = 800k total env steps). | |
| `SHAQ_LR` | 0.001 | AdamW learning rate for the agents. | |
| `SHAQ_LR_LINEAR_DECAY` | False | Linear decay. | |
| `SHAQ_EPS_ADAM` / `SHAQ_WEIGHT_DECAY_ADAM` | same | AdamW stability term and weight decay. | |
| `SHAQ_MAX_GRAD_NORM` | 10 | Gradient clipping. | |
| `SHAQ_TARGET_UPDATE_INTERVAL` | 200 | Updates between hard target-network copies. | Each update is small here (800 env steps), hence the large interval. |
| `SHAQ_TD_LAMBDA_LOSS` / `SHAQ_TD_LAMBDA` | same | TD(λ) targets. | |
| `SHAQ_NUM_TEST_EPISODES` | 32 | Greedy test battles. | Noisy, as TransfQMIX. |
| `SHAQ_TEST_INTERVAL` | 100000 | Total env steps between tests. | Must be ≥ `NUM_STEPS` × `NUM_ENVS`. |

---

## 10. GPU memory

The development GPU has 6 GB. JAX reserves 75% of GPU memory by default; `simulation.py` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` to allocate on demand instead.

| Algorithm | Main memory cost | If you run out of memory |
|---|---|---|
| `ippo` | Rollout data: `NUM_ENVS` × `NUM_STEPS` × blue units × observation size. **`NUM_STEPS=1024` with 256 envs is about 8× the default.** | Lower `NUM_STEPS` (128) or `NUM_ENVS`. |
| `iql` / `vdn` / `qmix` | Replay buffer: about 0.7 GiB per 1000 `QL_BUFFER_SIZE` on `5m_vs_6m`, plus `QL_TEST_NUM_ENVS` test battles. | Lower `QL_BUFFER_SIZE`, then `QL_HIDDEN_SIZE` or `QL_TEST_NUM_ENVS`. |
| `pqn_vdn` | 128 envs × 512-wide network, no buffer. | Lower `PQN_NUM_ENVS` (keep it divisible by `PQN_NUM_MINIBATCHES`) or `PQN_HIDDEN_SIZE`. |
| `transf_qmix` | Replay buffer of per-unit feature matrices plus global state. | Lower `TQMIX_BUFFER_SIZE`. |
| `shaq` | Replay buffer (100-step rollouts). | Lower `SHAQ_BUFFER_SIZE`; keep `SHAQ_PARAMETERS_SHARING=True`. |

---

## 11. Reading the training metrics

Training prints one line per update and saves every metric to `<run>/train/metrics.csv`.

### `win_rate` and `train_win_rate`

Both are the fraction of finished battles that blue won. A win means every red unit was killed; timeouts (100 steps) and losing all blue units count as losses.

| | `win_rate` | `train_win_rate` |
|---|---|---|
| `ippo` | Training battles, actions **sampled** from the policy. | — |
| `iql` / `vdn` / `qmix` / `pqn_vdn` | **Greedy test** (ε = 0); refreshed only every `TEST_INTERVAL`, constant in between. | Training battles with exploration. **Approximate**: averaged over every step rather than finished battles, so it lags and reads low early. Use only as a trend. |
| `transf_qmix` / `shaq` | **Greedy test**, first battle of each test env. | Training battles with exploration; exact fraction of finished battles. |

- For the Q-learning algorithms, **`win_rate` is the number to report**.
- IPPO's `win_rate` (sampled actions, training battles) is not directly comparable with the others' greedy `win_rate`. A fair comparison needs the same greedy evaluation for every algorithm.
- Noise: with 128 test battles a stable 50% policy measures anywhere in roughly 0.41–0.59. Smooth the curve and compare across seeds rather than reading single points.

### Other metrics

| Metric | Algorithms | Healthy | Warning sign |
|---|---|---|---|
| `entropy` | IPPO | Decreases slowly. | Drops to ~0 early (raise `ENT_COEF`), or never drops (lower it). |
| `approx_kl` | IPPO | Around 0.01 or less. | Large or growing: lower `LR`, `UPDATE_EPOCHS` or `CLIP_EPS`. |
| `clip_frac` | IPPO | About 0.05–0.2. | Near 1: updates too aggressive. Near 0: `LR` may be too low. |
| `value_loss` | IPPO | Decreases, then stabilises. | Exploding: lower `LR` or `MAX_GRAD_NORM`. |
| `loss` | Q-learning | Stays bounded; may rise as rewards are found. | Grows by orders of magnitude: lower the learning rate or `MAX_GRAD_NORM`. |
| `qvals` | IQL / VDN / QMIX / PQN-VDN | Rises with `win_rate`, then levels off. | Continues to rise while `win_rate` does not, indicating overestimation. Use soft target updates (`QL_TAU`) or a lower learning rate. |
| `win_rate` oscillating | Q-learning, especially IQL | Swings within noise around a rising trend. | Repeated rise-and-collapse: lower the learning rate, use soft target updates, enlarge the buffer, or compare with VDN/QMIX (IQL's independence makes it inherently less stable). |

---

## 12. Suggested tuning order

1. **Confirm the pipeline on an easy map** (`MAP_NAME=3m`, `TOTAL_TIMESTEPS` about 2M). `win_rate` should rise clearly for every algorithm.
2. **Fix anything that makes runs too short or too large**:
   - IPPO: `NUM_STEPS=1024` leaves only 30 updates; 128 is standard.
   - Q-learning: if GPU memory is insufficient, reduce the buffer size first.
3. **Switch to `5m_vs_6m`** and raise `TOTAL_TIMESTEPS` (10M–20M or more).
4. **If training is unstable**, lower the learning rate first. Then:
   - IPPO: `UPDATE_EPOCHS`, `CLIP_EPS`.
   - Q-learning: soft target updates, larger buffer.
5. **If the policy gets stuck early**, increase exploration:
   - IPPO: `ENT_COEF`.
   - Q-learning: `EPS_DECAY`, `EPS_FINISH` or `EPSILON_ANNEAL_TIME`.
6. **Change one parameter at a time**, keep everything else (including `TOTAL_TIMESTEPS` and `MAP_NAME`) identical across algorithms, and compare over 3 or more seeds.
