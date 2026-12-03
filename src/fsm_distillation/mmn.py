"""FSM extraction with a Moore machine network (Koul, Greydanus & Fern, 2019, sections 3-4).

qbn_fsm.py builds the transition table by quantising the teacher's hidden states as recorded.
Because that memory evolves continuously, the same (state code, observation code) pair can lead
to different next codes, and most pairs are never observed.

Here the two QBNs are inserted into the teacher's GRU, giving a Moore machine network (MMN) with
a discrete memory:

    state code --decode--> h, next state code = encode(h')
    QBN_OBS_INPUT=features:  f = embed(obs) --QBN--> f~, h' = GRU(h, f~)      (as in the paper)
    QBN_OBS_INPUT=raw:       obs --QBN--> o~,            h' = GRU(h, embed(o~))
    action = best legal action of the teacher's Q head on decode(next state code)

Each step depends on the observation only through its code and on the past only through the state
code, so the transitions are a fixed function of (state code, observation code), i.e. an FSM. The
MMN can be fine-tuned (QBNs and teacher weights) to reproduce the teacher's actions along its
trajectories, adapting it to the quantised memory.

Extraction runs the MMN over the demonstration trajectories and records every
(state, symbol) -> state transition and each state's action ranking. During play, a pair not seen
during extraction is computed with the MMN (the same machine, not listed in the table); such steps
are counted as table misses.

Only RNN Q-network teachers (IQL, VDN, QMIX) are supported.
"""

import copy
from collections import Counter

import numpy as np
import torch as th
from safetensors.numpy import load_file
from torch import nn

from qbn_fsm import QBN, action_loss, q_regret, trajectories

RNN_Q_ALGS = ("iql", "vdn", "qmix")


# ---------------------------------------------------------------------------
# The teacher in PyTorch
# ---------------------------------------------------------------------------


class TorchRNNQ(nn.Module):
    """PyTorch port of JaxMARL's RNNQNetwork (Dense -> ReLU -> Flax GRUCell -> Dense)."""

    def __init__(self, weights_path):
        super().__init__()
        w = load_file(str(weights_path))
        get = lambda *key: th.tensor(np.asarray(w[",".join(("params",) + key)]), dtype=th.float32)
        gru = ("ScannedRNN_0", "GRUCell_0")

        obs_dim, hidden = get("Dense_0", "kernel").shape
        n_actions = get("Dense_1", "kernel").shape[1]
        self.embed = nn.Linear(obs_dim, hidden)
        self.gate_i = nn.Linear(hidden, 3 * hidden)  # ir, iz, in (with biases)
        self.gate_h = nn.Linear(hidden, 3 * hidden)  # hr, hz (no bias), hn (bias)
        self.head = nn.Linear(hidden, n_actions)

        with th.no_grad():
            # Flax kernels are (in, out); PyTorch weights are (out, in).
            self.embed.weight.copy_(get("Dense_0", "kernel").T)
            self.embed.bias.copy_(get("Dense_0", "bias"))
            self.head.weight.copy_(get("Dense_1", "kernel").T)
            self.head.bias.copy_(get("Dense_1", "bias"))
            self.gate_i.weight.copy_(th.cat([get(*gru, g, "kernel").T for g in ("ir", "iz", "in")]))
            self.gate_i.bias.copy_(th.cat([get(*gru, g, "bias") for g in ("ir", "iz", "in")]))
            self.gate_h.weight.copy_(th.cat([get(*gru, g, "kernel").T for g in ("hr", "hz", "hn")]))
            self.gate_h.bias.copy_(th.cat([th.zeros(2 * hidden), get(*gru, "hn", "bias")]))
        self.hidden_dim = hidden

    def features(self, obs: th.Tensor) -> th.Tensor:
        """Return the features f_t of an observation (Dense -> ReLU), the GRU's input."""
        return th.relu(self.embed(obs))

    def step(self, h: th.Tensor, obs: th.Tensor) -> th.Tensor:
        """One step from an observation: features, then the GRU."""
        return self.gru(h, self.features(obs))

    def gru(self, h: th.Tensor, features: th.Tensor) -> th.Tensor:
        """One GRU step using the Flax GRUCell equations."""
        ir, iz, in_ = self.gate_i(features).chunk(3, dim=-1)
        hr, hz, hn = self.gate_h(h).chunk(3, dim=-1)
        r, z = th.sigmoid(ir + hr), th.sigmoid(iz + hz)
        n = th.tanh(in_ + r * hn)
        return (1 - z) * n + z * h

    def q(self, h: th.Tensor) -> th.Tensor:
        return self.head(h)


class ExpertQ:
    """The original teacher's Q-values as soft targets (QBN_Q_TEMPERATURE > 0).

    Keeps a frozen copy of the teacher, taken before fine-tuning. Q-values are divided by `scale`,
    the median gap between the best and second-best legal action on the training rows, so a
    temperature of 1 corresponds to a typical gap: the second-best action then receives e^-1 of the
    best action's weight on a typical row (e^-3.3 at temperature 0.3).
    """

    def __init__(self, expert: "TorchRNNQ", train_seqs: dict):
        self.teacher = copy.deepcopy(expert).eval().requires_grad_(False)
        self.scale = 1.0
        q = self._unroll(train_seqs)
        legal = train_seqs["avail"] & train_seqs["mask"].unsqueeze(-1)
        top2 = q.masked_fill(~legal, -1e9).topk(2, dim=-1).values
        rows = train_seqs["mask"] & (legal.sum(-1) >= 2)
        gaps = (top2[..., 0] - top2[..., 1])[rows]
        self.scale = max(float(gaps.median()), 1e-6) if gaps.numel() else 1.0

    @th.no_grad()
    def _unroll(self, seqs: dict, batch_size: int = 1024) -> th.Tensor:
        out = []
        for s in range(0, seqs["obs"].shape[0], batch_size):
            obs = seqs["obs"][s : s + batch_size]
            h = th.zeros(obs.shape[0], self.teacher.hidden_dim, device=obs.device)
            qs = []
            for t in range(obs.shape[1]):
                h = self.teacher.step(h, obs[:, t])
                qs.append(self.teacher.q(h))
            out.append(th.stack(qs, dim=1))
        return th.cat(out) / self.scale

    def attach(self, seqs: dict) -> dict:
        """Add seqs["expert_q"] (N, T, A), the teacher's scaled Q-values along each trajectory. The
        teacher follows the trajectory's own observations, as when it produced the labels."""
        seqs["expert_q"] = self._unroll(seqs)
        return seqs

    @th.no_grad()
    def rows(self, hidden: np.ndarray, device) -> np.ndarray:
        """Return scaled Q-values for flat demonstration rows, from the recorded hidden states."""
        h = th.tensor(hidden.reshape(len(hidden), -1), dtype=th.float32, device=device)
        return th.cat([self.teacher.q(c) for c in h.split(65536)]).cpu().numpy() / self.scale


# ---------------------------------------------------------------------------
# Moore machine network
# ---------------------------------------------------------------------------


def masked(q: th.Tensor, avail: th.Tensor) -> th.Tensor:
    return q.masked_fill(~avail, -1e9)


class MMN(nn.Module):
    """The teacher's GRU with a hidden-state QBN and an observation QBN inserted.

    obs_input: what the observation QBN quantises, "features" (the teacher's f_t) or "raw" (o_t).
    """

    def __init__(self, expert: TorchRNNQ, hidden_qbn: QBN, obs_qbn: QBN, obs_input: str = "raw"):
        super().__init__()
        if obs_input not in ("raw", "features"):
            raise ValueError(f"Unknown obs_input {obs_input!r}; expected raw or features")
        self.obs_input = obs_input
        self.expert, self.hidden_qbn, self.obs_qbn = expert, hidden_qbn, obs_qbn

    def start_code(self, n: int, device) -> th.Tensor:
        """Return the state code of the teacher's initial zero memory."""
        return self.hidden_qbn.encode(th.zeros(n, self.expert.hidden_dim, device=device))

    def encode_obs(self, obs: th.Tensor) -> th.Tensor:
        """Return the observation code (the FSM's input symbol) of each observation."""
        return self.obs_qbn.encode(self.expert.features(obs) if self.obs_input == "features" else obs)

    def step_codes(self, state_code: th.Tensor, obs_code: th.Tensor) -> th.Tensor:
        """Return the next state code for (state code, observation code): the FSM's transition function."""
        h = self.hidden_qbn.decoder(state_code)
        o = self.obs_qbn.decoder(obs_code)
        h = self.expert.gru(h, o) if self.obs_input == "features" else self.expert.step(h, o)
        return self.hidden_qbn.encode(h)

    def q(self, state_code: th.Tensor) -> th.Tensor:
        """Return a state's Q-values: the FSM's (Moore) output."""
        return self.expert.q(self.hidden_qbn.decoder(state_code))


# ---------------------------------------------------------------------------
# Trajectories as padded tensors
# ---------------------------------------------------------------------------


def sequences(demos: dict, device) -> dict:
    """Return each (episode, agent) trajectory as a padded row: obs (N, T, D), acts (N, T),
    avail (N, T, A), mask (N, T) and rows (N, T), the demonstration row index (-1 for padding)."""
    trajs = trajectories(demos)
    n, t_max = len(trajs), max(len(r) for r in trajs)
    rows = np.full((n, t_max), -1, dtype=np.int64)
    for i, r in enumerate(trajs):
        rows[i, : len(r)] = r
    mask = rows >= 0
    safe = np.where(mask, rows, 0)
    obs = demos["obs"].reshape(len(demos["obs"]), -1).astype(np.float32)
    return {
        "obs": th.tensor(obs[safe], device=device),
        "acts": th.tensor(demos["acts"][safe].astype(np.int64), device=device),
        "avail": th.tensor(demos["avail"][safe].astype(bool), device=device),
        "mask": th.tensor(mask, device=device),
        "rows": rows,
    }


def select(seqs: dict, idx) -> dict:
    return {k: v[idx] for k, v in seqs.items() if k != "rows"}


@th.no_grad()
def check_port(expert: TorchRNNQ, seqs: dict, demos: dict) -> float:
    """Return the fraction of demonstration rows on which the PyTorch teacher, replaying the
    recorded observations, selects the recorded action. Values below about 1.0 indicate that the
    port does not match the JAX teacher."""
    n = seqs["obs"].shape[0]
    h = th.zeros(n, expert.hidden_dim, device=seqs["obs"].device)
    correct = total = 0
    for t in range(seqs["obs"].shape[1]):
        h = expert.step(h, seqs["obs"][:, t])
        pred = masked(expert.q(h), seqs["avail"][:, t]).argmax(-1)
        m = seqs["mask"][:, t]
        correct += (pred == seqs["acts"][:, t])[m].sum().item()
        total += m.sum().item()
    return correct / max(total, 1)


def unroll(mmn: MMN, batch: dict):
    """Run the MMN along a batch of trajectories, with observations from the demonstrations.
    Returns (masked Q-values (N, T, A), state codes before each step (N, T, k), state codes after
    each step (N, T, k), observation codes (N, T, k_obs))."""
    n, t_max = batch["obs"].shape[:2]
    code = mmn.start_code(n, batch["obs"].device)
    qs, before, after, obs_codes = [], [], [], []
    for t in range(t_max):
        o_code = mmn.encode_obs(batch["obs"][:, t])
        nxt = mmn.step_codes(code, o_code)
        qs.append(masked(mmn.q(nxt), batch["avail"][:, t]))
        before.append(code)
        after.append(nxt)
        obs_codes.append(o_code)
        code = nxt
    stack = lambda xs: th.stack(xs, dim=1)
    return stack(qs), stack(before), stack(after), stack(obs_codes)


@th.no_grad()
def mmn_metrics(mmn: MMN, seqs: dict, batch_size: int = 1024) -> dict:
    """Return how often the MMN, using its own discrete memory, selects the teacher's action
    ("accuracy") and, when seqs contain "expert_q", the mean teacher Q-value forgone ("q_regret", in
    units of the typical Q gap; 0 means every choice is valued as highly as the teacher's own)."""
    correct = total = regret = 0.0
    for s in range(0, seqs["obs"].shape[0], batch_size):
        batch = select(seqs, slice(s, s + batch_size))
        q, *_ = unroll(mmn, batch)
        m = batch["mask"]
        choice = q.argmax(-1)
        correct += (choice == batch["acts"])[m].sum().item()
        total += m.sum().item()
        if "expert_q" in batch:
            regret += q_regret(choice, batch["expert_q"], batch["avail"])[m].sum().item()
    out = {"accuracy": correct / max(total, 1)}
    if "expert_q" in seqs:
        out["q_regret"] = regret / max(total, 1)
    return out


def mmn_accuracy(mmn: MMN, seqs: dict, batch_size: int = 1024) -> float:
    return mmn_metrics(mmn, seqs, batch_size)["accuracy"]


def val_metrics(mmn: MMN, val: dict) -> dict:
    """mmn_metrics on the validation trajectories, with the names used in the training history."""
    out = mmn_metrics(mmn, val)
    return {"val_mmn_accuracy": out["accuracy"],
            **({"val_q_regret": out["q_regret"]} if "q_regret" in out else {})}


def finetune(mmn: MMN, train: dict, val: dict, epochs: int, batch_size: int, lr: float,
             prefix: str = "MMN fine-tune", on_epoch=None, temperature: float = 0.0,
             optimiser: th.optim.Optimizer | None = None, max_grad_norm: float | None = None) -> dict:
    """Train the whole MMN, through the straight-through quantisers, to reproduce the teacher's
    actions, so that the teacher's weights adapt to the discrete memory. The loss is masked
    cross-entropy to the teacher's action, or, with temperature > 0 (and train["expert_q"] from
    ExpertQ.attach), cross-entropy to the teacher's softmaxed Q-values (see action_loss).

    Safeguards against divergence:
      - gradients are clipped to max_grad_norm (None or <= 0: no clipping);
      - a batch with a non-finite loss or gradient is skipped;
      - if the weights are non-finite at the end of an epoch, the weights and optimiser state from
        the start of that epoch are restored.

    Args:
        optimiser: an existing optimiser over mmn.parameters() to continue with (QBN DAgger keeps
            one across rounds). None creates a new Adam optimiser with learning rate lr.

    on_epoch(epoch, metrics) is called after every epoch with "train_ce", "val_mmn_accuracy",
    "grad_norm" (mean gradient norm before clipping), "skipped_steps", "restored" and, when val
    contains "expert_q", "val_q_regret".

    Returns:
        dict: the final epoch's metrics.
    """
    if optimiser is None:
        optimiser = th.optim.Adam(mmn.parameters(), lr=lr)
    params = [p for p in mmn.parameters() if p.requires_grad]
    clip = max_grad_norm if max_grad_norm and max_grad_norm > 0 else float("inf")
    n = train["obs"].shape[0]
    last = {}
    for epoch in range(1, epochs + 1):
        # Snapshot to restore if this epoch leaves the weights non-finite.
        weights = {k: v.detach().clone() for k, v in mmn.state_dict().items()}
        opt_state = copy.deepcopy(optimiser.state_dict())
        mmn.train()
        total, rows, skipped, norms = 0.0, 0, 0, []
        for idx in th.randperm(n, device=train["obs"].device).split(batch_size):
            batch = select(train, idx)
            q, *_ = unroll(mmn, batch)
            m = batch["mask"]
            expert_q = batch["expert_q"][m] if "expert_q" in batch else None
            loss = action_loss(q[m], batch["acts"][m], batch["avail"][m], expert_q, temperature)
            if not th.isfinite(loss):
                skipped += 1
                continue
            optimiser.zero_grad()
            loss.backward()
            norm = th.nn.utils.clip_grad_norm_(params, clip)
            if not th.isfinite(norm):
                optimiser.zero_grad()
                skipped += 1
                continue
            optimiser.step()
            norms.append(norm.item())
            total += loss.item() * len(idx)
            rows += len(idx)
        restored = not all(th.isfinite(p).all() for p in mmn.parameters())
        if restored:
            mmn.load_state_dict(weights)
            optimiser.load_state_dict(opt_state)
        mmn.eval()
        last = {"train_ce": total / rows if rows else float("nan"), **val_metrics(mmn, val),
                "grad_norm": float(np.mean(norms)) if norms else float("nan"),
                "skipped_steps": skipped, "restored": restored}
        if on_epoch:
            on_epoch(epoch, last)
        print(f"{prefix} epoch {epoch:3d} | train CE {last['train_ce']:.4f} "
              f"| val MMN accuracy {last['val_mmn_accuracy']:.3f}"
              + (f" | val Q regret {last['val_q_regret']:.3f}" if "val_q_regret" in last else "")
              + f" | grad norm {last['grad_norm']:.2f}"
              + (f" | skipped {skipped} non-finite steps" if skipped else "")
              + (" | weights went non-finite: restored the start of this epoch" if restored else ""))
    return last


# ---------------------------------------------------------------------------
# DAgger for the MMN: the MMN plays, the teacher labels the states reached, and it is retrained
# ---------------------------------------------------------------------------


class MMNStudent:
    """The MMN as a player, used during DAgger before an FSM is extracted. Each agent keeps its
    discrete state code and takes the best legal action of the new state."""

    def __init__(self, mmn: MMN, device):
        self.mmn, self.device = mmn, device
        self.code = None

    def reset(self):
        self.code = None

    @th.no_grad()
    def __call__(self, obs_batch: np.ndarray, avail_batch: np.ndarray) -> np.ndarray:
        n = len(obs_batch)
        obs = th.tensor(obs_batch.reshape(n, -1), dtype=th.float32, device=self.device)
        if self.code is None:
            self.code = self.mmn.start_code(n, self.device)
        self.code = self.mmn.step_codes(self.code, self.mmn.encode_obs(obs))
        avail = th.tensor(np.asarray(avail_batch, dtype=bool), device=self.device)
        return masked(self.mmn.q(self.code), avail).argmax(-1).cpu().numpy().astype(np.int32)


@th.no_grad()
def rollout_stats(mmn: MMN, seqs: dict, batch_size: int = 1024) -> dict:
    """Return statistics for newly collected trajectories, before training on them: agreement
    with the teacher's labels (on-policy accuracy and, with "expert_q", Q-value forgone) and the
    number of distinct state codes and observation symbols visited."""
    correct = total = regret = 0.0
    states, symbols = set(), set()
    for s in range(0, seqs["obs"].shape[0], batch_size):
        batch = select(seqs, slice(s, s + batch_size))
        q, _, after, o_codes = unroll(mmn, batch)
        m = batch["mask"]
        choice = q.argmax(-1)
        correct += (choice == batch["acts"])[m].sum().item()
        total += m.sum().item()
        if "expert_q" in batch:
            regret += q_regret(choice, batch["expert_q"], batch["avail"])[m].sum().item()
        mask = m.cpu().numpy()
        for codes, seen in ((after, states), (o_codes, symbols)):
            seen.update(key(c) for c in codes.round().to(th.int8).cpu().numpy()[mask])
    out = {"on_policy_accuracy": correct / max(total, 1), "states_visited": len(states),
           "symbols_visited": len(symbols)}
    if "expert_q" in seqs:
        out["on_policy_q_regret"] = regret / max(total, 1)
    return out


# ---------------------------------------------------------------------------
# FSM extraction
# ---------------------------------------------------------------------------


def key(code) -> bytes:
    return np.asarray(code, dtype=np.int8).tobytes()


@th.no_grad()
def extract(mmn: MMN, seqs: dict, n_actions: int, batch_size: int = 1024) -> dict:
    """Run the MMN over the trajectories and list its states, symbols and transitions.

    Returns:
        dict: "state_codes" (S, k) int8 with the start state first, "obs_codes" (O, k_obs),
            "table" {(state, symbol): next state}, "visits" {(state, symbol): count},
            "q" (S, A) each state's Q-values, "action_counts" (S, A) the MMN's legal actions per
            state, and "determinism" (1.0 by construction; verified).
    """
    device = seqs["obs"].device
    start = mmn.start_code(1, device)
    states, obs_syms = {key(start.cpu().numpy()[0]): 0}, {}
    state_codes, obs_codes = [start.cpu().numpy()[0].astype(np.int8)], []
    next_counts, action_counts = {}, Counter()
    events = []  # (trajectory index, state, symbol, next state) for each step, in visit order.

    def state_id(code):
        k = key(code)
        if k not in states:
            states[k] = len(states)
            state_codes.append(np.asarray(code, dtype=np.int8))
        return states[k]

    def obs_id(code):
        k = key(code)
        if k not in obs_syms:
            obs_syms[k] = len(obs_syms)
            obs_codes.append(np.asarray(code, dtype=np.int8))
        return obs_syms[k]

    for s in range(0, seqs["obs"].shape[0], batch_size):
        batch = select(seqs, slice(s, s + batch_size))
        q, before, after, o_codes = unroll(mmn, batch)
        m = batch["mask"].cpu().numpy()
        acts = q.argmax(-1).cpu().numpy()
        before, after, o_codes = (x.round().to(th.int8).cpu().numpy() for x in (before, after, o_codes))
        for i, t in zip(*np.nonzero(m)):
            pair = (state_id(before[i, t]), obs_id(o_codes[i, t]))
            nxt = state_id(after[i, t])
            events.append((s + i, pair[0], pair[1], nxt))
            next_counts.setdefault(pair, Counter())[nxt] += 1
            action_counts[(nxt, int(acts[i, t]))] += 1

    table = {p: c.most_common(1)[0][0] for p, c in next_counts.items()}
    visits = {p: sum(c.values()) for p, c in next_counts.items()}
    agreeing = sum(c.most_common(1)[0][1] for c in next_counts.values())
    codes = np.stack(state_codes)
    counts = np.zeros((len(codes), n_actions), dtype=np.int64)
    for (st, a), c in action_counts.items():
        counts[st, a] = c
    q_all = mmn.q(th.tensor(codes, dtype=th.float32, device=device)).cpu().numpy()
    return {
        "state_codes": codes,
        "obs_codes": np.stack(obs_codes),
        "table": table,
        "visits": visits,
        "q": q_all,
        "action_counts": counts,
        "determinism": agreeing / max(sum(visits.values()), 1),
        "events": np.array(events, dtype=np.int64).reshape(-1, 4),
    }


# ---------------------------------------------------------------------------
# The FSM as a policy
# ---------------------------------------------------------------------------


class MMNPolicy:
    """Plays the extracted FSM with one current state per agent.

    Each step encodes the observation into a symbol, follows the table's transition and takes the
    new state's highest-ranked legal action (by Q-value). A (state, symbol) pair missing from the
    table is computed with the MMN and added to the table; such steps count as misses. "state" is
    each agent's state in the minimised machine (states first reached during play receive new IDs
    after the minimised ones).
    """

    def __init__(self, mmn: MMN, fsm: dict, block: np.ndarray, device):
        self.mmn, self.device = mmn, device
        self.state_codes = list(fsm["state_codes"])
        self.states = {key(c): i for i, c in enumerate(self.state_codes)}
        self.obs_syms = {key(c): i for i, c in enumerate(fsm["obs_codes"])}
        self.obs_codes = list(fsm["obs_codes"])
        self.table = dict(fsm["table"])
        self.ranked = [np.argsort(-q, kind="stable") for q in fsm["q"]]
        self.block = list(block)
        self.n_blocks = int(block.max()) + 1
        self.start = 0
        self.raw = None
        self.state = None
        self.steps = self.misses = 0

    def reset(self):
        self.raw = self.state = None

    def _symbol(self, code: np.ndarray) -> int:
        k = key(code)
        if k not in self.obs_syms:
            self.obs_syms[k] = len(self.obs_codes)
            self.obs_codes.append(code.astype(np.int8))
        return self.obs_syms[k]

    @th.no_grad()
    def _add_state(self, code: np.ndarray) -> int:
        k = key(code)
        if k not in self.states:
            self.states[k] = len(self.state_codes)
            self.state_codes.append(code.astype(np.int8))
            q = self.mmn.q(th.tensor(code[None], dtype=th.float32, device=self.device))[0]
            self.ranked.append(np.argsort(-q.cpu().numpy(), kind="stable"))
            self.block.append(self.n_blocks)
            self.n_blocks += 1
        return self.states[k]

    @th.no_grad()
    def step(self, obs_batch: np.ndarray, avail_batch: np.ndarray, valid: np.ndarray | None = None):
        n = len(obs_batch)
        valid = np.ones(n, dtype=bool) if valid is None else valid
        obs_t = th.tensor(obs_batch.reshape(n, -1), dtype=th.float32, device=self.device)
        o_codes = self.mmn.encode_obs(obs_t).round().to(th.int8).cpu().numpy()
        if self.raw is None:
            self.raw = np.full(n, self.start)

        symbols = np.array([self._symbol(c) for c in o_codes])
        nxt = np.array([self.table.get((s, o), -1) for s, o in zip(self.raw, symbols)])
        miss = (nxt < 0) & valid
        nxt[(nxt < 0) & ~valid] = self.raw[(nxt < 0) & ~valid]  # padding rows: keep the current state
        if miss.any():
            s_codes = th.tensor(np.stack([self.state_codes[s] for s in self.raw[miss]]),
                                dtype=th.float32, device=self.device)
            new = self.mmn.step_codes(s_codes, th.tensor(o_codes[miss], dtype=th.float32, device=self.device))
            new = new.round().to(th.int8).cpu().numpy()
            for j, i in enumerate(np.flatnonzero(miss)):
                nxt[i] = self._add_state(new[j])
                self.table[(int(self.raw[i]), int(symbols[i]))] = int(nxt[i])
        self.steps += int(valid.sum())
        self.misses += int(miss.sum())
        self.raw = nxt
        self.state = np.array([self.block[s] for s in nxt])
        return np.array([next(a for a in self.ranked[s] if avail[a]) if avail.any() else 0
                         for s, avail in zip(nxt, avail_batch)], dtype=np.int32)

    def __call__(self, obs_batch: np.ndarray, avail_batch: np.ndarray) -> np.ndarray:
        """Student interface used by the episode runner."""
        return self.step(obs_batch, avail_batch)


def evaluate_offline(policy: MMNPolicy, mmn: MMN, seqs: dict, demos: dict) -> dict:
    """Evaluate on held-out teacher trajectories: teacher-forced accuracy (state from the
    encoded teacher hidden state), closed-loop accuracy (the FSM tracks its own state; misses are
    computed by the MMN) and the table miss rate."""
    device = seqs["obs"].device
    with th.no_grad():
        codes = mmn.hidden_qbn.encode(th.tensor(demos["hidden"].reshape(len(demos["hidden"]), -1),
                                                dtype=th.float32, device=device))
        q = masked(mmn.q(codes), th.tensor(demos["avail"].astype(bool), device=device))
        teacher = (q.argmax(-1).cpu().numpy() == demos["acts"]).mean()

    policy.reset()
    policy.steps = policy.misses = 0
    obs, avail, mask = (seqs[k].cpu().numpy() for k in ("obs", "avail", "mask"))
    correct = 0
    for t in range(obs.shape[1]):
        act = policy.step(obs[:, t], avail[:, t], valid=mask[:, t])
        correct += (act == seqs["acts"][:, t].cpu().numpy())[mask[:, t]].sum()
    policy.reset()
    return {
        "teacher_forced_accuracy": float(teacher),
        "closed_loop_accuracy": float(correct / mask.sum()),
        "table_miss_rate": policy.misses / max(policy.steps, 1),
    }
