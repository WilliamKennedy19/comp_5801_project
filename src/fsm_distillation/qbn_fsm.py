"""Extraction of a finite-state machine from the teacher's recurrent memory.

Follows Koul, Greydanus & Fern (2019), "Learning Finite State Representations of Recurrent
Policy Networks":

1. Quantised bottleneck networks (QBNs) are autoencoders whose bottleneck units take only the
   values -1, 0 and +1. One QBN compresses the teacher's GRU hidden state and another the
   observation, giving each a short discrete code.
2. Each distinct hidden-state code is an FSM state and each distinct observation code an input
   symbol. Replaying the teacher's trajectories yields the transitions
   (state at t-1, symbol at t) -> state at t, and the actions taken in each state.
3. States with the same action and equivalent transitions are merged (Moore-machine
   minimisation), giving a smaller machine with identical behaviour on the observed data.

The result is a Moore machine: the action depends only on the current state. Because SMAX actions
must be legal, each state ranks its actions by how often the teacher used them there and takes the
highest-ranked legal action.
"""

from collections import Counter, defaultdict

import numpy as np
import torch as th
from torch import nn


# ---------------------------------------------------------------------------
# Quantised bottleneck network
# ---------------------------------------------------------------------------


QUANTISERS = ("tanh", "koul")


def ternary(x: th.Tensor, quantiser: str = "tanh") -> th.Tensor:
    """Quantise to {-1, 0, +1} by rounding a bounded activation, with a straight-through gradient
    (the rounding is treated as the identity).

    quantiser: "tanh" uses tanh(x); "koul" uses 1.5 tanh(x) + 0.5 tanh(-3x) (Koul et al., 2019,
    section 4.1), which is flat around x = 0. fsm_ally_env.JaxMMNFSM has the same functions in JAX.
    """
    soft = th.tanh(x)
    if quantiser == "koul":
        soft = 1.5 * soft + 0.5 * th.tanh(-3 * x)
    return soft + (th.round(soft) - soft).detach()


class QBN(nn.Module):
    """Autoencoder with a ternary bottleneck of latent_dim units."""

    def __init__(self, in_dim: int, latent_dim: int, width: int, bounded_output: bool,
                 quantiser: str = "tanh"):
        super().__init__()
        if quantiser not in QUANTISERS:
            raise ValueError(f"Unknown quantiser {quantiser!r}; expected one of {QUANTISERS}")
        self.quantiser = quantiser
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, width), nn.Tanh(), nn.Linear(width, latent_dim)
        )
        decoder = [nn.Linear(latent_dim, width), nn.Tanh(), nn.Linear(width, in_dim)]
        if bounded_output:  # GRU hidden states lie in (-1, 1).
            decoder.append(nn.Tanh())
        self.decoder = nn.Sequential(*decoder)

    def encode(self, x: th.Tensor) -> th.Tensor:
        return ternary(self.encoder(x), self.quantiser)

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.decoder(self.encode(x))


class ActionHead(nn.Module):
    """Predicts the teacher's action from a ternary code, masking illegal actions."""

    def __init__(self, latent_dim: int, n_actions: int, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, width), nn.Tanh(), nn.Linear(width, n_actions))

    def forward(self, code: th.Tensor, avail: th.Tensor) -> th.Tensor:
        return self.net(code).masked_fill(~avail, -1e9)


def action_loss(logits: th.Tensor, acts: th.Tensor, avail: th.Tensor,
                expert_q: th.Tensor | None = None, temperature: float = 0.0) -> th.Tensor:
    """Imitation loss on masked logits (illegal actions at -1e9).

    temperature <= 0 (or no expert_q): cross-entropy to the teacher's action, so all wrong actions
    cost the same. temperature > 0: cross-entropy to softmax(expert_q / temperature) over legal
    actions, so an action's cost increases with the Q-value it forgoes; near-ties share the target.
    expert_q is in units of the typical Q gap (ExpertQ in mmn.py), so temperature is dimensionless.
    """
    if expert_q is None or temperature <= 0:
        return nn.functional.cross_entropy(logits, acts)
    target = th.softmax(expert_q.masked_fill(~avail, -1e9) / temperature, dim=-1)
    return -(target * th.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def q_regret(choice: th.Tensor, expert_q: th.Tensor, avail: th.Tensor) -> th.Tensor:
    """Return, per row, the teacher's best legal Q-value minus its Q-value for the chosen action (>= 0)."""
    best = expert_q.masked_fill(~avail, -1e9).max(dim=-1).values
    return best - expert_q.gather(-1, choice.unsqueeze(-1)).squeeze(-1)


def train_qbn(
    name: str,
    x_train: np.ndarray,
    x_val: np.ndarray,
    latent_dim: int,
    width: int,
    bounded_output: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    device: th.device,
    actions: tuple[dict, dict] | None = None,
    action_weight: float = 0.0,
    on_epoch=None,
    q_targets: tuple[np.ndarray, np.ndarray] | None = None,
    temperature: float = 0.0,
    quantiser: str = "tanh",
) -> tuple[QBN, float, ActionHead | None, dict]:
    """Train a QBN to reconstruct x (mean squared error).

    With action_weight > 0 and actions = (train, val) demonstration dicts ("acts", "avail"), a small
    head also predicts the teacher's action from the code, adding action_weight * cross-entropy to
    the loss. Inputs on which the teacher acts differently then receive different codes. The head
    is discarded after training.

    q_targets = (train, val) arrays of the teacher's Q-values per row (in units of the typical Q
    gap), with temperature > 0, make the head's loss Q-weighted (see action_loss).

    on_epoch(epoch, metrics) is called after every epoch with "train_mse", "val_mse" and, with the
    action head, "train_ce", "val_action_acc" and (with q_targets) "val_q_regret"; metrics are
    printed every 10 epochs.

    Returns:
        tuple: (qbn, validation MSE, action head or None, the head's final validation metrics
        {"val_action_acc", "val_q_regret"}, empty without a head).
    """
    qbn = QBN(x_train.shape[1], latent_dim, width, bounded_output, quantiser).to(device)
    head = None
    params = list(qbn.parameters())
    if action_weight > 0 and actions is not None:
        head = ActionHead(latent_dim, actions[0]["avail"].shape[1]).to(device)
        params += list(head.parameters())
        acts_t = th.tensor(actions[0]["acts"], dtype=th.long, device=device)
        avail_t = th.tensor(actions[0]["avail"], dtype=th.bool, device=device)
        q_t = th.tensor(q_targets[0], dtype=th.float32, device=device) if q_targets is not None else None
    optimiser = th.optim.Adam(params, lr=lr)
    x_train_t = th.tensor(x_train, dtype=th.float32, device=device)

    val_mse, head_metrics = float("nan"), {}
    for epoch in range(1, epochs + 1):
        order = th.randperm(len(x_train_t), device=device)
        total_mse = total_ce = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = x_train_t[idx]
            code = qbn.encode(batch)
            mse = nn.functional.mse_loss(qbn.decoder(code), batch)
            loss = mse
            if head is not None:
                ce = action_loss(head(code, avail_t[idx]), acts_t[idx], avail_t[idx],
                                 q_t[idx] if q_t is not None else None, temperature)
                loss = loss + action_weight * ce
                total_ce += ce.item() * len(batch)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total_mse += mse.item() * len(batch)

        report = epoch % 10 == 0 or epoch == epochs
        if not (report or on_epoch):
            continue
        val_mse = reconstruction_mse(qbn, x_val, device)
        metrics = {"train_mse": total_mse / len(x_train_t), "val_mse": val_mse}
        if head is not None:
            head_metrics = head_accuracy(qbn, head, x_val, actions[1], device,
                                         q_targets[1] if q_targets is not None else None)
            metrics.update({"train_ce": total_ce / len(x_train_t), **head_metrics})
        if on_epoch:
            on_epoch(epoch, metrics)
        if report:
            line = f"{name} QBN epoch {epoch:3d} | train MSE {metrics['train_mse']:.5f} | val MSE {val_mse:.5f}"
            if head is not None:
                line += f" | train CE {metrics['train_ce']:.4f} | val action acc {metrics['val_action_acc']:.3f}"
                if "val_q_regret" in metrics:
                    line += f" | val Q regret {metrics['val_q_regret']:.3f}"
            print(line)
    return qbn, val_mse, head, head_metrics


@th.no_grad()
def head_accuracy(qbn: QBN, head: ActionHead, x: np.ndarray, demos: dict, device: th.device,
                  expert_q: np.ndarray | None = None) -> dict:
    """Return how often the action head, from the code alone, selects the teacher's action
    ("val_action_acc") and, with expert_q, the mean Q-value forgone ("val_q_regret")."""
    x_t = th.tensor(x, dtype=th.float32, device=device)
    avail = th.tensor(demos["avail"], dtype=th.bool, device=device)
    pred = head(qbn.encode(x_t), avail).argmax(dim=1)
    out = {"val_action_acc": float((pred.cpu().numpy() == demos["acts"]).mean())}
    if expert_q is not None:
        q = th.tensor(expert_q, dtype=th.float32, device=device)
        out["val_q_regret"] = float(q_regret(pred, q, avail).mean())
    return out


@th.no_grad()
def reconstruction_mse(qbn: QBN, x: np.ndarray, device: th.device) -> float:
    x_t = th.tensor(x, dtype=th.float32, device=device)
    return nn.functional.mse_loss(qbn(x_t), x_t).item()


@th.no_grad()
def encode(qbn: QBN, x: np.ndarray, device: th.device, batch_size: int = 8192) -> np.ndarray:
    """Ternary codes for each row of x: int8 array (N, latent_dim) with values in {-1, 0, 1}."""
    codes = [
        qbn.encode(th.tensor(x[i : i + batch_size], dtype=th.float32, device=device))
        for i in range(0, len(x), batch_size)
    ]
    return th.cat(codes).round().to(th.int8).cpu().numpy()


class CodeBook:
    """Assigns an integer ID to each distinct code seen in training."""

    def __init__(self, codes: np.ndarray):
        self.codes = np.unique(codes, axis=0)
        self.index = {c.tobytes(): i for i, c in enumerate(self.codes)}

    def __len__(self) -> int:
        return len(self.codes)

    def nearest(self, code: np.ndarray, candidates: np.ndarray | None = None) -> int:
        """Return the ID of the known code (optionally among candidates) differing in the fewest units."""
        ids = np.arange(len(self.codes)) if candidates is None else candidates
        return int(ids[(self.codes[ids] != code).sum(axis=1).argmin()])

    def lookup(self, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids, unseen); codes not seen in training map to the nearest known code."""
        ids = np.empty(len(codes), dtype=np.int64)
        unseen = np.zeros(len(codes), dtype=bool)
        for i, c in enumerate(codes):
            known = self.index.get(c.tobytes())
            if known is None:
                unseen[i] = True
                known = self.nearest(c)
            ids[i] = known
        return ids, unseen


def code_str(code: np.ndarray) -> str:
    """Format a code as a string, e.g. [1, 0, -1] -> "+0-"."""
    return "".join("+" if v > 0 else "-" if v < 0 else "0" for v in code)


# ---------------------------------------------------------------------------
# FSM extraction
# ---------------------------------------------------------------------------


def trajectories(demos: dict) -> list[np.ndarray]:
    """Return the row indices of each (episode, agent) trajectory in time order."""
    unit = demos["episode"].astype(np.int64) * 10_000 + demos["agent"]
    order = np.lexsort((demos["step"], unit))
    breaks = np.flatnonzero(np.diff(unit[order])) + 1
    return np.split(order, breaks)


def build_fsm(
    state_ids: np.ndarray,
    obs_ids: np.ndarray,
    acts: np.ndarray,
    trajs: list[np.ndarray],
    start: int,
    n_states: int,
    n_actions: int,
) -> tuple[dict, dict, np.ndarray, float]:
    """Count transitions and actions along the teacher's trajectories.

    Returns:
        tuple: (table {(state, symbol): next_state} using the most frequent next state;
            visits {(state, symbol): count}; action_counts (n_states, n_actions);
            determinism, the fraction of observed transitions that agree with the table).
    """
    next_counts = defaultdict(Counter)
    action_counts = np.zeros((n_states, n_actions), dtype=np.int64)
    for rows in trajs:
        prev = start
        for r in rows:
            next_counts[(prev, obs_ids[r])][state_ids[r]] += 1
            action_counts[state_ids[r], acts[r]] += 1
            prev = state_ids[r]

    table = {key: counts.most_common(1)[0][0] for key, counts in next_counts.items()}
    visits = {key: sum(counts.values()) for key, counts in next_counts.items()}
    agreeing = sum(counts.most_common(1)[0][1] for counts in next_counts.values())
    return table, visits, action_counts, agreeing / max(sum(visits.values()), 1)


def minimise(table: dict, outputs: np.ndarray) -> np.ndarray:
    """Merge equivalent states of a (partial) Moore machine by partition refinement.

    Two states are equivalent if they output the same action and, for every symbol, either both
    lack a transition or both move to equivalent states.

    Returns:
        np.ndarray: block[state], the ID of the merged state containing it.
    """
    outgoing = defaultdict(list)
    for (s, o), nxt in table.items():
        outgoing[s].append((o, nxt))

    _, block = np.unique(outputs, return_inverse=True)
    while True:
        signatures = {}
        refined = np.array([
            signatures.setdefault(
                (block[s], tuple(sorted((o, block[n]) for o, n in outgoing[s]))), len(signatures)
            )
            for s in range(len(outputs))
        ])
        if len(signatures) == len(np.unique(block)):
            return refined
        block = refined


# ---------------------------------------------------------------------------
# The FSM as a policy
# ---------------------------------------------------------------------------


class FSMPolicy:
    """Runs the extracted FSM with one current state per agent.

    Each step encodes the observation into a symbol, follows the transition from the current
    state and takes the new state's most frequent legal action. An unseen (state, symbol) pair
    follows the state's transition for the most similar known symbol, or keeps the state if it
    has none; both cases count as fallbacks.
    """

    def __init__(
        self,
        table: dict,
        action_counts: np.ndarray,
        start: int,
        obs_qbn: QBN,
        obs_book: CodeBook,
        device: th.device,
    ):
        self.table = table
        self.start = start
        self.obs_qbn = obs_qbn
        self.obs_book = obs_book
        self.device = device

        outgoing = defaultdict(list)
        for (s, o) in table:
            outgoing[s].append(o)
        self.outgoing = {s: np.array(sorted(os)) for s, os in outgoing.items()}

        # Actions per state, most frequent first; the global ranking is the fallback.
        self.ranked = [
            [a for a in np.argsort(-counts, kind="stable") if counts[a] > 0] for counts in action_counts
        ]
        self.global_ranked = list(np.argsort(-action_counts.sum(axis=0), kind="stable"))

        self.state = None
        self.steps = 0
        self.fallbacks = 0

    def reset(self):
        """Start a new episode: each agent returns to the start state on its next step."""
        self.state = None

    def transition(self, s: int, o: int, code: np.ndarray) -> int:
        nxt = self.table.get((s, o))
        self.steps += 1
        if nxt is not None:
            return nxt
        self.fallbacks += 1
        if s not in self.outgoing:
            return s
        return self.table[(s, self.obs_book.nearest(code, self.outgoing[s]))]

    def choose(self, s: int, avail: np.ndarray) -> int:
        for a in self.ranked[s] + self.global_ranked:
            if avail[a]:
                return int(a)
        return int(np.flatnonzero(avail)[0])

    def __call__(self, obs_batch: np.ndarray, avail_batch: np.ndarray) -> np.ndarray:
        """Student interface used by the episode runner."""
        codes = encode(self.obs_qbn, obs_batch.reshape(len(obs_batch), -1), self.device)
        obs_ids, _ = self.obs_book.lookup(codes)
        if self.state is None:
            self.state = np.full(len(obs_batch), self.start)
        for i in range(len(obs_batch)):
            self.state[i] = self.transition(self.state[i], obs_ids[i], codes[i])
        return np.array(
            [self.choose(s, avail) for s, avail in zip(self.state, avail_batch)], dtype=np.int32
        )


# ---------------------------------------------------------------------------
# Offline evaluation on held-out teacher trajectories
# ---------------------------------------------------------------------------


def evaluate_offline(
    policy: FSMPolicy,
    demos: dict,
    state_ids: np.ndarray,
    obs_ids: np.ndarray,
    obs_codes: np.ndarray,
) -> dict[str, float]:
    """Compare the FSM's actions with the teacher's along the teacher's trajectories.

    Args:
        state_ids: each row's FSM state from the teacher's hidden state (after merging).
        obs_ids, obs_codes: each row's observation symbol and code.

    Returns:
        dict: "teacher_forced_accuracy" (state from the teacher's hidden state, measuring only the
            state-to-action rule), "closed_loop_accuracy" (the FSM tracks its own state from the
            observations, as in play) and "fallback_rate" (fraction of closed-loop steps with an
            unseen (state, symbol) pair).
    """
    acts, avail = demos["acts"], demos["avail"]
    teacher = np.array([policy.choose(s, a) for s, a in zip(state_ids, avail)])

    policy.steps = policy.fallbacks = 0
    closed = np.empty(len(acts), dtype=np.int64)
    for rows in trajectories(demos):
        s = policy.start
        for r in rows:
            s = policy.transition(s, obs_ids[r], obs_codes[r])
            closed[r] = policy.choose(s, avail[r])

    return {
        "teacher_forced_accuracy": float((teacher == acts).mean()),
        "closed_loop_accuracy": float((closed == acts).mean()),
        "fallback_rate": policy.fallbacks / max(policy.steps, 1),
    }
