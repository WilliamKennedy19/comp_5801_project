"""Route 3: a decision-tree student, trained by the same DAgger loop as the network student.

This is VIPER (Bastani, Pu & Solar-Lezama, 2018) without its Q-value sample weighting: DAgger
with a decision tree as the student. The tree maps the current observation to an action through
readable threshold rules (e.g. "enemy2_health <= 0.31"). It has no memory, so as an FSM it is a
single-state machine; its value is that the rules can be read.
"""

import pickle
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text


class TreeStudent:
    """DecisionTreeClassifier over observations, acting greedily among the legal actions."""

    def __init__(
        self,
        n_actions: int,
        max_depth: int | None,
        min_samples_leaf: int,
        seed: int,
        feature_names: list[str] | None = None,
        action_names: list[str] | None = None,
    ):
        self.n_actions = n_actions
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.feature_names = feature_names
        self.action_names = action_names or [f"action_{a}" for a in range(n_actions)]
        self.tree: DecisionTreeClassifier | None = None
        self.prior = np.zeros(n_actions)

    def fit(self, data: dict):
        """Refit from scratch on all rows so far (trees can't be trained incrementally)."""
        self.tree = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.seed,
        ).fit(data["obs"].reshape(len(data["obs"]), -1), data["acts"])
        counts = np.bincount(data["acts"], minlength=self.n_actions)
        self.prior = counts / counts.sum()

    def action_scores(self, obs: np.ndarray) -> np.ndarray:
        """Leaf action frequencies per row, over all n_actions (actions never seen score 0)."""
        scores = np.zeros((len(obs), self.n_actions))
        scores[:, self.tree.classes_] = self.tree.predict_proba(obs.reshape(len(obs), -1))
        # Breaks ties (e.g. between legal actions the leaf never saw) towards the expert's common actions
        return scores + 1e-6 * self.prior

    def predict(self, obs: np.ndarray, avail: np.ndarray | None = None) -> np.ndarray:
        scores = self.action_scores(obs)
        if avail is not None:
            scores = np.where(avail.astype(bool), scores, -np.inf)
        return scores.argmax(axis=-1)

    def __call__(self, obs_batch: np.ndarray, avail_batch: np.ndarray) -> np.ndarray:
        """Student interface used by run_policy's episode runner. Keeps each unit's leaf in
        self.state, so replays can show which rule fired."""
        self.state = self.tree.apply(obs_batch.reshape(len(obs_batch), -1))
        return self.predict(obs_batch, avail_batch).astype(np.int32)

    def describe(self) -> str:
        return f"depth {self.tree.get_depth()} | leaves {self.tree.get_n_leaves()}"

    def rules(self) -> str:
        return export_text(
            self.tree,
            feature_names=self.feature_names,
            class_names=[self.action_names[c] for c in self.tree.classes_],
            max_depth=max(self.tree.get_depth(), 1),
        )

    def save(self, stem: Path):
        """Save <stem>.pkl (the fitted tree) and <stem>_rules.txt (its rules as text)."""
        with open(stem.with_suffix(".pkl"), "wb") as f:
            pickle.dump(self, f)
        stem.with_name(f"{stem.name}_rules.txt").write_text(self.rules())
        print(f"Saved tree to {stem.with_suffix('.pkl')} and its rules to {stem.name}_rules.txt")
