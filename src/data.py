"""
Data loading + episodic (N-way K-shot) sampling.

Uses sklearn's bundled `digits` dataset (8x8 grayscale digit images, 10
classes, ~180 examples/class) as a small, fully-offline stand-in for a
real few-shot image classification benchmark.

Classes are split so that TEST_CLASSES are never seen during training at
all (the standard few-shot protocol: meta-test on entirely novel classes).
"""
import numpy as np
from sklearn.datasets import load_digits

TRAIN_CLASSES = [0, 1, 2, 3, 4, 5, 6]
TEST_CLASSES = [7, 8, 9]


def _load_raw():
    data = load_digits()
    X = data.images.reshape(len(data.images), -1).astype(np.float64)  # (N, 64)
    y = data.target
    return X, y


def load_split():
    X, y = _load_raw()

    # Normalize pixel values from [0, 16] to [0, 1]. First training run
    # skipped this and diverged to NaN after ~200 episodes (squared
    # distances between raw-pixel embeddings blew up and overflowed) --
    # see git history / README "Where I got stuck" for the full story.
    X = X / 16.0

    train_mask = np.isin(y, TRAIN_CLASSES)
    test_mask = np.isin(y, TEST_CLASSES)

    return {
        "X_train": X[train_mask],
        "y_train": y[train_mask],
        "X_test": X[test_mask],
        "y_test": y[test_mask],
    }


class EpisodeSampler:
    """Samples N-way K-shot episodes: for N randomly chosen classes, pick
    K support examples and Q query examples per class."""

    def __init__(self, X: np.ndarray, y: np.ndarray, seed: int = 0):
        self.X = X
        self.y = y
        self.classes = sorted(set(y.tolist()))
        self.by_class = {c: np.where(y == c)[0] for c in self.classes}
        self.rng = np.random.default_rng(seed)

    def sample_episode(self, n_way: int, k_shot: int, n_query: int):
        n_way = min(n_way, len(self.classes))
        episode_classes = self.rng.choice(self.classes, size=n_way, replace=False)

        support_X, support_y, query_X, query_y = [], [], [], []
        for label_idx, c in enumerate(episode_classes):
            idxs = self.by_class[c]
            needed = k_shot + n_query
            if len(idxs) < needed:
                raise ValueError(
                    f"class {c} has only {len(idxs)} examples, need {needed}"
                )
            chosen = self.rng.choice(idxs, size=needed, replace=False)
            support_idx, query_idx = chosen[:k_shot], chosen[k_shot:]

            support_X.append(self.X[support_idx])
            support_y.append(np.full(k_shot, label_idx))
            query_X.append(self.X[query_idx])
            query_y.append(np.full(n_query, label_idx))

        return {
            "support_X": np.concatenate(support_X),
            "support_y": np.concatenate(support_y),
            "query_X": np.concatenate(query_X),
            "query_y": np.concatenate(query_y),
            "n_way": n_way,
        }
