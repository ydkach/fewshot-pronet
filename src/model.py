"""
Reproduction of Prototypical Networks (Snell, Swersky, Zemel, NeurIPS 2017)
for few-shot classification, implemented with manual (hand-derived)
backprop in numpy -- no autograd framework.

Embed inputs into a metric space, represent each class by the mean
("prototype") of its support examples' embeddings, classify a query by a
softmax over its negative distance to each prototype.
"""
import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class ProtoNet:
    """Linear embedding f(x) = W @ x."""

    def __init__(self, in_dim: int, embed_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 1.0 / np.sqrt(in_dim), size=(embed_dim, in_dim))

    def embed_raw(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W.T


def episode_forward_backward(net: ProtoNet, episode: dict, temperature: float = 1.0):
    support_X, support_y = episode["support_X"], episode["support_y"]
    query_X, query_y = episode["query_X"], episode["query_y"]
    n_way = episode["n_way"]

    support_E = net.embed_raw(support_X)
    query_E = net.embed_raw(query_X)

    prototypes = np.stack(
        [support_E[support_y == c].mean(axis=0) for c in range(n_way)]
    )

    diff = query_E[:, None, :] - prototypes[None, :, :]
    dists = (diff ** 2).sum(axis=-1)
    logits = -dists / temperature
    probs = _softmax(logits)

    n_q = query_X.shape[0]
    y_onehot = np.zeros_like(probs)
    y_onehot[np.arange(n_q), query_y] = 1.0

    eps = 1e-12
    loss = -np.mean(np.sum(y_onehot * np.log(probs + eps), axis=-1))
    preds = probs.argmax(axis=-1)
    acc = float((preds == query_y).mean())

    g = (probs - y_onehot) / temperature / n_q
    g_dist = -g

    dL_dquery_E = np.einsum("qc,qcd->qd", g_dist, 2 * diff)
    dL_dprototypes = np.einsum("qc,qcd->cd", g_dist, -2 * diff)

    dL_dsupport_E = np.zeros_like(support_E)
    for c in range(n_way):
        mask = support_y == c
        k = mask.sum()
        dL_dsupport_E[mask] = dL_dprototypes[c] / k

    dW = dL_dquery_E.T @ query_X + dL_dsupport_E.T @ support_X

    return {"loss": loss, "acc": acc, "grad_W": dW}
