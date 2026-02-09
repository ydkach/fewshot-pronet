"""
Reproduction of Prototypical Networks (Snell, Swersky, Zemel, NeurIPS 2017)
for few-shot classification, implemented with manual (hand-derived)
backprop in numpy -- no autograd framework.

Embed inputs into a metric space, represent each class by the mean
("prototype") of its support examples' embeddings, classify a query by a
softmax over its negative distance to each prototype.

Extension on top of the base reproduction: the paper itself ablates
squared-Euclidean vs. cosine distance and reports Euclidean performing
better. Rather than writing a second distance function (and a second,
separately-error-prone backward pass) to reproduce that ablation, this
implementation adds an optional L2-normalization step before computing
squared Euclidean distance: for unit vectors, ||u - v||^2 = 2 - 2*cos(u, v),
a monotonic function of cosine distance -- so normalize=True reproduces
the *ranking behavior* of cosine distance while reusing the same backward
pass, extended with one additional (also hand-derived, also
gradient-checked) Jacobian term for the normalization step.
"""
import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class ProtoNet:
    """Linear embedding f(x) = W @ x. Kept linear so the backward pass is
    tractable to derive and verify by hand -- see
    tests/test_gradients.py for the finite-difference check this relies
    on for correctness."""

    def __init__(self, in_dim: int, embed_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 1.0 / np.sqrt(in_dim), size=(embed_dim, in_dim))

    def embed_raw(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W.T  # (N, embed_dim)

    @staticmethod
    def _normalize(E: np.ndarray, eps: float = 1e-8):
        norms = np.linalg.norm(E, axis=-1, keepdims=True)
        norms = np.maximum(norms, eps)
        return E / norms, norms


def episode_forward_backward(
    net: ProtoNet,
    episode: dict,
    normalize: bool = False,
    temperature: float = 1.0,
):
    """Runs one episode forward, computes loss/accuracy, and returns the
    gradient dL/dW.

    normalize=False -- paper's primary method (squared Euclidean distance
    on raw embeddings).
    normalize=True  -- L2-normalizes embeddings before computing squared
    Euclidean distance (see module docstring for why this reproduces the
    cosine-distance ablation without a second distance function).
    """
    support_X, support_y = episode["support_X"], episode["support_y"]
    query_X, query_y = episode["query_X"], episode["query_y"]
    n_way = episode["n_way"]

    support_E_raw = net.embed_raw(support_X)
    query_E_raw = net.embed_raw(query_X)

    if normalize:
        support_U, support_norms = net._normalize(support_E_raw)
        query_U, query_norms = net._normalize(query_E_raw)
    else:
        support_U, support_norms = support_E_raw, None
        query_U, query_norms = query_E_raw, None

    prototypes = np.stack(
        [support_U[support_y == c].mean(axis=0) for c in range(n_way)]
    )

    diff = query_U[:, None, :] - prototypes[None, :, :]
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

    dL_dquery_U = np.einsum("qc,qcd->qd", g_dist, 2 * diff)
    dL_dprototypes = np.einsum("qc,qcd->cd", g_dist, -2 * diff)

    dL_dsupport_U = np.zeros_like(support_U)
    for c in range(n_way):
        mask = support_y == c
        k = mask.sum()
        dL_dsupport_U[mask] = dL_dprototypes[c] / k

    def _normalize_backward(dL_dU, U, norms):
        if not normalize:
            return dL_dU
        # d(u)/d(e) = (I - u u^T) / ||e||, applied to incoming gradient
        dot = np.sum(dL_dU * U, axis=-1, keepdims=True)
        return (dL_dU - U * dot) / norms

    dL_dquery_E = _normalize_backward(dL_dquery_U, query_U, query_norms)
    dL_dsupport_E = _normalize_backward(dL_dsupport_U, support_U, support_norms)

    dW = dL_dquery_E.T @ query_X + dL_dsupport_E.T @ support_X

    return {"loss": loss, "acc": acc, "grad_W": dW}
