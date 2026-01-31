"""Finite-difference check for the hand-derived ProtoNet gradient."""
import numpy as np

from src.model import ProtoNet, episode_forward_backward


def _toy_episode(n_way=3, k_shot=2, n_query=2, in_dim=6, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "support_X": rng.normal(size=(n_way * k_shot, in_dim)),
        "support_y": np.repeat(np.arange(n_way), k_shot),
        "query_X": rng.normal(size=(n_way * n_query, in_dim)),
        "query_y": rng.integers(0, n_way, size=n_way * n_query),
        "n_way": n_way,
    }


def _numerical_grad_W(net, episode, eps=1e-5):
    grad = np.zeros_like(net.W)
    it = np.nditer(net.W, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        original = net.W[idx]
        net.W[idx] = original + eps
        loss_plus = episode_forward_backward(net, episode)["loss"]
        net.W[idx] = original - eps
        loss_minus = episode_forward_backward(net, episode)["loss"]
        net.W[idx] = original
        grad[idx] = (loss_plus - loss_minus) / (2 * eps)
    return grad


def test_analytic_gradient_matches_finite_difference():
    net = ProtoNet(in_dim=6, embed_dim=4, seed=1)
    episode = _toy_episode()
    analytic = episode_forward_backward(net, episode)["grad_W"]
    numerical = _numerical_grad_W(net, episode)
    max_abs_diff = np.max(np.abs(analytic - numerical))
    rel_diff = max_abs_diff / (np.max(np.abs(numerical)) + 1e-8)
    assert rel_diff < 1e-3
