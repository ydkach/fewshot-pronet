"""Trains a ProtoNet via episodic SGD and evaluates held-out classes."""
import numpy as np

from src.data import EpisodeSampler, load_split
from src.model import ProtoNet, episode_forward_backward

N_WAY_TRAIN = 5
K_SHOT = 5
N_QUERY = 10
LR = 0.05
N_EPISODES = 500
N_WAY_TEST = 3


def train(seed: int = 0, log_every: int = 50, verbose: bool = True):
    split = load_split()
    train_sampler = EpisodeSampler(split["X_train"], split["y_train"], seed=seed)
    test_sampler = EpisodeSampler(split["X_test"], split["y_test"], seed=seed + 1)
    net = ProtoNet(in_dim=64, embed_dim=16, seed=seed)

    losses, accs = [], []
    for episode_i in range(1, N_EPISODES + 1):
        episode = train_sampler.sample_episode(N_WAY_TRAIN, K_SHOT, N_QUERY)
        result = episode_forward_backward(net, episode)

        if not np.isfinite(result["loss"]) or not np.all(np.isfinite(result["grad_W"])):
            print(f"non-finite values at episode {episode_i}; stopping this run")
            break

        net.W -= LR * result["grad_W"]
        losses.append(result["loss"])
        accs.append(result["acc"])

        if verbose and episode_i % 25 == 0:
            print(
                f"debug episode={episode_i} loss={result['loss']:.3f} "
                f"grad_max={np.max(np.abs(result['grad_W'])):.3f} "
                f"weight_max={np.max(np.abs(net.W)):.3f}"
            )

    test_accs = []
    for _ in range(200):
        episode = test_sampler.sample_episode(N_WAY_TEST, K_SHOT, N_QUERY)
        test_accs.append(episode_forward_backward(net, episode)["acc"])

    test_acc = float(np.mean(test_accs))
    return {"net": net, "test_acc": test_acc, "train_losses": losses, "train_accs": accs}


if __name__ == "__main__":
    train()
