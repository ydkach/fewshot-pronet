"""
Trains a ProtoNet via episodic SGD on TRAIN_CLASSES, evaluates on entirely
held-out TEST_CLASSES.
"""
import numpy as np

from src.data import EpisodeSampler, load_split
from src.model import ProtoNet, episode_forward_backward

N_WAY_TRAIN = 5
K_SHOT = 5
N_QUERY = 10
LR = 0.05
N_EPISODES = 500

# Test classes: only 3 available (7, 8, 9), so test episodes are 3-way.
N_WAY_TEST = 3


def train(seed: int = 0, normalize: bool = False, log_every: int = 50, verbose: bool = True):
    split = load_split()
    train_sampler = EpisodeSampler(split["X_train"], split["y_train"], seed=seed)
    test_sampler = EpisodeSampler(split["X_test"], split["y_test"], seed=seed + 1)

    net = ProtoNet(in_dim=64, embed_dim=16, seed=seed)

    losses, accs = [], []
    for episode_i in range(1, N_EPISODES + 1):
        episode = train_sampler.sample_episode(N_WAY_TRAIN, K_SHOT, N_QUERY)
        result = episode_forward_backward(net, episode, normalize=normalize)
        net.W -= LR * result["grad_W"]

        losses.append(result["loss"])
        accs.append(result["acc"])

        if verbose and episode_i % log_every == 0:
            recent_loss = np.mean(losses[-log_every:])
            recent_acc = np.mean(accs[-log_every:])
            print(f"episode {episode_i:4d}  loss={recent_loss:.3f}  train_acc={recent_acc:.3f}")

    test_accs = []
    for _ in range(200):
        episode = test_sampler.sample_episode(N_WAY_TEST, K_SHOT, N_QUERY)
        result = episode_forward_backward(net, episode, normalize=normalize)
        test_accs.append(result["acc"])

    test_acc = float(np.mean(test_accs))
    if verbose:
        print(f"\nHeld-out test accuracy on classes {test_sampler.classes} "
              f"({N_WAY_TEST}-way {K_SHOT}-shot, 200 episodes, normalize={normalize}): {test_acc:.3f}")

    return {"net": net, "test_acc": test_acc, "train_losses": losses, "train_accs": accs}


if __name__ == "__main__":
    train()
