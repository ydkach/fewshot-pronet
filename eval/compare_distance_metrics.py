"""
Reproduces the paper's own distance-metric ablation: trains the same
ProtoNet architecture with normalize=False (squared Euclidean, the
paper's primary method) vs normalize=True (cosine-equivalent) across
multiple random seeds, and reports held-out test accuracy for both.

Run: python -m eval.compare_distance_metrics
"""
import numpy as np

from src.train import train

SEEDS = [0, 1, 2, 3, 4]


def run():
    euclidean_accs = []
    cosine_accs = []

    for seed in SEEDS:
        r_euclid = train(seed=seed, normalize=False, verbose=False)
        r_cosine = train(seed=seed, normalize=True, verbose=False)
        euclidean_accs.append(r_euclid["test_acc"])
        cosine_accs.append(r_cosine["test_acc"])
        print(f"seed {seed}: euclidean={r_euclid['test_acc']:.3f}  "
              f"cosine={r_cosine['test_acc']:.3f}")

    print(f"\nEuclidean: mean={np.mean(euclidean_accs):.3f} "
          f"std={np.std(euclidean_accs):.3f}")
    print(f"Cosine:    mean={np.mean(cosine_accs):.3f} "
          f"std={np.std(cosine_accs):.3f}")

    return {
        "euclidean_accs": euclidean_accs,
        "cosine_accs": cosine_accs,
    }


if __name__ == "__main__":
    run()
