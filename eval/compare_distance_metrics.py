"""Initial Euclidean-vs-cosine comparison on one seed."""
from src.train import train


def run(seed: int = 0):
    euclidean = train(seed=seed, normalize=False, verbose=False)["test_acc"]
    cosine = train(seed=seed, normalize=True, verbose=False)["test_acc"]
    print(f"euclidean={euclidean:.3f}  cosine={cosine:.3f}")
    return {"euclidean": euclidean, "cosine": cosine}


if __name__ == "__main__":
    run()
