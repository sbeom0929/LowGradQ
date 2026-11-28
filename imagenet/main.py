"""Train/evaluate imagenet using the shared LowGradQ implementation."""
from pathlib import Path
import sys

# Permit `python main.py` from this dataset directory without installation.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lowgradq.train import main as train


def main(argv=None):
    return train(argv, dataset="imagenet")


if __name__ == "__main__":
    main()
