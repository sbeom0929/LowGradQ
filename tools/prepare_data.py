#!/usr/bin/env python3
"""Explicit CIFAR-10 download/integrity check or ImageNet directory validation."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cifar10", "imagenet"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Opt in to a CIFAR-10 download")
    parser.add_argument("--validation-only", action="store_true", help="Check only the evaluation split")
    args = parser.parse_args(argv)
    if args.download and args.dataset != "cifar10":
        parser.error("ImageNet must be obtained separately; --download supports only CIFAR-10")
    from torchvision import datasets

    splits = ("val",) if args.validation_only else ("train", "val")
    counts = {}
    class_mapping = None
    for split in splits:
        if args.dataset == "cifar10":
            data = datasets.CIFAR10(args.data_root, train=split == "train", download=args.download)
            expected = 50000 if split == "train" else 10000
            if len(data) != expected:
                raise ValueError(f"Expected {expected} CIFAR-10 samples for {split}, found {len(data)}")
        else:
            data = datasets.ImageFolder(args.data_root / split)
            if len(data.classes) != 1000:
                raise ValueError(f"ImageNet {split} needs 1000 nonempty class directories")
            if class_mapping is not None and class_mapping != data.class_to_idx:
                raise ValueError("ImageNet train/val class mappings differ")
            class_mapping = data.class_to_idx
        counts[split] = len(data)
    print(json.dumps(dict(dataset=args.dataset, samples=counts, passed=True,
                          check="CIFAR checksum verification" if args.dataset == "cifar10"
                          else "ImageFolder layout and class mapping; not image-content verification")))


if __name__ == "__main__":
    main()
