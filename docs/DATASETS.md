# Dataset preparation

## CIFAR-10

Download the official Python-format dataset explicitly:

```bash
python tools/prepare_data.py --dataset cifar10 --data-root cifar10/data --download
```

The helper uses torchvision's CIFAR-10 download and checksum verification. An existing extracted dataset can be checked without network access:

```bash
python tools/prepare_data.py --dataset cifar10 --data-root /path/to/cifar
```

The data root must contain `cifar-10-batches-py/` with `data_batch_1` through `data_batch_5`, `test_batch`, and `batches.meta`. Training uses all 50,000 training images; validation uses the 10,000 official test images. See the [official dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) for dataset information and terms.

Training does not download data implicitly. The public runner does not support CIFAR-100; the paper's supported CIFAR benchmark here is CIFAR-10.

## ImageNet-1K

Obtain the ILSVRC2012 classification dataset through [ImageNet](https://www.image-net.org/challenges/LSVRC/2012/). Organize both splits into their 1,000 synset directories:

```text
/path/to/imagenet/
├── train/
│   ├── n01440764/  # training images for this class
│   ├── n01443537/
│   └── ...
└── val/
    ├── n01440764/  # validation images for this same class
    ├── n01443537/
    └── ...
```

The original flat validation archive must first be sorted using its official ground-truth labels. This repository does not infer labels from filenames. Both splits must use identical class directory names; `ImageFolder` sorts them to form the same label mapping.

```bash
python tools/prepare_data.py --dataset imagenet --data-root /path/to/imagenet
# If only evaluation data are present:
python tools/prepare_data.py --dataset imagenet --data-root /path/to/imagenet --validation-only
```

This checks class count, nonempty classes, class mapping, and enumerates sample counts. It does not verify image contents or certify that the full official dataset is present. Training reads `train/` and `val/`; evaluation reads only `val/`.

ImageNet inputs are resized to 256 and cropped to 224; training uses random crops and horizontal flips, while validation uses center crops. Mean and standard deviation are specified in each config.

## Storage

Dataset files and new training outputs are ignored by Git. You can store datasets outside the repository and pass their parent directory with `--data-root`. The source checkout and installed wheel do not contain datasets or model weights.
