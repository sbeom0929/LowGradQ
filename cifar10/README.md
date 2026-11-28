# CIFAR-10

Shared [installation](../README.md#installation) · [data preparation](../docs/DATASETS.md#cifar-10) · [training and resume](../docs/REPRODUCTION.md)

| `--model` | Configuration | Input |
|---|---|---|
| `resnet20` (default) | [configs/resnet20.json](configs/resnet20.json) | 32 × 32 |
| `mobilenetv2` | [configs/mobilenetv2.json](configs/mobilenetv2.json) | 32 × 32 |
| `vgg16` | [configs/vgg16.json](configs/vgg16.json) | 32 × 32 |

From the repository root:

```bash
python tools/prepare_data.py --dataset cifar10 --data-root cifar10/data --download
python -B cifar10/main.py --model resnet20 --device cuda:0 \
  --data-root cifar10/data --output runs/cifar10/resnet20
```

Use `--smoke` without data for a synthetic one-batch check. Each real run requires a new output directory. Configurations are reconstructed starting recipes; paper accuracies have not been remeasured in this release. Training supports CIFAR-10 only.
