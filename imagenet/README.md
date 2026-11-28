# ImageNet

Shared [installation](../README.md#installation) · [data preparation](../docs/DATASETS.md#imagenet-1k) · [training and resume](../docs/REPRODUCTION.md)

| `--model` | Configuration | Input |
|---|---|---|
| `resnet18` (default) | [configs/resnet18.json](configs/resnet18.json) | 224 × 224 |
| `resnet34` | [configs/resnet34.json](configs/resnet34.json) | 224 × 224 |
| `resnet50` | [configs/resnet50.json](configs/resnet50.json) | 224 × 224 |
| `mobilenetv2` | [configs/mobilenetv2.json](configs/mobilenetv2.json) | 224 × 224 |

From the repository root, with ImageNet arranged into matching train/val class directories:

```bash
python tools/prepare_data.py --dataset imagenet --data-root /path/to/imagenet
python -B imagenet/main.py --model resnet18 --device cuda:0 \
  --data-root /path/to/imagenet --output runs/imagenet/resnet18
```

For a data-free check, add `--smoke`; the synthetic batch size is 2. Full training defaults to batch size 256 on a single device. Its memory requirement has not been validated on a 24 GB GPU; lower `--batch-size` if needed and report the resulting recipe change. No pretrained weights are bundled, and paper accuracy is not certified by this release.
