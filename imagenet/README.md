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

For a data-free check, add `--smoke`; the synthetic batch size is 2. Training defaults to batch size 256 on a single device. Adjust `--batch-size` to fit your GPU memory and record the chosen value when comparing experiments. Evaluate a trained checkpoint with `--evaluate --weights PATH` using the same model and configuration.
