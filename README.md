# LowGradQ

**Adaptive Gradient Quantization for Low-Bit CNN Training via Kernel Density Estimation-Guided Thresholding and Hardware-Efficient Stochastic Rounding Unit**

Sangbeom Jeong · Seungil Lee · Hyun Kim<br>
**DATE 2025** · [Paper](https://ieeexplore.ieee.org/abstract/document/10992985) · [DOI](https://doi.org/10.23919/DATE64628.2025.10992985) · [Reproduction guide](docs/REPRODUCTION.md) · [Validation](docs/VALIDATION.md)

LowGradQ uses two quantization scales to represent both small gradients and large outliers during CNN training. Optimal threshold search (OTS) selects the split within a range informed by gradient-distribution analysis.

This repository provides the maintained PyTorch implementation of **DAGQ + OTS with PyTorch stochastic rounding**, corresponding to the paper's **Ours** software path. It includes CIFAR-10 and ImageNet model definitions, explicit training configurations, checkpoint evaluation and resume, and CPU/GPU checks.

<p align="center">
  <img src="docs/assets/framework.jpg" width="680" alt="LowGradQ framework: optimal threshold search, dual-scale gradient quantization, and stochastic rounding">
</p>

*Paper framework. This release uses PyTorch random numbers; the RLSRU hardware block shown in the diagram is not implemented by the maintained runner.*

## Reproduction status

The current release is a runnable, tested reconstruction of the software implementation. **The paper's final accuracies have not been remeasured with this release.** The supplied configurations are starting recipes recovered from the paper and retained code; no complete run-to-result record or pretrained checkpoints is distributed. The RLSRU variant (**Ours\***), RTL synthesis, and hardware resource results are outside the supported release. See [method and implementation details](docs/METHOD.md).

Convolutions simulate 8-bit weights/activations and configurable gradient quantization using floating-point tensors. This is a training research implementation, not an integer training kernel or a claim of INT8 memory/speed savings.

## Paper results

Top-1 accuracy (%) transcribed from **Tables II and III** of the supplied paper manuscript. These are reference values, not outputs of the validation suite.

| Dataset | Model | FP32 | Ours: DAGQ + PyTorch SR | Ours*: DAGQ + RLSRU |
|---|---|---:|---:|---:|
| CIFAR-10 | ResNet20 | 92.34 | 92.62 | 92.33 |
| CIFAR-10 | MobileNetV2 | 93.02 | 93.20 | 93.04 |
| CIFAR-10 | VGG16 | 94.27 | 94.61 | 94.29 |
| ImageNet | ResNet18 | 69.76 | 69.94 | 69.50 |
| ImageNet | ResNet34 | 73.30 | 73.79 | 73.11 |
| ImageNet | ResNet50 | 76.14 | 76.65 | 75.85 |
| ImageNet | MobileNetV2 | 72.84 | 73.08 | 72.35 |

The [CSV](results/paper_results.csv) records the source table and marks every row as `paper_transcription_not_remeasured`. Ours* is included for paper context only. Table I is a separate ablation and is not substituted for these results.

## Installation

Tested on Linux with **Python 3.10, PyTorch 2.4.0, torchvision 0.19.0, NumPy 2.2.6**, and NVIDIA RTX 3090 GPUs using CUDA 12.4 wheels. The paper's original environment was PyTorch 2.2 / CUDA 11.8.

```bash
git clone --depth 1 https://github.com/sbeom0929/LowGradQ.git
cd LowGradQ
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e . -c requirements-repro.txt
```

For CPU use, replace `cu124` with `cpu` in the torch installation command. See the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/#v240) for other wheel variants. A shallow clone avoids downloading large files retained in older repository history.

Check the installation without downloading data:

```bash
python -B cifar10/main.py --model resnet20 --smoke --device cpu
python -B imagenet/main.py --model resnet18 --smoke --device cuda:0
python -B -m unittest discover -s tests -v
```

`--smoke` runs one synthetic training batch and one synthetic evaluation batch at the model's normal input resolution. Its accuracy values have no benchmark meaning. Use `--device cpu` for both commands if no GPU is available.

## CIFAR-10

The download is explicit; training itself never downloads data.

```bash
python tools/prepare_data.py --dataset cifar10 --data-root cifar10/data --download

# Train from scratch with the supplied ResNet20 configuration.
python -B cifar10/main.py --model resnet20 \
  --data-root cifar10/data --device cuda:0 --seed 0 \
  --output runs/cifar10/resnet20_dagq_seed0

# Evaluate the checkpoint produced above.
python -B cifar10/main.py --model resnet20 \
  --data-root cifar10/data --device cuda:0 --evaluate \
  --weights runs/cifar10/resnet20_dagq_seed0/best.pt
```

Choose `--model mobilenetv2` or `--model vgg16` for the other architectures and give each run a new output directory. See [CIFAR-10](cifar10/README.md) for all configurations.

## ImageNet

Obtain ImageNet-1K separately and arrange matching `train/<class>/` and `val/<class>/` directories as described in [dataset preparation](docs/DATASETS.md). No ImageNet images or pretrained weights are bundled.

```bash
python tools/prepare_data.py --dataset imagenet --data-root /path/to/imagenet

python -B imagenet/main.py --model resnet18 \
  --data-root /path/to/imagenet --device cuda:0 --seed 0 \
  --output runs/imagenet/resnet18_dagq_seed0

python -B imagenet/main.py --model resnet18 \
  --data-root /path/to/imagenet --device cuda:0 --evaluate \
  --weights runs/imagenet/resnet18_dagq_seed0/best.pt
```

Also available: `resnet34`, `resnet50`, and `mobilenetv2`. The runner uses one device. Default ImageNet batch size is 256; full-batch GPU memory requirements have not been validated. `--batch-size 16` can make an exploratory run smaller, but changes the training recipe. There is no automatic multi-GPU scaling or gradient accumulation.

## Experiments and checkpoints

| Option | Meaning |
|---|---|
| `--mode fp32` | Disable quantization for a floating-point baseline |
| `--bits 4` / `--bits 6` / `--bits 8` | Set gradient precision; weights and activations remain 8-bit in DAGQ mode |
| `--ots-subset positive` | Default: search on `g >= threshold`, following Algorithm 1 |
| `--ots-subset absolute` | Search on both tails, following a historical software variant |
| `--ots-subset all` | Search on all gradients, following the DAGQ† ablation |
| `--weights PATH` | Initialize or evaluate a compatible local checkpoint |
| `--resume PATH` | Continue an interrupted run with optimizer, scheduler, and RNG state |

Every training run requires a new output directory. It records `run.json`, `metrics.jsonl`, `last.pt`, and `best.pt`. Resume requires the same configuration and CLI overrides as the interrupted run, with a new output directory. See [checkpoint and experiment instructions](docs/REPRODUCTION.md#checkpoints-and-resume).

## Repository layout

| Path | Purpose |
|---|---|
| [`cifar10/`](cifar10/) | CIFAR-10 entry point, three models, and configurations |
| [`imagenet/`](imagenet/) | ImageNet entry point, four models, and configurations |
| [`lowgradq/`](lowgradq/) | Shared quantization, convolution, training, and checkpoint logic |
| [`tools/`](tools/) | Explicit dataset preparation and GPU validation |
| [`tests/`](tests/) | CPU regression tests |
| [`results/`](results/) | Paper reference table and release validation evidence |
| [`docs/`](docs/) | Method, reproduction, data, and validation guides |

## Citation

```bibtex
@inproceedings{jeong2025lowgradq,
  author    = {Sangbeom Jeong and Seungil Lee and Hyun Kim},
  title     = {LowGradQ: Adaptive Gradient Quantization for Low-Bit CNN Training via Kernel Density Estimation-Guided Thresholding and Hardware-Efficient Stochastic Rounding Unit},
  booktitle = {2025 Design, Automation and Test in Europe Conference (DATE)},
  year      = {2025},
  doi       = {10.23919/DATE64628.2025.10992985}
}
```

Citation metadata is also available in [CITATION.cff](CITATION.cff), verified against the [institutional publication record](https://pure.seoultech.ac.kr/en/publications/lowgradq-adaptive-gradient-quantization-for-low-bit-cnn-training-/).

## Acknowledgments and license

The model implementations build on [pytorch-cifar](https://github.com/kuangliu/pytorch-cifar), [pytorch-cifar10-resnet](https://github.com/akamaster/pytorch-cifar10-resnet), and [pytorch-mobilenet-v2](https://github.com/tonylins/pytorch-mobilenet-v2). The existing project [MIT license](LICENSE) is retained; component-specific BSD and Apache notices are included in [licenses/](licenses/NOTICE.md).
