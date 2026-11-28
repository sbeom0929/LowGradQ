# Reproduction guide

## Training workflow

This guide covers training and evaluation with DAGQ, OTS, and PyTorch stochastic rounding for the seven CIFAR-10 and ImageNet architectures. Prepare the dataset, select a model configuration, run training, and evaluate its checkpoint against the [paper-reported results](../results/paper_results.csv).

The commands use the paper's **Ours** software path. See [METHOD.md](METHOD.md) for quantization, threshold selection, and layer coverage.

## Environment

Use the [root installation instructions](../README.md#installation). `requirements-repro.txt` pins the runtime used for release validation. Install a CPU or CUDA PyTorch wheel before installing this package; the dependency constraint accepts either build of the pinned version. Python 3.10 is the validated interpreter. The paper reports PyTorch 2.2 / CUDA 11.8, which is distinct from the maintained release environment.

Commands below run from the repository root. Dataset entry points also work from their own directories, for example `cd cifar10` then `python main.py --model resnet20 --smoke`. The installed `lowgradq-train` command accepts `--config PATH` and the same shared options.

## Configuration reference

The table summarizes the JSON configurations included in this repository.

| Dataset / model | Epochs | Batch | Initial LR | Weight decay | Schedule | OTS mf range |
|---|---:|---:|---:|---:|---|---|
| CIFAR-10 / ResNet20 | 200 | 128 | 0.1 | 0.0001 | milestones 100, 150 | 0.0521–0.0761 |
| CIFAR-10 / MobileNetV2 | 200 | 128 | 0.1 | 0.0005 | cosine | 0.0360–0.0601 |
| CIFAR-10 / VGG16 | 200 | 128 | 0.1 | 0.0005 | cosine | 0.0360–0.0601 |
| ImageNet / ResNet18, 34, 50 | 120 | 256 | 0.1 | 0.0001 | milestones 30, 60, 90 | 0.0280–0.0601 |
| ImageNet / MobileNetV2 | 120 | 256 | 0.1 | 0.0005 | cosine | 0.0280–0.0601 |

All use SGD with momentum 0.9. Milestone schedules multiply the learning rate by 0.1. OTS searches five threshold candidates, uses the `positive` subset by default, and starts with 8-bit gradients. CIFAR ResNet20 uses ImageNet normalization constants; CIFAR MobileNetV2 and VGG16 use CIFAR normalization. Exact values are specified in each JSON configuration.

Configuration files are organized under [`cifar10/configs/`](../cifar10/configs/) and [`imagenet/configs/`](../imagenet/configs/). Keep the effective configuration with each experiment for comparison.

## Train and compare

Prepare data using [DATASETS.md](DATASETS.md), then:

```bash
python -B cifar10/main.py --model resnet20 --device cuda:0 \
  --data-root cifar10/data --seed 0 --output runs/cifar10/resnet20_dagq_seed0

python -B cifar10/main.py --model resnet20 --device cuda:0 \
  --data-root cifar10/data --seed 0 --mode fp32 \
  --output runs/cifar10/resnet20_fp32_seed0
```

For ImageNet, select a model using `imagenet/main.py`, and point `--data-root` to the parent of `train/` and `val/`. The default ImageNet batch size is 256, and training runs on the device selected by `--device`. Adjust `--batch-size` for available memory and include the chosen value in experiment reports. Use `--smoke` for a synthetic check at batch size 2.

Use `--bits 4` or `--bits 6` for gradient precision experiments. This changes gradient quantization only; convolution weights and activations remain 8-bit. `--mode fp32` disables quantization. `--ots-subset absolute` selects both large tails, and `--ots-subset all` evaluates all gradients. Keep variants and seeds in distinct output directories. For other hyperparameters, copy a JSON config, edit it, and use `--config path/to/config.json`.

`--seed` initializes Python and PyTorch RNGs. For repeatable comparisons, keep the seed, software versions, hardware, and configuration consistent; numerical behavior can vary across devices and CUDA kernels.

## Checkpoints and resume

| File | Contents |
|---|---|
| `run.json` | Effective config, seed, device, data root, torch/CUDA version, input checkpoint, smoke flag |
| `metrics.jsonl` | Training and validation loss, top-1, sample count, epoch, best top-1, smoke flag |
| `last.pt` | Latest completed epoch; model, optimizer, scheduler, effective config, and RNG state |
| `best.pt` | Same checkpoint schema, written when validation top-1 improves |

An existing nonempty output directory is rejected. Evaluate a newly trained checkpoint using its original model, config, and mode:

```bash
python -B cifar10/main.py --model resnet20 --device cuda:0 \
  --data-root cifar10/data --evaluate \
  --weights runs/cifar10/resnet20_dagq_seed0/best.pt
```

To resume a run interrupted **before its configured final epoch**, keep its original configuration, seed, batch size, mode, and precision options. Choose a new output path:

```bash
python -B cifar10/main.py --model resnet20 --device cuda:0 \
  --data-root cifar10/data --seed 0 \
  --resume runs/cifar10/resnet20_dagq_seed0/last.pt \
  --output runs/cifar10/resnet20_dagq_seed0_resumed
```

Resume restores epoch-boundary state; it does not restore a partly completed minibatch. Changing `--epochs` changes the effective config and is rejected for resume. A completed run cannot be extended this way. `--weights` initializes weights without restoring optimizer or scheduler state, and can start a separate experiment.

The loader accepts this runner's checkpoints and compatible raw state dictionaries, including `state_dict` / `net` wrappers and ImageNet key translations. Architecture matching is strict. Use `--weights` for initialization from a compatible local checkpoint.

## Validation and reporting

```bash
python -B -m unittest discover -s tests -v
python -B tools/validate_gpu.py --output runs/validation/gpu.json
# Optional: include a real CIFAR minibatch in the GPU checks.
python -B tools/validate_gpu.py --cifar-root cifar10/data \
  --output runs/validation/gpu_with_cifar.json
```

The validator requires CUDA and uses visible devices. Use `CUDA_VISIBLE_DEVICES=0` to restrict it to one GPU. It creates temporary checkpoints for save/resume checks and removes them afterwards. Existing report files are rejected. See [VALIDATION.md](VALIDATION.md) for the checks and report format.

Keep full training measurements in separate files from [paper_results.csv](../results/paper_results.csv). When comparing results, report the commit, effective config, seed, hardware/software environment, data preparation, initialization, and whether the result is a full benchmark or a diagnostic run.
