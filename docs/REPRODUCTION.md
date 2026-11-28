# Reproduction guide

## What can be reproduced

The maintained runner supports DAGQ, OTS, and PyTorch stochastic rounding for all seven architectures in the paper's software comparison. It can train from scratch, evaluate compatible checkpoints, and continue interrupted runs. CPU tests and GPU functional checks exercise the implementation; they do not establish the paper's final accuracies.

The released recipes were reconstructed from the supplied manuscript and saved source. A complete mapping from each published result to its final hyperparameters, initial weights, and random seed was not retained. No pretrained checkpoints are distributed. RLSRU, RTL, and hardware synthesis are not implemented in this release. See [METHOD.md](METHOD.md) for the exact scope and changes from the saved implementation.

## Environment

Use the [root installation instructions](../README.md#installation). `requirements-repro.txt` pins the runtime used for release validation. Install a CPU or CUDA PyTorch wheel before installing this package; the dependency constraint accepts either build of the pinned version. Python 3.10 is the validated interpreter. The paper reports PyTorch 2.2 / CUDA 11.8, which is distinct from the maintained release environment.

Commands below run from the repository root. Dataset entry points also work from their own directories, for example `cd cifar10` then `python main.py --model resnet20 --smoke`. The installed `lowgradq-train` command accepts `--config PATH` and the same shared options.

## Starting configurations

| Dataset / model | Epochs | Batch | Initial LR | Weight decay | Schedule | OTS mf range |
|---|---:|---:|---:|---:|---|---|
| CIFAR-10 / ResNet20 | 200 | 128 | 0.1 | 0.0001 | milestones 100, 150 | 0.0521–0.0761 |
| CIFAR-10 / MobileNetV2 | 200 | 128 | 0.1 | 0.0005 | cosine | 0.0360–0.0601 |
| CIFAR-10 / VGG16 | 200 | 128 | 0.1 | 0.0005 | cosine | 0.0360–0.0601 |
| ImageNet / ResNet18, 34, 50 | 120 | 256 | 0.1 | 0.0001 | milestones 30, 60, 90 | 0.0280–0.0601 |
| ImageNet / MobileNetV2 | 120 | 256 | 0.1 | 0.0005 | cosine | 0.0280–0.0601 |

All use SGD with momentum 0.9. Milestone schedules multiply the learning rate by 0.1. OTS searches five threshold candidates, uses the `positive` subset by default, and starts with 8-bit gradients. The original ResNet20 uses ImageNet normalization even on CIFAR-10; its config retains that choice. The other CIFAR models use their saved CIFAR normalization. Exact values and `provenance_note` are in each JSON configuration.

The paper supplies mf examples for CIFAR ResNet20 and ImageNet MobileNetV2. Other mf ranges and optimizer settings come from saved code; these are not authenticated final recipes for each table entry.

## Train and compare

Prepare data using [DATASETS.md](DATASETS.md), then:

```bash
python -B cifar10/main.py --model resnet20 --device cuda:0 \
  --data-root cifar10/data --seed 0 --output runs/cifar10/resnet20_dagq_seed0

python -B cifar10/main.py --model resnet20 --device cuda:0 \
  --data-root cifar10/data --seed 0 --mode fp32 \
  --output runs/cifar10/resnet20_fp32_seed0
```

For ImageNet, select a model using `imagenet/main.py`, and point `--data-root` to the parent of `train/` and `val/`. The default ImageNet batch size is 256. Training is single-device; there is no DDP, mixed precision, or gradient accumulation. Lowering `--batch-size` can reduce memory use, but the resulting run uses a different recipe. The recorded GPU smoke checks use batch size 2 and do not certify memory requirements at batch size 256.

Use `--bits 4` or `--bits 6` for gradient precision experiments. This changes gradient quantization only; convolution weights and activations remain 8-bit. `--mode fp32` disables quantization. `--ots-subset absolute` selects both large tails, and `--ots-subset all` evaluates all gradients. Keep variants and seeds in distinct output directories. For other hyperparameters, copy a JSON config, edit it, and use `--config path/to/config.json`.

`--seed` initializes Python and PyTorch RNGs. CUDA kernels are not forced into a globally deterministic mode, so a seed is not a cross-device or cross-version bitwise reproducibility guarantee.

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

The loader accepts this runner's checkpoints and compatible raw state dictionaries, including historical `state_dict` / `net` wrappers and documented ImageNet key translations. Architecture matching is strict. This compatibility does not supply or authenticate historical checkpoints.

## Validation and reporting

```bash
python -B -m unittest discover -s tests -v
python -B tools/validate_gpu.py --output runs/validation/gpu.json
# Optional: include a real CIFAR minibatch in the GPU checks.
python -B tools/validate_gpu.py --cifar-root cifar10/data \
  --output runs/validation/gpu_with_cifar.json
```

The validator requires CUDA and uses visible devices. Use `CUDA_VISIBLE_DEVICES=0` to restrict it to one GPU. It creates temporary checkpoints for save/resume checks and removes them afterwards. Existing report files are rejected. See [VALIDATION.md](VALIDATION.md) for measured checks and their limitations.

Keep full training measurements in separate files from [paper_results.csv](../results/paper_results.csv). When comparing results, report the commit, effective config, seed, hardware/software environment, data preparation, initialization, and whether the result is a full benchmark or a diagnostic run.
