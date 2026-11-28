# Testing

Run these checks after installation to exercise quantization, model training steps, and checkpoint handling.

## CPU tests

```bash
python -B -m unittest discover -s tests -v
```

The suite covers quantization grids and boundary values, convolution gradients, backpropagation through the seven model architectures, strict checkpoint loading, and training resume. It also checks that existing output directories are protected and that resume uses matching training parameters.

## GPU checks

```bash
python -B tools/validate_gpu.py --output runs/validation/gpu.json
```

The validator checks quantizer outputs against CPU references, convolution forward/backward behavior, optimizer updates for all seven models, and checkpoint save/resume/evaluation. Synthetic inputs use batch size 2 at 32×32 for CIFAR-10 and 224×224 for ImageNet.

To include a minibatch from an existing CIFAR-10 dataset:

```bash
python -B tools/validate_gpu.py --cifar-root cifar10/data \
  --output runs/validation/gpu_with_cifar.json
```

The real-data check exercises backward propagation and an optimizer step with two training examples. The report records each check's outcome, input dimensions, source hashes, device information, and runtime versions. The optional real-data check is marked as skipped when `--cifar-root` is omitted. Use a new report filename for each run.

The validator uses visible CUDA devices. Set `CUDA_VISIBLE_DEVICES=0` to run on one GPU. Temporary checkpoints created for the resume checks are removed automatically.

## Benchmark evaluation

Use the [reproduction guide](REPRODUCTION.md) to train a model and evaluate its checkpoint on the full dataset split. Record its configuration, seed, environment, and validation top-1 alongside the [paper-reported reference values](../results/paper_results.csv). Synthetic smoke metrics are labeled `smoke: true` so they can be kept separate from dataset evaluation results.

## CI configuration

The [workflow template](ci-tests.yml) installs the pinned CPU environment, runs the regression suite, and checks the installed console entry point. To use it in a GitHub repository, place it at `.github/workflows/tests.yml`.
