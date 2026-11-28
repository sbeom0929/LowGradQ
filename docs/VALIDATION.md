# Release validation

Validation performed on **2026-11-29** with Python 3.10.21, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 2.2.6, and four NVIDIA GeForce RTX 3090 24 GB GPUs.

| Check | Outcome | Scope |
|---|---|---|
| CPU unittest suite | 11 / 11 passed | Quantization boundaries and grids, explicit convolution-gradient reference, seven model backpropagation paths, strict checkpoint loading, save/resume/evaluation |
| GPU functional suite | 11 / 11 passed | Quantizer checks on four GPUs, convolution reference, seven model optimizer steps, real CIFAR minibatch, save/resume/evaluation |
| Installed wheel | Passed | Seven packaged configs and four component license files; console execution outside the source tree; CPU CIFAR and GPU ImageNet smoke |
| CIFAR-10 preparation | Passed for existing official files | torchvision checksum validation and loading of 50,000 training / 10,000 test samples |

Machine-readable evidence: [CPU](../results/validation_cpu_20261129.json), [GPU](../results/validation_gpu_20261129.json), and [package](../results/validation_package_20261129.json). The GPU report includes SHA-256 hashes of the active source/config files. All checks passed; no check in that recorded GPU run was skipped.

The package was installed into a separate virtual environment using the already installed validated dependencies through `--system-site-packages`. This confirms wheel packaging and installed entry points; it is not a claim that all dependencies were downloaded into a clean environment locally. A [CI template](ci-tests.yml) specifies a separate pinned CPU installation. It is not active: the publication credential cannot write GitHub Actions workflows. To enable it later with a workflow-authorized credential, place the template at `.github/workflows/tests.yml`. No hosted CI run is claimed.

A network CIFAR download was started successfully, but stopped before completion because the upstream transfer was slow. Complete download plus extraction was not certified in this session. Existing official extracted files passed the helper's full split/checksum checks. ImageNet directory preparation is documented but was not tested against a local full ImageNet dataset.

## Run the checks

```bash
python -B -m unittest discover -s tests -v
python -B tools/validate_gpu.py --output runs/validation/gpu.json
```

GPU validation uses all visible CUDA devices; `CUDA_VISIBLE_DEVICES=0` restricts it to one. Without `--cifar-root`, the real-data minibatch is explicitly skipped, leaving ten checks. Add `--cifar-root /path/to/cifar` to include it. Output files must be new.

## Interpretation

Synthetic inputs use batch size 2, with CIFAR at 32×32 and ImageNet at 224×224. The suite checks finite forward values, gradients, parameter updates, and checkpoint state. The real-data diagnostic uses two CIFAR-10 training examples. None of these measurements estimates benchmark accuracy.

Full training accuracy, full-batch ImageNet memory requirements, exact reproduction of historical runs, RLSRU behavior, RTL synthesis, and hardware savings have **not** been validated by this release. Paper result values remain separately labeled in [paper_results.csv](../results/paper_results.csv).
