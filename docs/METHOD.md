# Method and implementation

Reference: [LowGradQ, DATE 2025](https://doi.org/10.23919/DATE64628.2025.10992985). This document describes DAGQ, OTS, and their PyTorch training implementation.

## Quantization

[`lowgradq/quantization.py`](../lowgradq/quantization.py) implements stochastic rounding (Eq. 1), dual-scale adaptive gradient quantization (Eq. 2), and optimal threshold search (Algorithm 1).

For a threshold `t`, maximum gradient magnitude `M`, and signed magnitude limit `L = 2^(bits - 1) - 1`, the two scales are `t/L` and `(M-t)/L`. Gradients with `|g| <= t` use the small scale. Large positive and negative gradients use the residual from `+t` or `-t` respectively, then add the offset back after rounding. Stochastic rounding selects the neighboring integers using `torch.rand_like`.

OTS searches five candidates between `mf_min * std(g)` and `mf_max * std(g)`, clamped to the gradient range. Candidate error is mean squared quantization error on the selected subset:

| Mode | Candidate error subset | Correspondence |
|---|---|---|
| `positive` (default) | `g >= threshold` | Paper Algorithm 1 |
| `absolute` | `abs(g) > threshold` | Both large-magnitude gradient tails |
| `all` | All gradients | DAGQ† ablation |

Choose the subset with `--ots-subset` and record it with the experiment configuration. An empty positive tail selects the first candidate; zeros and singleton inputs use explicit boundary handling. Gradient codes are clamped according to the selected bit width. KDE analysis informs the threshold search ranges offline; backward passes search within the configured ranges.

## Layer coverage

[`QuantizedConv2d`](../lowgradq/layers.py) quantizes/dequantizes convolution weights and input activations at 8 bits and the convolution output gradient at the configured gradient precision. The simulation computes and accumulates with floating-point tensors and PyTorch convolution operations. Linear layers, batch normalization, optimizer state, and convolution bias gradients use floating point.

`--mode fp32` selects the floating-point baseline by disabling these quantizers.

## Models and experiments

The CIFAR-10 and ImageNet entry points share the quantization and training implementation. Each model has its own optimizer, schedule, normalization, and threshold-range configuration. CIFAR ResNet20 uses ImageNet normalization constants; the other CIFAR models use their configured CIFAR normalization.

Training records the effective configuration, metrics, optimizer, scheduler, and RNG state. `last.pt` stores the most recent completed epoch, and `best.pt` is updated when validation top-1 improves. See the [reproduction guide](REPRODUCTION.md) for training, evaluation, and resume commands.

## Stochastic rounding variants

The training commands in this repository use **DAGQ + OTS with PyTorch stochastic rounding**, corresponding to **Ours** in the paper. **Ours\*** denotes the paper's reusable LFSR-based stochastic rounding unit (RLSRU) hardware design. The [paper results table](../results/paper_results.csv) labels both variants explicitly.
