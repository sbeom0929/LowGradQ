# Method and implementation

Reference: [LowGradQ, DATE 2025](https://doi.org/10.23919/DATE64628.2025.10992985). This document describes the maintained software behavior and its correspondence with the supplied manuscript.

## Quantization

[`lowgradq/quantization.py`](../lowgradq/quantization.py) implements stochastic rounding (Eq. 1), dual-scale adaptive gradient quantization (Eq. 2), and optimal threshold search (Algorithm 1).

For a threshold `t`, maximum gradient magnitude `M`, and signed magnitude limit `L = 2^(bits - 1) - 1`, the two scales are `t/L` and `(M-t)/L`. Gradients with `|g| <= t` use the small scale. Large positive and negative gradients use the residual from `+t` or `-t` respectively, then add the offset back after rounding. Stochastic rounding selects the neighboring integers using `torch.rand_like`.

OTS searches five candidates between `mf_min * std(g)` and `mf_max * std(g)`, clamped to the gradient range. Candidate error is mean squared quantization error on the selected subset:

| Mode | Candidate error subset | Correspondence |
|---|---|---|
| `positive` (default) | `g >= threshold` | Paper Algorithm 1 |
| `absolute` | `abs(g) > threshold` | Saved software variant using both tails |
| `all` | All gradients | Historical DAGQ† ablation |

These modes are not interchangeable experiment settings. The default is an explicit change from some saved implementations. An empty positive tail selects the first candidate; zeros and singleton inputs are handled without a zero-scale division or NaN. Gradient codes are clamped according to the selected bit width. KDE is not fitted on every backward pass: its role is the offline choice of threshold search ranges.

## Layer coverage

[`QuantizedConv2d`](../lowgradq/layers.py) quantizes/dequantizes convolution weights and input activations at 8 bits and the convolution output gradient at the configured gradient precision. Computation and accumulation still use floating-point tensors and PyTorch convolution operations. Linear layers, batch normalization, optimizer state, and convolution bias gradients retain the floating-point behavior of the saved code.

`--mode fp32` disables these quantizers. The software does not implement integer GEMM, packed gradient storage, or hardware resource accounting.

## Changes made for the maintained release

- Replaced damaged and duplicated training entry points with a shared explicit CLI, retaining dataset-specific model and config directories.
- Preserved model parameter naming and provided strict translations for compatible historical checkpoints.
- Made device selection, data roots, output directories, seeds, and OTS variants explicit.
- Corrected zero-range handling, empty-tail handling, and the gradient clamp for non-8-bit settings.
- Used valid PyTorch convolution initialization for bias-bearing VGG layers.
- Connected ImageNet MobileNetV2 convolutions to the shared quantized layer; the saved version used ordinary floating-point convolutions throughout.
- Added checkpoint optimizer, scheduler, and RNG state; best checkpoints are written only on validation improvement.

The original CIFAR ResNet20 normalization is retained in its config even though it uses ImageNet constants. Dataset-dependent normalization and historical mf ranges remain visible in JSON configs rather than being silently unified.

## RLSRU and reproducibility limits

The paper's **Ours** results use PyTorch stochastic rounding; **Ours\*** uses a reusable LFSR-based stochastic rounding unit. The saved RLSRU prototypes inspected during consolidation produced values outside `[0, 1)` and were not validated against RTL or final paper experiments. They are therefore not exposed as a supported option in this release. Hardware synthesis results cannot be reproduced from this software package.

The current recipes are reconstructed starting points. Final per-result recipes, historical initial weights, and an authenticated run manifest are unavailable. Functional correctness checks do not establish published accuracy, hardware efficiency, or an exact historical training trajectory. Report new measurements separately from the [paper reference table](../results/paper_results.csv).
