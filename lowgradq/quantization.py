"""DAGQ and OTS from Eq. (2) / Algorithm 1 of the supplied LowGradQ paper.

This module simulates quantization in floating point; it is not an INT8 kernel.
Historical OTS selection rules remain explicit options. No KDE is fitted online.
"""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class QuantizationConfig:
    enabled: bool = True
    bits: int = 8
    mf_min: float = 0.0280
    mf_max: float = 0.0601
    search_steps: int = 5
    ots_subset: str = "positive"

    def __post_init__(self):
        if isinstance(self.bits, bool) or not isinstance(self.bits, int) or not 2 <= self.bits <= 16:
            raise ValueError("bits must be an integer in [2, 16]")
        if not (math.isfinite(self.mf_min) and math.isfinite(self.mf_max)
                and 0 <= self.mf_min <= self.mf_max):
            raise ValueError("Require finite 0 <= mf_min <= mf_max")
        if not isinstance(self.search_steps, int) or self.search_steps < 1:
            raise ValueError("search_steps must be a positive integer")
        if self.ots_subset not in {"positive", "absolute", "all"}:
            raise ValueError("ots_subset must be positive, absolute, or all")


def _working(x):
    if not x.is_floating_point():
        raise TypeError("Quantization requires a floating-point tensor")
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _levels(bits):
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 16:
        raise ValueError("bits must be an integer in [2, 16]")
    return 2 ** (bits - 1) - 1


def stochastic_rounding(x, random=None):
    """Eq. (1), with optional explicit random values for replay/tests."""
    floor = torch.floor(x)
    if random is None:
        random = torch.rand_like(x)
    return torch.where(random < x - floor, torch.ceil(x), floor)


@torch.no_grad()
def symmetric_quantization(x, bits=8):
    levels = _levels(bits)
    if x.numel() == 0:
        return x.clone()
    work = _working(x)
    scale = work.abs().amax() / levels
    # A zero range maps to exact zero, without dividing by zero.
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    return ((work / safe_scale).round().clamp(-levels, levels) * scale).to(x.dtype)


@torch.no_grad()
def grad_quantization(x, bits, threshold, max_abs_value, random=None):
    levels = _levels(bits)
    work = _working(x)
    threshold = torch.as_tensor(threshold, device=x.device, dtype=work.dtype)
    maximum = torch.as_tensor(max_abs_value, device=x.device, dtype=work.dtype)
    if threshold.numel() != 1 or maximum.numel() != 1:
        raise ValueError("threshold and max_abs_value must be scalars")
    if not bool(torch.isfinite(threshold) & torch.isfinite(maximum)
                & (threshold >= 0) & (maximum >= threshold)):
        raise ValueError("Require finite 0 <= threshold <= max_abs_value")
    scale_small = threshold / levels
    scale_large = (maximum - threshold) / levels
    safe_small = torch.where(scale_small > 0, scale_small, torch.ones_like(scale_small))
    safe_large = torch.where(scale_large > 0, scale_large, torch.ones_like(scale_large))
    small = work.abs() <= threshold
    negative = work < -threshold
    # Keep the signed arithmetic of the original code, including SR for negatives.
    codes = torch.where(small, work / safe_small,
                        torch.where(negative, (work + threshold) / safe_large,
                                    (work - threshold) / safe_large))
    codes = stochastic_rounding(codes, random).clamp(-levels, levels)
    values = torch.where(small, codes * scale_small,
                         torch.where(negative, codes * scale_large - threshold,
                                     codes * scale_large + threshold))
    return values.to(x.dtype)


@torch.no_grad()
def find_optim_threshold(x, config=None):
    config = config or QuantizationConfig()
    work = _working(x)
    if work.numel() == 0:
        zero = work.new_zeros(())
        return zero, zero
    if not bool(torch.isfinite(work).all()):
        raise ValueError("OTS received non-finite gradients")
    maximum = work.abs().amax()
    std = work.std() if work.numel() > 1 else work.new_zeros(())
    thresholds = torch.linspace(config.mf_min * std, config.mf_max * std,
                                config.search_steps, device=x.device, dtype=work.dtype)
    thresholds = thresholds.clamp(0, maximum)
    errors = []
    for threshold in thresholds:
        if config.ots_subset == "positive":
            selected = work[work >= threshold]  # Algorithm 1, line 5.
        elif config.ots_subset == "absolute":
            selected = work[work.abs() > threshold]  # LowGradQ clean snapshot.
        else:
            selected = work  # Historical DAGQ-dagger ablation.
        if selected.numel() == 0:
            errors.append(work.new_full((), float("inf")))
            continue
        reconstructed = grad_quantization(selected, config.bits, threshold, maximum)
        errors.append((selected - reconstructed).square().mean())
    # Empty positive tail (e.g. all-negative tensor): deterministically use first
    # candidate. Do not silently change Algorithm 1 to use negative gradients.
    best = torch.stack(errors).argmin()
    return thresholds[best], maximum


weight_quantization = symmetric_quantization
act_quantization = symmetric_quantization
