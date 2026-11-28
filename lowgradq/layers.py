"""Quantized convolution; BN, bias accumulation and Linear remain FP32."""

import torch
from torch import nn
from torch.nn import functional as F

from .quantization import QuantizationConfig, find_optim_threshold, grad_quantization, symmetric_quantization


class _QuantizedConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups, config):
        activation = symmetric_quantization(x, 8)
        quant_weight = symmetric_quantization(weight, 8)
        ctx.save_for_backward(activation, quant_weight)
        ctx.has_bias = bias is not None
        ctx.parameters = stride, padding, dilation, groups, config
        return F.conv2d(activation, quant_weight, bias, stride, padding, dilation, groups)

    @staticmethod
    def backward(ctx, grad_output):
        activation, weight = ctx.saved_tensors
        stride, padding, dilation, groups, config = ctx.parameters
        threshold, maximum = find_optim_threshold(grad_output, config)
        grad = grad_quantization(grad_output, config.bits, threshold, maximum)
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.nn.grad.conv2d_input(activation.shape, weight, grad, stride, padding, dilation, groups)
        if ctx.needs_input_grad[1]:
            grad_w = torch.nn.grad.conv2d_weight(activation, weight.shape, grad, stride, padding, dilation, groups)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = grad_output.sum((0, 2, 3))  # Preserve the original bias path.
        return grad_x, grad_w, grad_b, None, None, None, None, None


class QuantizedConv2d(nn.Conv2d):
    """Conv2d-compatible parameters and initialization, with the original backward."""
    def __init__(self, *args, quantization=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.quantization = quantization or QuantizationConfig()

    def forward(self, x):
        if not self.quantization.enabled:
            return super().forward(x)
        if self.padding_mode != "zeros" or isinstance(self.padding, str):
            raise ValueError("Quantized convolution requires numeric zero padding")
        return _QuantizedConv.apply(x, self.weight, self.bias, self.stride, self.padding,
                                   self.dilation, self.groups, self.quantization)


def configure_model(model, config):
    count = 0
    for layer in model.modules():
        if isinstance(layer, QuantizedConv2d):
            layer.quantization = config
            count += 1
    if not count:
        raise ValueError("Model contains no LowGradQ convolution layers")
    return model
