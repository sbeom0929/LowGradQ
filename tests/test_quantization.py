import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from lowgradq.layers import QuantizedConv2d
from lowgradq.quantization import QuantizationConfig, find_optim_threshold, grad_quantization, symmetric_quantization


class QuantizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_symmetric_zero_and_known_grid(self):
        self.assertTrue(torch.equal(symmetric_quantization(torch.zeros(9)), torch.zeros(9)))
        x = torch.tensor([-3.0, -1.4, 0.0, 1.6, 3.0])
        self.assertTrue(torch.equal(symmetric_quantization(x, 3), torch.tensor([-3., -1., 0., 2., 3.])))

    def test_dual_scale_known_grid_and_bits(self):
        x = torch.tensor([-4., -2., -1., 0., 1., 2., 4.])
        # b=2 => one signed level in each region: scales 1 and 3.
        y = grad_quantization(x, 2, 1., 4., torch.full_like(x, 0.5))
        self.assertTrue(torch.equal(y, torch.tensor([-4., -1., -1., 0., 1., 1., 4.])))
        for bits in (4, 6, 8):
            y = grad_quantization(x, bits, 1., 4.)
            self.assertTrue(bool((y.abs() <= 4).all()))

    def test_boundary_gradients(self):
        for x in (torch.zeros(4), torch.ones(4), -torch.ones(4), torch.tensor([1.]), torch.empty(0)):
            for subset in ("positive", "absolute", "all"):
                th, maximum = find_optim_threshold(x, QuantizationConfig(ots_subset=subset))
                y = grad_quantization(x, 8, th, maximum)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(bool(torch.isfinite(y).all()))
                torch.testing.assert_close(y, x)

    def test_ots_subsets_use_different_populations(self):
        x = torch.tensor([-5., -1., 0., 0.02, 0.7, 4.])
        for subset in ("positive", "absolute", "all"):
            seen = []
            def record(selected, bits, threshold, maximum):
                seen.append((selected.clone(), threshold))
                return selected
            with patch("lowgradq.quantization.grad_quantization", side_effect=record):
                find_optim_threshold(x, QuantizationConfig(ots_subset=subset))
            self.assertEqual(len(seen), 5)
            for selected, threshold in seen:
                expected = x[x >= threshold] if subset == "positive" else x[x.abs() > threshold] if subset == "absolute" else x
                self.assertTrue(torch.equal(selected, expected))

    def test_nonfinite_and_invalid_config_fail(self):
        with self.assertRaises(ValueError):
            find_optim_threshold(torch.tensor([float("nan")]))
        for kwargs in ({"bits": 1}, {"mf_min": -1}, {"mf_max": float("nan")}, {"search_steps": 0}, {"ots_subset": "unknown"}):
            with self.assertRaises(ValueError):
                QuantizationConfig(**kwargs)

    def test_backward_matches_explicit_quantized_operands(self):
        torch.manual_seed(7)
        layer = QuantizedConv2d(4, 4, 3, padding=1, groups=4, bias=True)
        x = torch.randn(2, 4, 5, 5, requires_grad=True)
        upstream = torch.randn(2, 4, 5, 5)
        qx, qw = symmetric_quantization(x), symmetric_quantization(layer.weight)
        torch.manual_seed(91)
        threshold, maximum = find_optim_threshold(upstream, layer.quantization)
        qg = grad_quantization(upstream, 8, threshold, maximum)
        torch.manual_seed(91)
        output = layer(x)
        output.backward(upstream)
        torch.testing.assert_close(output, F.conv2d(qx, qw, layer.bias, padding=1, groups=4))
        torch.testing.assert_close(x.grad, torch.nn.grad.conv2d_input(x.shape, qw, qg, padding=1, groups=4))
        torch.testing.assert_close(layer.weight.grad, torch.nn.grad.conv2d_weight(qx, qw.shape, qg, padding=1, groups=4))
        torch.testing.assert_close(layer.bias.grad, upstream.sum((0, 2, 3)))

    def test_fp32_mode_matches_torch(self):
        layer = QuantizedConv2d(3, 5, (3, 1), padding=(1, 0), quantization=QuantizationConfig(enabled=False))
        x = torch.randn(2, 3, 6, 6, requires_grad=True)
        torch.testing.assert_close(layer(x), F.conv2d(x, layer.weight, layer.bias, padding=(1, 0)))


if __name__ == "__main__":
    unittest.main()
