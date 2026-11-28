import tempfile
from pathlib import Path
import unittest

import torch

from lowgradq.checkpoints import load_model_state, read_checkpoint, save_checkpoint
from lowgradq.layers import QuantizedConv2d
from lowgradq.models import MODEL_BUILDERS, build_model
from lowgradq.quantization import QuantizationConfig


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_all_paper_models_backward(self):
        for name in MODEL_BUILDERS:
            with self.subTest(model=name):
                torch.manual_seed(2)
                model = build_model(name)
                # A small spatial size is enough for ImageNet adaptive pooling.
                x = torch.randn(2, 3, 32, 32)
                y = model(x)
                self.assertEqual(tuple(y.shape), (2, 10 if name.startswith("cifar") else 1000))
                y.square().mean().backward()
                for p in model.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(bool(torch.isfinite(p.grad).all()))
                self.assertTrue(all(isinstance(m, QuantizedConv2d) for m in model.modules() if isinstance(m, torch.nn.Conv2d)))

    def test_checkpoint_prefix_and_strict_loading(self):
        model = build_model("cifar10_resnet20")
        expected = {"module." + k: v.clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "state.pt"
            save_checkpoint(path, {"state_dict": expected})
            load_model_state(model, read_checkpoint(path), "cifar10_resnet20")
        expected.pop(next(iter(expected)))
        with self.assertRaises(RuntimeError):
            load_model_state(model, {"state_dict": expected}, "cifar10_resnet20")

    def test_imagenet_resnet_key_translation(self):
        model = build_model("imagenet_resnet18", QuantizationConfig(enabled=False))
        renamed = {k.replace("linear.", "fc.").replace(".shortcut.", ".downsample."): v for k, v in model.state_dict().items()}
        load_model_state(model, renamed, "imagenet_resnet18")


if __name__ == "__main__":
    unittest.main()
