"""Architectures in Tables II/III, retaining original state-dict names."""

from cifar10.models import resnet20, MobileNetV2 as CifarMobileNetV2, VGG
from imagenet.models import ResNet18, ResNet34, ResNet50, mobilenetv2
from ..layers import configure_model
from ..quantization import QuantizationConfig


MODEL_BUILDERS = {
    "cifar10_resnet20": resnet20,
    "cifar10_mobilenetv2": CifarMobileNetV2,
    "cifar10_vgg16": lambda: VGG("VGG16"),
    "imagenet_resnet18": ResNet18,
    "imagenet_resnet34": ResNet34,
    "imagenet_resnet50": ResNet50,
    "imagenet_mobilenetv2": mobilenetv2,
}


def build_model(name, quantization=None):
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODEL_BUILDERS)}")
    return configure_model(MODEL_BUILDERS[name](), quantization or QuantizationConfig())
