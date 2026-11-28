# Third-party components

The existing project MIT license in the repository root is retained. Individual source components retain their original terms:

| Component | Source | License notice |
|---|---|---|
| CIFAR MobileNetV2/VGG and ResNet architecture code | [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) and retained ImageNet adaptation | [MIT](pytorch-cifar.LICENSE), [retained ImageNet MIT notice](imagenet_pytorch.LICENSE) |
| CIFAR ResNet20 | [akamaster/pytorch-cifar10-resnet](https://github.com/akamaster/pytorch-cifar10-resnet) | [BSD 2-Clause](resnet_cifar.LICENSE) |
| ImageNet MobileNetV2 | [tonylins/pytorch-mobilenet-v2](https://github.com/tonylins/pytorch-mobilenet-v2) | [Apache 2.0](pytorch-mobilenet-v2.LICENSE) |

The maintained models were adapted for the shared LowGradQ quantized convolution and dataset-specific imports. ImageNet MobileNetV2's convolution blocks now use the LowGradQ layer; `--mode fp32` selects the floating-point path. Original attribution comments are retained. These licenses are also included in built wheels.
