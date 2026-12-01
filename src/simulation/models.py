"""CIFAR split graphs for structural timing simulation, never a training path.

VGG names refer to the explicit specification, rather than torchvision VGG
variants. ResNet20 uses the original CIFAR Option A shortcut (no projection
parameters). Server dual BN is the existing ``ServerBatchNorm`` sidecar: one
ordinary BN affine set with separate SD/Proto running statistics.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from models.model import ClientModel, FullModel, ServerModel


MODEL_IDS = ("vgg5", "vgg9", "resnet20_cifar", "resnet18_cifar")


def _conv_bn_relu(in_channels, out_channels):
    # The supplied VGG definitions omit bias=False, so retain Conv2d's bias.
    return [nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU()]


class CifarBasicBlock(nn.Module):
    """Two 3x3 convolutions with complete residual addition before each cut."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU()
        self.stride = stride
        self.channel_padding = (out_channels - in_channels) // 2

    def forward(self, x):
        identity = x
        if self.stride != 1:
            identity = F.pad(x[:, :, ::self.stride, ::self.stride],
                             (0, 0, 0, 0, self.channel_padding, self.channel_padding))
        out = self.bn2(self.conv2(self.relu1(self.bn1(self.conv1(x)))))
        return self.relu2(out + identity)


def _vgg5():
    client = nn.Sequential(*_conv_bn_relu(3, 32), nn.MaxPool2d(2),
                           *_conv_bn_relu(32, 64), nn.MaxPool2d(2))
    server = nn.Sequential(*_conv_bn_relu(64, 64), nn.MaxPool2d(2), nn.Flatten(),
                           nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 10))
    return client, server


def _vgg9():
    client = nn.Sequential(*_conv_bn_relu(3, 64), *_conv_bn_relu(64, 64), nn.MaxPool2d(2),
                           *_conv_bn_relu(64, 128), *_conv_bn_relu(128, 128), nn.MaxPool2d(2))
    server = nn.Sequential(*_conv_bn_relu(128, 256), *_conv_bn_relu(256, 256),
                           nn.MaxPool2d(2), nn.Flatten(), nn.Linear(4096, 256),
                           nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))
    return client, server


def _resnet20():
    stem = [nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU()]
    blocks = [CifarBasicBlock(16, 16) for _ in range(3)]
    blocks += [CifarBasicBlock(16, 32, 2)] + [CifarBasicBlock(32, 32) for _ in range(2)]
    blocks += [CifarBasicBlock(32, 64, 2)] + [CifarBasicBlock(64, 64) for _ in range(2)]
    return (nn.Sequential(*stem, *blocks[:5]),
            nn.Sequential(*blocks[5:], nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(64, 10)))


def build_split_models(model_id, device="meta"):
    """Return full/client/server modules plus the declared split layout.

    Meta is the default and performs shape propagation without allocating model
    storage. CPU construction is available for small structural unit fixtures;
    CUDA is deliberately rejected so simulation cannot consume a training GPU.
    The VGG/ResNet20 full graph shares its split modules and hence parameters.
    ResNet18 is instantiated through the unchanged canonical three classes.
    """
    if model_id not in MODEL_IDS:
        raise ValueError(f"unsupported simulation model: {model_id}")
    target = torch.device(device)
    if target.type not in ("meta", "cpu"):
        raise ValueError("simulation model construction requires meta or cpu")
    boundaries = {"vgg5": [64, 8, 8], "vgg9": [128, 8, 8],
                  "resnet20_cifar": [32, 16, 16], "resnet18_cifar": [128, 16, 16]}
    cuts = {"vgg5": "conv2_pool", "vgg9": "conv4_pool",
            "resnet20_cifar": "basicblock5", "resnet18_cifar": "cut2"}
    with torch.device(target):
        if model_id == "resnet18_cifar":
            full = FullModel(model_id)
            client, server = ClientModel(model_id, 2), ServerModel(model_id, 2)
        else:
            client, server = {"vgg5": _vgg5, "vgg9": _vgg9,
                              "resnet20_cifar": _resnet20}[model_id]()
            full = nn.Sequential(client, server)
    layout = {"model_id": model_id, "cut_layer": cuts[model_id],
              "input_shape": [3, 32, 32], "boundary_shape_per_sample": boundaries[model_id],
              "num_classes": 10, "dtype": "float32",
              "server_bn_policy": "dual_running_stats_shared_affine"}
    if model_id == "resnet20_cifar":
        layout["shortcut"] = "CIFAR Option A: stride slicing and zero channel padding"
    return full, client, server, layout
