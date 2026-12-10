from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class ResNet(nn.Module):
    def __init__(
        self,
        block: type[BasicBlock],
        num_blocks: list[int],
        num_classes: int = 10,
        in_channels: int = 3,
        widths: list[int] | None = None,
    ):
        super().__init__()
        widths = list(widths or [64, 128, 256, 512])
        self.in_planes = int(widths[0])
        self.conv1 = nn.Conv2d(in_channels, int(widths[0]), kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(int(widths[0]))
        self.layer1 = self._make_layer(block, int(widths[0]), num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, int(widths[1]), num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, int(widths[2]), num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, int(widths[3]), num_blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(int(widths[3]) * block.expansion, num_classes)

    def _make_layer(self, block: type[BasicBlock], planes: int, blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for current_stride in strides:
            layers.append(block(self.in_planes, planes, current_stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out).flatten(1)
        return self.linear(out)


def build_model(arch: str, num_classes: int, in_channels: int = 3) -> nn.Module:
    normalized = arch.lower()
    if normalized == "resnet18":
        return ResNet(BasicBlock, [2, 2, 2, 2], num_classes, in_channels=in_channels)
    raise ValueError(f"Unsupported model architecture: {arch}")
