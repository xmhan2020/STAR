import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.autograd import Variable

from .dropblock import dropblock
from .factory import register_backbone



def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=True)

class wide_basic(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super(wide_basic, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=True),
            )

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x), inplace=True))
        out = self.conv2(F.relu(self.bn2(out), inplace=True))
        out += self.shortcut(x)
        return out


class Wide_ResNet(nn.Module):
    def __init__(self, depth, widen_factor, drop_rate= 0, block_ratio=0.0):
        super(Wide_ResNet, self).__init__()
        self.hdim = 64 * widen_factor
        self.in_planes = 16

        assert ((depth - 4) % 6 == 0), 'Wide-resnet depth should be 6n+4'
        n = (depth - 4) // 6
        k = widen_factor

        nStages = [16, 16 * k, 32 * k, 64 * k]

        self.conv1 = conv3x3(3, nStages[0])
        self.layer1 = self._wide_layer(wide_basic, nStages[1], n, stride=1)
        self.layer2 = self._wide_layer(wide_basic, nStages[2], n, stride=2)
        self.layer3 = self._wide_layer(wide_basic, nStages[3], n, stride=2)
        self.bn1 = nn.BatchNorm2d(nStages[3], momentum=0.9)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        # dropblock parameters
        self.drop_rate = drop_rate  # Dropout rate
        self.block_ratio = block_ratio  # block_ratio for DropBlock
        self.num_batches_tracked = 0  # Used for linearly increasing drop_rate
        self.max_steps = None  # Set externally during training, used for linearly increasing drop_rate

    def _wide_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []

        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes

        return nn.Sequential(*layers)

    def set_drop_progress(self, max_steps: int) -> None:
        """Set the total steps required for DropBlock linear increase."""
        self.max_steps = max_steps

    def forward(self, x):
        self.num_batches_tracked += 1  # Update training step, used for linearly increasing drop_rate
        # Linearly increase drop_rate
        if self.drop_rate > 0 and self.max_steps:
            progress = min(self.num_batches_tracked / self.max_steps, 1.0)
            drop_rate = self.drop_rate * progress
        else:
            drop_rate = self.drop_rate

        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        # Apply dropblock after the second layer
        out = dropblock(out, drop_rate=drop_rate, block_ratio=self.block_ratio, training=self.training)
        out = self.layer3(out)
        out = F.relu(self.bn1(out), inplace=True)
        # Apply dropblock after the third layer
        out = dropblock(out, drop_rate=drop_rate, block_ratio=self.block_ratio, training=self.training)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        return out

@register_backbone('wrn-28-10')
def wideres(drop_rate=0.0, block_ratio=0.0):
    """Constructs a wideres-28-10 model without dropout.
    """
    return Wide_ResNet(28, 10, drop_rate=drop_rate, block_ratio=block_ratio)


if __name__ == '__main__':
    net = Wide_ResNet(28, 10, 0.3, 0.5)
    y = net(Variable(torch.randn(128, 3, 84, 84)))
