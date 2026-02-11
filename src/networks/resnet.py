import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Callable, List, Optional, Type, Union
from .dropblock import dropblock
from .factory import register_backbone

def conv3x3(in_planes, out_planes, stride):
    return nn.Conv2d(in_planes, out_planes, 3, stride=stride, padding=1, bias=False)  # Only changes the number of channels, not the feature map size; stride=2 halves the feature map

def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, 1, stride=stride, bias=False)  # Only changes the number of channels, not the feature map size; stride=2 halves the feature map

 # For resnet18 and resnet34
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1, downsample=None, drop_rate=0.0, block_ratio=0.0):
        super().__init__()
        
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU()
        
        self.conv2 = conv3x3(planes, planes, stride=1)
        self.bn2 = nn.BatchNorm2d(planes)
        
        self.downsample = downsample
        self.stride = stride

        # dropblock parameters
        self.drop_rate = drop_rate  # Dropout rate
        self.block_ratio = block_ratio  # block_ratio for DropBlock
        self.num_batches_tracked = 0  # Used for linearly decaying keep_rate
        

    def forward(self, x):
        identity = x  
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        # Linearly increase drop_rate
        # drop_rate = min(self.drop_rate / 20000 * (self.num_batches_tracked), self.drop_rate)  # 20000 controls the linear increase speed of drop_rate
        # Apply dropblock or dropout regularization
        out = dropblock(out, drop_rate=self.drop_rate, block_ratio=self.block_ratio, training=self.training)
        return out
    
    def block_forward_weights(self, x, params, block_prefix, running_stats):
        identity = x

        # First convolution layer
        block_num = block_prefix.split('.')[1]  # Get block index
        if block_num == '0':
            out = F.conv2d(x, params[f'{block_prefix}.conv1.weight'], stride=self.stride, padding=1)
        else:
            out = F.conv2d(x, params[f'{block_prefix}.conv1.weight'], stride=1, padding=1)
        out = F.batch_norm(out, 
                           weight=params[f'{block_prefix}.bn1.weight'], 
                           bias=params[f'{block_prefix}.bn1.bias'], 
                           running_mean=running_stats[f'{block_prefix}.bn1.running_mean'], 
                           running_var=running_stats[f'{block_prefix}.bn1.running_var'], 
                           training=self.training)
        out = self.relu(out)

        # Second convolution layer
        out = F.conv2d(out, params[f'{block_prefix}.conv2.weight'], stride=1, padding=1)
        out = F.batch_norm(out, 
                           weight=params[f'{block_prefix}.bn2.weight'], 
                           bias=params[f'{block_prefix}.bn2.bias'], 
                           running_mean=running_stats[f'{block_prefix}.bn2.running_mean'], 
                           running_var=running_stats[f'{block_prefix}.bn2.running_var'], 
                           training=self.training)

        if self.downsample is not None:
            identity = F.conv2d(identity, params[f'{block_prefix}.downsample.0.weight'], stride=self.stride)
            identity = F.batch_norm(identity, weight=params[f'{block_prefix}.downsample.1.weight'], 
                                    bias=params[f'{block_prefix}.downsample.1.bias'],
                                    running_mean=running_stats[f'{block_prefix}.downsample.1.running_mean'],
                                    running_var=running_stats[f'{block_prefix}.downsample.1.running_var'], training=self.training)

        out += identity
        out = self.relu(out)

        # Linearly increase drop_rate
        # drop_rate = min(self.drop_rate / 20000 * (self.num_batches_tracked), self.drop_rate)  # 20000 controls the linear increase speed of drop_rate
        # Apply dropblock or dropout regularization
        out = dropblock(out, drop_rate=self.drop_rate, block_ratio=self.block_ratio, training=self.training)
        return out

 # For resnet50, resnet101, resnet152
class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_planes, planes, stride=1, downsample=None, drop_rate=0, block_ratio=0.5):
        super().__init__()
        self.conv1 = conv1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU()
        
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        
        self.conv3 = conv1x1(planes, self.expansion*planes)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        self.downsample = downsample
        self.stride = stride

        # dropblock parameters
        self.drop_rate = drop_rate  # Dropout rate
        self.num_batches_tracked = 0  # Used for linearly decaying keep_rate
        self.block_ratio = block_ratio  # block_ratio for DropBlock

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        # 线性递增drop_rate
        # drop_rate = min(self.drop_rate / 20000 * (self.num_batches_tracked), self.drop_rate)  # 20000控制drop_rate的线性递增速度
        # 应用dropblock或dropout正则化
        out = dropblock(out, drop_rate=self.drop_rate, block_ratio=self.block_ratio, training=self.training)
        return out

    def block_forward_weights(self, x, params, block_prefix, running_stats):
        identity = x
        # First convolution layer
        out = F.conv2d(x, params[f'{block_prefix}.conv1.weight'], stride=1)
        out = F.batch_norm(out, 
                           weight=params[f'{block_prefix}.bn1.weight'], 
                           bias=params[f'{block_prefix}.bn1.bias'], 
                           running_mean=running_stats[f'{block_prefix}.bn1.running_mean'], 
                           running_var=running_stats[f'{block_prefix}.bn1.running_var'], 
                           training=self.training)
        out = self.relu(out)

        # Second convolution layer
        block_num = block_prefix.split('.')[1]  # Get block index
        if block_num == '0':
            out = F.conv2d(out, params[f'{block_prefix}.conv2.weight'], stride=self.stride, padding=1)
        else:
            out = F.conv2d(out, params[f'{block_prefix}.conv2.weight'], stride=1, padding=1)
        out = F.batch_norm(out, 
                           weight=params[f'{block_prefix}.bn2.weight'], 
                           bias=params[f'{block_prefix}.bn2.bias'], 
                           running_mean=running_stats[f'{block_prefix}.bn2.running_mean'], 
                           running_var=running_stats[f'{block_prefix}.bn2.running_var'], 
                           training=self.training)
        out = self.relu(out)
        
        # Third convolution layer
        out = F.conv2d(out, params[f'{block_prefix}.conv3.weight'], stride=1)
        out = F.batch_norm(out, 
                           weight=params[f'{block_prefix}.bn3.weight'], 
                           bias=params[f'{block_prefix}.bn3.bias'], 
                           running_mean=running_stats[f'{block_prefix}.bn3.running_mean'], 
                           running_var=running_stats[f'{block_prefix}.bn3.running_var'], 
                           training=self.training)

        if self.downsample is not None:
            identity = F.conv2d(identity, params[f'{block_prefix}.downsample.0.weight'], stride=self.stride)
            identity = F.batch_norm(identity, weight=params[f'{block_prefix}.downsample.1.weight'], 
                                    bias=params[f'{block_prefix}.downsample.1.bias'],
                                    running_mean=running_stats[f'{block_prefix}.downsample.1.running_mean'],
                                    running_var=running_stats[f'{block_prefix}.downsample.1.running_var'], training=self.training)

        out += identity
        out = self.relu(out)

        # Linearly increase drop_rate
        # drop_rate = min(self.drop_rate / 20000 * (self.num_batches_tracked), self.drop_rate)  # 20000 controls the linear increase speed of drop_rate
        # Apply dropblock or dropout regularization
        out = dropblock(out, drop_rate=self.drop_rate, block_ratio=self.block_ratio, training=self.training)

        return out

class ResNetMAML(nn.Module):
    def __init__(self, 
                 block: Type[Union[BasicBlock, Bottleneck]],
                 layers: List[int],
                 drop_rate: float = 0,
                 block_ratio: float = 0.5
                ):
        super().__init__()
        self.layers = layers
        self.inplanes = 64
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, drop_rate=drop_rate, block_ratio=block_ratio)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, drop_rate=drop_rate, block_ratio=block_ratio)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.hdim = 512*block.expansion

    def _make_layer(self,
                    block: Type[Union[BasicBlock, Bottleneck]], 
                    planes: int, 
                    blocks: int, 
                    stride: int=1,
                    drop_rate: float = 0.0,
                    block_ratio: float = 0.0,
                    downsample=None
                   ):
        layers = []

        if stride != 1 or self.inplanes != block.expansion*planes:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, block.expansion*planes, stride),
                nn.BatchNorm2d(block.expansion*planes)
            )
        layers.append(block(self.inplanes, planes, stride, downsample, drop_rate, block_ratio))  # First block, stride=1 in layer1, stride=2 in layer2/3/4, needs downsample

        self.inplanes = block.expansion * planes  # Update inplanes, since the output of the first block (input to the second block) is block.expansion * planes

        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, drop_rate=drop_rate, block_ratio=block_ratio))  # Remaining blocks, stride=1 by default, inplanes = expansion*planes, no downsample needed

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x  

    def forward_weights(self, x, params):
        self.running_stats = dict(self.named_buffers())  # This line is for the MAML algorithm, used to save and update BN layer running_mean and running_var
        x = F.conv2d(x, params['conv1.weight'], stride=2, padding=3)
        x = F.batch_norm(x, 
                         weight=params['bn1.weight'], 
                         bias=params['bn1.bias'],
                         running_mean=self.running_stats['bn1.running_mean'],
                         running_var=self.running_stats['bn1.running_var'], training=self.training)
        x = self.relu(x)
        x = self.maxpool(x)

        # layer1
        for i in range(self.layers[0]):
            x = self.layer1[i].block_forward_weights(x, params, f'layer1.{i}', self.running_stats)

        # layer2
        for i in range(self.layers[1]):
            x = self.layer2[i].block_forward_weights(x, params, f'layer2.{i}', self.running_stats)

        # layer3
        for i in range(self.layers[2]):
            x = self.layer3[i].block_forward_weights(x, params, f'layer3.{i}', self.running_stats)

        # layer4
        for i in range(self.layers[3]):
            x = self.layer4[i].block_forward_weights(x, params, f'layer4.{i}', self.running_stats)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x  

"""
input size:(N, 3, h, w)

output size:
    resnet_18: (N, 512)
    resnet_34: (N, 512)
    resnet_50: (N, 2048)
    resnet_101: (N, 2048)
    resnet_152: (N, 2048)
"""

@register_backbone('resnet_18')
def resnet_18(drop_rate=0.0, block_ratio=0.0):
    return ResNetMAML(BasicBlock, [2, 2, 2, 2], drop_rate=drop_rate, block_ratio=block_ratio)

@register_backbone('resnet_34')
def resnet_34(drop_rate=0.0, block_ratio=0.0):
    return ResNetMAML(BasicBlock, [3, 4, 6, 3], drop_rate=drop_rate, block_ratio=block_ratio)    

@register_backbone('resnet_50')
def resnet_50(drop_rate=0.0, block_ratio=0.0):
    return ResNetMAML(Bottleneck, [3, 4, 6, 3], drop_rate=drop_rate, block_ratio=block_ratio)

@register_backbone('resnet_101')
def resnet_101(drop_rate=0.0, block_ratio=0.0):
    return ResNetMAML(Bottleneck, [3, 4, 23, 3], drop_rate=drop_rate, block_ratio=block_ratio)

@register_backbone('resnet_152')
def resnet_152(drop_rate=0.0, block_ratio=0.0):
    return ResNetMAML(Bottleneck, [3, 8, 36, 3], drop_rate=drop_rate, block_ratio=block_ratio)


if __name__ == '__main__':
    model = resnet_18()
    x = torch.randn(10, 3, 224, 224)
    print(model(x).shape)

    model = resnet_50(drop_rate=0.1, block_ratio=0.7)
    x = torch.randn(10, 3, 224, 224)
    print(model(x).shape)


