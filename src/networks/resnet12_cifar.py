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

class BasicBlock12(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1, downsample=None, drop_rate=0, block_ratio=0.5, maxpool_stride=2):
        super().__init__()
        
        # First convolution layer
        self.conv1 = conv3x3(in_planes, planes, stride)  
        self.bn1 = nn.BatchNorm2d(planes)  
        self.relu = nn.LeakyReLU(0.1)  

        # Second convolution layer
        self.conv2 = conv3x3(planes, planes, stride)  
        self.bn2 = nn.BatchNorm2d(planes)  
        
        # Third convolution layer
        self.conv3 = conv3x3(planes, planes, stride)  
        self.bn3 = nn.BatchNorm2d(planes)  
        
        # Max pooling layer
        self.maxpool = nn.MaxPool2d(2, stride=maxpool_stride)  
        
        # Downsampling layer, used if input and output dimensions differ
        self.downsample = downsample  
        
        # 3x3 convolution stride
        self.stride = stride  

        # dropblock parameters
        self.drop_rate = drop_rate  # Dropout rate
        self.block_ratio = block_ratio  # block_ratio for DropBlock
        self.num_batches_tracked = 0  # Used for linearly increasing drop_rate
        self.max_steps = None  # Set externally during training, used for linearly increasing drop_rate
        
        
    def forward(self, x):
        self.num_batches_tracked += 1
        identity = x  
        
        # First convolution layer
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # Second convolution layer
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        # Third convolution layer
        out = self.conv3(out)
        out = self.bn3(out)

        # If downsample layer is not None, apply downsample
        if self.downsample is not None:
            identity = self.downsample(identity)

        out += identity  # Residual connection
        out = self.relu(out)  # Activation function
        out = self.maxpool(out)  # Max pooling

        # Linearly increase drop_rate
        if self.drop_rate > 0 and self.max_steps:
            progress = min(self.num_batches_tracked / self.max_steps, 1.0)
            drop_rate = self.drop_rate * progress
        else:
            drop_rate = self.drop_rate
        # Apply dropblock or dropout regularization
        out = dropblock(out, drop_rate=drop_rate, block_ratio=self.block_ratio, training=self.training)
        
        return out
    
    def block_forward_weights(self, x, params, block_prefix, running_dict):
        self.num_batches_tracked += 1
        identity = x  
        
        # First convolution layer
        out = F.conv2d(x, params[block_prefix + 'conv1.weight'], stride=1, padding=1)
        out = F.batch_norm(out, weight=params[block_prefix + 'bn1.weight'], bias=params[block_prefix + 'bn1.bias'],
                           running_mean=running_dict[block_prefix + 'bn1.running_mean'],
                           running_var=running_dict[block_prefix + 'bn1.running_var'], training=self.training)
        out = self.relu(out)  
        
        # Second convolution layer
        out = F.conv2d(out, params[block_prefix + 'conv2.weight'], stride=1, padding=1)
        out = F.batch_norm(out, weight=params[block_prefix + 'bn2.weight'], bias=params[block_prefix + 'bn2.bias'],
                           running_mean=running_dict[block_prefix + 'bn2.running_mean'],
                           running_var=running_dict[block_prefix + 'bn2.running_var'], training=self.training)        
        out = self.relu(out)  
        
        # Third convolution layer
        out = F.conv2d(out, params[block_prefix + 'conv3.weight'], stride=1, padding=1)
        out = F.batch_norm(out, weight=params[block_prefix + 'bn3.weight'], bias=params[block_prefix + 'bn3.bias'],
                           running_mean=running_dict[block_prefix + 'bn3.running_mean'],
                           running_var=running_dict[block_prefix + 'bn3.running_var'], training=self.training)        
        
        # If downsample layer is not None, apply downsample
        if self.downsample is not None:
            identity = F.conv2d(identity, params[block_prefix + 'downsample.0.weight'], stride=1)
            identity = F.batch_norm(identity, weight=params[block_prefix + 'downsample.1.weight'], 
                                    bias=params[block_prefix + 'downsample.1.bias'],
                                    running_mean=running_dict[block_prefix + 'downsample.1.running_mean'],
                                    running_var=running_dict[block_prefix + 'downsample.1.running_var'], training=self.training)

        out += identity  # Residual connection
        out = self.relu(out)  # Activation function
        out = self.maxpool(out)  # Max pooling

        # Linearly increase drop_rate
        if self.drop_rate > 0 and self.max_steps:
            progress = min(self.num_batches_tracked / self.max_steps, 1.0)
            drop_rate = self.drop_rate * progress
        else:
            drop_rate = self.drop_rate
        # Apply dropblock or dropout regularization
        out = dropblock(out, drop_rate=drop_rate, block_ratio=self.block_ratio, training=self.training)
        
        return out


class ResNet12(nn.Module):
    def __init__(self, 
                 block=BasicBlock12,
                 drop_rate: float = 0,
                 block_ratio=0.0
                ):
        super().__init__()

        self.inplanes = 3
        self.hdim = 640  # Output channels of the last conv layer, used for fc input dimension
        self.layer1 = self._make_layer(block, 64, stride=1, maxpool_stride=1)
        self.layer2 = self._make_layer(block, 160, stride=1, maxpool_stride=1)
        self.layer3 = self._make_layer(block, 320, stride=1, drop_rate=drop_rate, block_ratio=block_ratio)
        self.layer4 = self._make_layer(block, 640, stride=1, drop_rate=drop_rate, block_ratio=block_ratio)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop_max_steps = 20000
        

    def _make_layer(self,
                    block: Type[Union[BasicBlock12]], 
                    planes: int,  
                    stride: int=1,
                    drop_rate: float = 0.0,
                    block_ratio: float = 0.0,
                    downsample=None,
                    maxpool_stride: int = 2
                   ):
        layers = []

        if stride != 1 or self.inplanes != block.expansion*planes:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, block.expansion*planes),
                nn.BatchNorm2d(block.expansion*planes)
            )
        layers.append(block(self.inplanes, planes, stride, downsample, drop_rate, block_ratio, maxpool_stride=maxpool_stride))  # First block, stride=1 in layer1, stride=2 in layer2/3/4, needs downsample

        self.inplanes = block.expansion * planes  # Update inplanes, since the output of the first block (input to the second block) is block.expansion * planes
        return nn.Sequential(*layers)

    def set_drop_progress(self, max_steps: int) -> None:
        """Set the total steps required for DropBlock linear increase."""
        self.drop_max_steps = max_steps
        for m in self.modules():
            if isinstance(m, BasicBlock12):
                m.max_steps = max_steps

    def forward(self, x):
        print(f"x shape input: {x.shape}")
        x = self.layer1(x)
        print(f"x shape after layer1: {x.shape}")
        x = self.layer2(x)
        print(f"x shape after layer2: {x.shape}")
        x = self.layer3(x)
        print(f"x shape after layer3: {x.shape}")
        x = self.layer4(x)
        print(f"x shape after layer4: {x.shape}")
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x
    
    def forward_weights(self, x, params):
        running_dict = dict(self.named_buffers())
        x = self.layer1[0].block_forward_weights(x, params, 'layer1.0.', running_dict)
        x = self.layer2[0].block_forward_weights(x, params, 'layer2.0.', running_dict)
        x = self.layer3[0].block_forward_weights(x, params, 'layer3.0.', running_dict)
        x = self.layer4[0].block_forward_weights(x, params, 'layer4.0.', running_dict)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

@register_backbone('resnet_12_cifar')
def resnet_12(drop_rate=0.0, block_ratio=0.0):
    return ResNet12(drop_rate=drop_rate, block_ratio=block_ratio)


if __name__ == '__main__':
    model = resnet_12()
    # print(model)
    x = torch.randn(10, 3, 32, 32)
    print(model(x).shape)

