import torch
import torch.nn as nn
import torch.nn.functional as F
from .dropblock import dropblock
from .factory import register_backbone

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2)
    )

@register_backbone('conv4')
class Conv4(nn.Module):
    def __init__(self, drop_rate=0, block_ratio=0.0):
        super().__init__()
        self.layer1 = conv_block(3, 64)
        self.layer2 = conv_block(64, 64)
        self.layer3 = conv_block(64, 64)
        self.layer4 = conv_block(64, 64)
        self.hdim = 1600
        # dropblock parameters
        self.drop_rate = drop_rate  # Dropout rate
        self.block_ratio = block_ratio  # DropBlock block_ratio
        self.num_batches_tracked = 0  # Used for linearly increasing drop_rate
        self.max_steps = None  # Set externally during training, for linearly increasing drop_rate

    def forward(self, x):
        # Linearly increase drop_rate
        if self.drop_rate > 0 and self.max_steps:
            progress = min(self.num_batches_tracked / self.max_steps, 1.0)
            drop_rate = self.drop_rate * progress
        else:
            drop_rate = self.drop_rate
        
        x = self.layer1(x)
        x = self.layer2(x)
        # Use dropblock or dropout in the third and fourth layers
        x = self.layer3(x)
        x = dropblock(x, drop_rate=drop_rate, block_ratio=self.block_ratio, training=self.training)
        x = self.layer4(x)
        x = dropblock(x, drop_rate=drop_rate, block_ratio=self.block_ratio, training=self.training)
        x = torch.flatten(x, 1)
        return x
    
    def forward_weights(self, x, params):
        running_stats = dict(self.named_buffers())
        # Linearly increase drop_rate
        if self.drop_rate > 0 and self.max_steps:
            progress = min(self.num_batches_tracked / self.max_steps, 1.0)
            drop_rate = self.drop_rate * progress
        else:
            drop_rate = self.drop_rate
        for i in range(4):
            x = F.conv2d(x, weight=params[f'layer{i+1}.0.weight'], padding=1)
            x = F.batch_norm(x, 
                             weight=params[f'layer{i+1}.1.weight'], 
                             bias=params[f'layer{i+1}.1.bias'], 
                             running_mean=running_stats[f'layer{i+1}.1.running_mean'], 
                             running_var=running_stats[f'layer{i+1}.1.running_var'], 
                             training=self.training, 
                             momentum=0.1, 
                             eps=1e-5)
            x = F.relu(x)
            x = F.max_pool2d(x, 2)
            # Use dropblock or dropout in the third and fourth layers
            if i > 1:
                x = dropblock(x, drop_rate=drop_rate, block_ratio=self.block_ratio, training=self.training)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x
    
    def set_drop_progress(self, max_steps: int) -> None:
        """Set the total steps required for DropBlock linear increase."""
        self.drop_max_steps = max_steps
        
    

if __name__ == '__main__':
    model = Conv4(drop_rate=0.1, block_ratio=0.3)
    model.set_drop_progress(1000)
    print(model)
    x = torch.randn(10, 3, 84, 84)
    print(model(x).shape)
