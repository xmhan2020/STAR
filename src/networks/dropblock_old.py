import torch
import torch.nn as nn
import torch.nn.functional as F


def dropblock(x, drop_rate=0.0, block_ratio=0.0, training=True):
    """
    DropBlock: A regularization method by dropping contiguous regions of feature maps.
    This function combines Dropout and DropBlock. When drop_rate > 0 and block_ratio = 0, it is equivalent to Dropout.

    Args:
        x (torch.Tensor): Input tensor, shape (N, C, H, H)
        drop_rate (float): Dropout probability, default: 0.1
        block_ratio (float): Ratio of block size to input size H. When 0, equivalent to dropout. Default: 0.5, range: [0, 1]
        training (bool): Whether in training mode, default: True

    Returns:
        torch.Tensor: Output tensor after DropBlock
    """
    # Input must be 4D tensor with equal height and width
    assert x.dim() == 4 and x.shape[2] == x.shape[3], "Input tensor must be 4D (batch_size, channels, height, width) with equal height and width."
    N, C, H, _ = x.size()  # H = W
    device = x.device

    # In inference phase, or drop_rate=0, return input directly; block_ratio is ignored in this case.
    if not training or drop_rate <= 0:
        return x
    # When block_ratio=0, do not perform dropblock, equivalent to dropout
    if block_ratio==0:  
        return F.dropout(x, drop_rate)

    # If block_size is 0,1,2, return dropout directly; ensure block_size is at least 3 and at most H
    block_size = int(H * block_ratio)
    if block_size < 3:  
        return F.dropout(x, drop_rate)

    # Calculate gamma
    if block_size % 2 == 0:
        block_size -= 1  # Ensure block_size is odd
    gamma = H **2 * drop_rate / block_size **2 / ((H - block_size + 1) ** 2)  # gamma as in the paper, when droprate=0, gamma=0
    # sample mask
    mask_center = (torch.rand(N, C, H - block_size + 1, H - block_size + 1) < gamma).float()  # shape (N, C, H-K+1, W-K+1)
    mask = (nn.ZeroPad2d(block_size // 2))(mask_center)  # shape (N, C, H, W), selected center elements are 1, others are 0
    mask = mask.to(device)
    # Expand mask using max pooling
    mask = F.max_pool2d(input=mask,
                        kernel_size=(block_size, block_size),
                        stride=(1, 1),
                        padding=block_size // 2)
    mask = 1 - mask
    return x * mask * mask.numel() / mask.sum()  # Normalize
