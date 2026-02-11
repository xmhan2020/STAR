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
    ###################### Preparation ########################  
    # 1) Input shape validation: must be a 4D tensor with equal height and width
    if x.dim() != 4 or x.shape[2] != x.shape[3]:
        raise ValueError("Input tensor must be 4D (batch_size, channels, height, width) with equal height and width.")
    
    # 2) dropblock parameter validation: rate and ratio must be in [0, 1), negative values treated as 0, >=1 raises error
    if drop_rate >= 1.0 or block_ratio >= 1.0:
        raise ValueError("drop_rate and block_ratio must be in the range [0, 1).") 
    N, C, H, _ = x.size()  # H = W
    device, dtype = x.device, x.dtype

    # 3) Inference phase or drop_rate=0, return input directly; block_ratio is ignored in this case.
    if not training or drop_rate <= 0:
        return x
    # 4) When block_ratio=0, do not perform dropblock, equivalent to dropout
    if block_ratio <= 0:  
        return F.dropout(x, drop_rate)
    
    ############### DropBlock Calculation #######################
    # 1) Calculate block_size: if block_size is 0,1,2, return dropout directly; ensure block_size is at least 3, at most H, and odd
    block_size = int(H * block_ratio)
    if block_size < 3:  
        return F.dropout(x, drop_rate)
    if block_size % 2 == 0:
        block_size -= 1  # Ensure block_size is odd

    # 2) Calculate gamma: probability that each possible center position in the valid region of the feature map is selected for DropBlock
    gamma = (H * H * drop_rate) / (block_size * block_size * (H - block_size + 1) ** 2)
    gamma = torch.as_tensor(gamma, device=device, dtype=dtype)

    # 3) Calculate mask: DropBlock region is 0, others are 1
    mask_center = (torch.rand(N, C, H - block_size + 1, H - block_size + 1, device=device, dtype=dtype) < gamma).float() # shape (N, C, H-K+1, W-K+1), selected elements are True (1), others are False (0), PyTorch will auto-convert to float

    if mask_center.sum() == 0:
        return x  # If no center is selected, return input directly to avoid division by zero later
    pad = block_size // 2  # block_size is odd
    mask = F.pad(mask_center, (pad, pad, pad, pad))  # (N, C, H, H), default pad is 0. Only selected centers are 1, others are 0
    # Use max pooling to expand the 1s at center points to block_size square regions
    mask = F.max_pool2d(input=mask,
                        kernel_size=(block_size, block_size),
                        stride=(1, 1),
                        padding=pad)
    mask = 1 - mask
    return x * mask * mask.numel() / mask.sum()  # Normalize
