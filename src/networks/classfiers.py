import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from .factory import register_classifier


@register_classifier("linear")
class LinearClassifier(nn.Module):
    def __init__(self, hdim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(hdim, num_classes)

    def forward(self, x):
        x = self.fc(x)
        return x
    
    def forward_weights(self, x, params):
        x = F.linear(x, params['fc.weight'], params['fc.bias'])
        return x

@register_classifier("cosine_linear")
class CosineLinear(nn.Module):
    """
    Linear cosine classifier, used in the original baseline++ as distLinear.
    This classifier comes from baseline++, code is from its github, and uses the new weight_norm implementation.
    """
    def __init__(self, hdim, num_classes):
        super().__init__()
        self.cosine = nn.Linear(hdim, num_classes, bias = False) 
        weight_norm(self.cosine, 'weight', dim=0)  # split the weight update component to direction and norm
        if num_classes <=400:
            self.scale_factor = 2  # a fixed scale factor to scale the output of cos value into a reasonably large input for softmax, for CUB with ResNet10 use 4. see issue#31 in the github
        else:
            self.scale_factor = 10  # in omniglot, a larger scale factor is required to handle >1000 output classes.

    def forward(self, x):
        x_norm = F.normalize(x, p=2, dim=1, eps=1e-12)
        cos_dist = self.cosine(x_norm) # matrix product by forward function, but when using WeightNorm, this also multiplies the cosine distance by a class-wise learnable norm, see issue#4&8 in the github
        scores = self.scale_factor * cos_dist
        return scores


@register_classifier("unicorn_linear")
class UnicornLinear(nn.Module):
    """Unicorn-style linear classifier.

    Stores a *single* base weight vector and bias scalar as parameters (fc.weight, fc.bias).
    During meta-learning, the trainer expands them to per-class fast weights (C x hdim, C).
    """

    class _UnicornFC(nn.Module):
        def __init__(self, hdim: int, init_bias: float = 0.0):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(hdim))
            self.bias = nn.Parameter(torch.tensor([init_bias], dtype=torch.float))

    def __init__(self, hdim: int, num_classes: int, init_bias: float = 0.0):
        super().__init__()
        self.num_classes = int(num_classes)
        self.fc = self._UnicornFC(hdim=hdim, init_bias=init_bias)

    def forward(self, x):
        # Note: this produces symmetric logits across classes and is not intended
        # for direct use without per-class fast-weight expansion.
        w = self.fc.weight.unsqueeze(0).repeat(self.num_classes, 1)
        b = self.fc.bias.reshape(1).repeat(self.num_classes)
        return F.linear(x, w, b)

    def forward_weights(self, x, params):
        return F.linear(x, params['fc.weight'], params['fc.bias'])




    
