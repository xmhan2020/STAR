import torch
import torch.nn as nn
import torch.nn.functional as F
from .factory import register_model

import torch
import torch.nn as nn
import torch.nn.functional as F


def _compute_prototypes(encoder, task):
    support_x, support_y = task.support_set[0], task.support_set[1]
    query_x, query_y = task.query_set[0], task.query_set[1]

    # 1) Extract support and query features
    support_features = encoder.network(support_x)  # (n*k, d)
    query_features = encoder.network(query_x)  # (n*q, d)
    
    # 2) Compute prototypes, using one_hot to select samples of each class and take the mean
    one_hot = F.one_hot(support_y, task.way).float()  # (n*k, n)
    prototypes = one_hot.T @ support_features  # (n, d)
    prototypes = prototypes / one_hot.sum(dim=0, keepdim=True).T  
    
    # 3) Compute logits and probability distribution
    logits = torch.mm(F.normalize(query_features, p=2, dim=-1), F.normalize(prototypes, p=2, dim=-1).t())  # (n*q, n)
    logits = logits * encoder.classifier.temp
    probs = F.softmax(logits, dim=-1)  # (n*q, n)
    return probs

def _matching_logits(encoder, task, labels_smoothing: float = 0.0, alpha: float = 0.0):
    """
    encoder: Backbone for feature extraction (corresponds to self.encoder.network in ProtoNet)
    task.support_set: (support_x, support_y)
    task.query_set:   (query_x, query_y)   # query_y is used for loss during training, can be ignored during inference
    """
    support_x, support_y = task.support_set[0], task.support_set[1]  # (n*k, ...)
    query_x,   query_y   = task.query_set[0],   task.query_set[1]    # (n*q, ...)

    # 1) Extract support and query features
    support_features = encoder.network(support_x)  # (n*k, d)
    query_features   = encoder.network(query_x)    # (n*q, d)

    # 2) Normalize features, use cosine similarity
    support_features = F.normalize(support_features, p=2, dim=-1)  # (n*k, d)
    query_features   = F.normalize(query_features,   p=2, dim=-1)  # (n*q, d)

    # 3) Compute similarity: for each query, compute cosine similarity with all support samples
    #    sim[i, j] = <q_i, s_j>
    sim = torch.mm(query_features, support_features.t())  # (n*q, n*k)

    # 4) temperature scaling + softmax to get attention distribution a(\hat{x}, x_i)
    sim = sim * encoder.classifier.temp
    attn = F.softmax(sim, dim=-1)  # (n*q, n*k)

    # 5) Support set labels one-hot, as "y_i in memory"
    num_classes = task.way
    support_one_hot = F.one_hot(support_y, num_classes).float()  # (n*k, C)

    # 6) labels smoothing, first part for correct class, rest for other classes
    if labels_smoothing > 0.0:
        support_one_hot = support_one_hot * (1 - labels_smoothing) + (1-support_one_hot) * (labels_smoothing / (num_classes - 1))

    # 7) Predicted distribution: weighted sum of one-hot labels
    #    P_\theta(\hat{y} | \hat{x}, S) = \sum_i a(\hat{x}, x_i) y_i
    #    This results in a (n*q, C) probability distribution vector
    probs = torch.matmul(attn, support_one_hot)  # (n*q, C)

    # 8) Integrate prototype method
    if alpha > 0.0:
        proto_probs = _compute_prototypes(encoder, task)
        probs = (1 - alpha) * probs + alpha * proto_probs

    # 8) Compute loss and acc
    log_probs = torch.log(probs + 1e-12)  # Prevent log(0)

    loss = F.nll_loss(log_probs, query_y)
    acc = (log_probs.argmax(dim=-1) == query_y).float().mean()

    return loss, acc


@register_model("matchingnet")
class MatchingNetCosine(nn.Module):
    """
    A simple implementation of Matching Networks:
    - Uses the same encoder interface as PNCosine (encoder.network extracts features)
    - forward(task) returns loss and acc, avoiding misuse of cross-entropy externally
    - forward_eval(task) does the same computation in no_grad mode
    """
    def __init__(self, encoder, labels_smoothing: float = 0.0, alpha: float = 0.0):
        super().__init__()
        self.encoder = encoder
        self.labels_smoothing = labels_smoothing
        self.alpha = alpha

    def forward(self, task):
        # During training: directly return loss/acc, no need to compute externally
        loss, acc = _matching_logits(self.encoder, task, self.labels_smoothing, self.alpha)
        return loss, acc

    def forward_eval(self, task):
        self.eval()
        with torch.no_grad():
            loss, acc = _matching_logits(self.encoder, task, self.labels_smoothing, self.alpha)
        return loss, acc