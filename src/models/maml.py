import torch
import torch.nn as nn
import torch.nn.functional as F
from .factory import register_model


@register_model("maml")
class MAML(nn.Module):
    def __init__(self, encoder, inner_iters=15, inner_lr=0.05, first_order=True):
        super().__init__()
        self.encoder = encoder
        self.inner_iters = inner_iters
        self.inner_lr = inner_lr
        self.first_order = first_order

    def forward(self, task):
        support_x, support_y, query_x = task.support_set[0], task.support_set[1], task.query_set[0]
        updated_params = self._inner_train_step(support_x, support_y)
        query_y_pred = self.encoder.forward_weights(query_x, updated_params)
        return query_y_pred
    
    def forward_eval(self, task):
        self.train()
        support_x, support_y, query_x = task.support_set[0], task.support_set[1], task.query_set[0]
        updated_params = self._inner_train_step(support_x, support_y)
        self.eval()
        with torch.no_grad():
            query_y_pred = self.encoder.forward_weights(query_x, updated_params)
        return query_y_pred
        
    def _inner_train_step(self, support_x, support_y):
        # The inner loop does not update model parameters, only updated_params, which is a copy of the model parameters
        updated_params = {}
        for name, param in self.encoder.named_parameters():
            if param.requires_grad:
                updated_params[name] = param

        for i in range(self.inner_iters):
            n_support = support_x.shape[0]
            shuffle_indices = torch.randperm(n_support)
            support_x = support_x[shuffle_indices]
            support_y = support_y[shuffle_indices]
            ypred = self.encoder.forward_weights(support_x, updated_params)
            loss = F.cross_entropy(ypred, support_y)
            name_list, tensor_list = zip(*updated_params.items()) # The copy still shares memory with model parameters
            grads = torch.autograd.grad(loss, tensor_list, create_graph=not self.first_order)
            for name, param, grad in zip(name_list, tensor_list, grads):
                updated_params[name] = param - self.inner_lr * grad  # Not in-place update; from here updated_params and model parameters no longer share memory. Although updated_params is iterated several times, the outer loop loss.backward() can still trace back to model parameters.
        return updated_params

@register_model("unicorn_maml")
class UnicornMAML(nn.Module):
    """Unicorn-MAML.

    Difference vs MAML: the classifier in the encoder only has a *single* base weight
    vector and bias scalar. At the start of each episode's inner-loop, we expand them
    to per-class fast weights so that classes can diverge during adaptation, while
    meta-gradients still flow back to the single base parameters.
    """

    def __init__(self, encoder, inner_iters=15, inner_lr=0.05, first_order=True,
                 classifier_weight_key: str = 'classifier.fc.weight',
                 classifier_bias_key: str = 'classifier.fc.bias'):
        super().__init__()
        self.encoder = encoder
        self.inner_iters = inner_iters
        self.inner_lr = inner_lr
        self.first_order = first_order
        self.classifier_weight_key = classifier_weight_key
        self.classifier_bias_key = classifier_bias_key

    def forward(self, task):
        support_x, support_y, query_x = task.support_set[0], task.support_set[1], task.query_set[0]
        updated_params = self._inner_train_step(support_x, support_y)
        query_y_pred = self.encoder.forward_weights(query_x, updated_params)
        return query_y_pred

    def forward_eval(self, task):
        self.train()
        support_x, support_y, query_x = task.support_set[0], task.support_set[1], task.query_set[0]
        updated_params = self._inner_train_step(support_x, support_y)
        self.eval()
        with torch.no_grad():
            query_y_pred = self.encoder.forward_weights(query_x, updated_params)
        return query_y_pred

    @staticmethod
    def _infer_num_classes(support_y: torch.Tensor) -> int:
        # Task will process labels as 0..C-1, but using unique here is still more robust.
        return int(torch.unique(support_y).numel())

    def _expand_classifier_params(self, updated_params, num_classes: int):
        if self.classifier_weight_key not in updated_params or self.classifier_bias_key not in updated_params:
            raise KeyError(
                f"UnicornMAML expects classifier params '{self.classifier_weight_key}' and "
                f"'{self.classifier_bias_key}' in encoder.named_parameters(). "
                f"Got keys: {list(updated_params.keys())[:10]}..."
            )

        w0 = updated_params[self.classifier_weight_key]
        b0 = updated_params[self.classifier_bias_key]

        if w0.dim() != 1:
            raise ValueError(f"Expected base classifier weight to be 1D, got shape {tuple(w0.shape)}")
        # b0 can be scalar or shape [1]
        if b0.dim() > 1:
            raise ValueError(f"Expected base classifier bias to be scalar/1D, got shape {tuple(b0.shape)}")

        W = w0.unsqueeze(0).repeat(num_classes, 1)
        b = b0.reshape(1).repeat(num_classes)
        updated_params[self.classifier_weight_key] = W
        updated_params[self.classifier_bias_key] = b

    def _inner_train_step(self, support_x, support_y):
        updated_params = {}
        for name, param in self.encoder.named_parameters():
            if param.requires_grad:
                updated_params[name] = param

        num_classes = self._infer_num_classes(support_y)
        self._expand_classifier_params(updated_params, num_classes)

        for _ in range(self.inner_iters):
            n_support = support_x.shape[0]
            shuffle_indices = torch.randperm(n_support)
            support_x = support_x[shuffle_indices]
            support_y = support_y[shuffle_indices]
            ypred = self.encoder.forward_weights(support_x, updated_params)
            loss = F.cross_entropy(ypred, support_y)
            name_list, tensor_list = zip(*updated_params.items())
            grads = torch.autograd.grad(loss, tensor_list, create_graph=not self.first_order)
            for name, param, grad in zip(name_list, tensor_list, grads):
                updated_params[name] = param - self.inner_lr * grad
        return updated_params
