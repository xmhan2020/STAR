import os
import random
from collections import Counter
import torch
from torchvision.transforms.functional import resized_crop


class Task:
    def __init__(self, x, y, query, device, shuffle=True):
        """
        x, y: torch.Tensors, data from DataLoader on CPU
        query: int, number of query samples per class
        device: torch.device, device to store data
        shuffle: bool, whether to randomly shuffle class label mapping; if False, processed labels are mapped in original order to 0,1,2,...; if True, mapping is random and order is unpredictable
        """
        # Check x, y tensors and move to CPU if needed
        non_tensor_inputs = []
        if not torch.is_tensor(x):
            non_tensor_inputs.append(f"x(type={type(x)})")
        if not torch.is_tensor(y):
            non_tensor_inputs.append(f"y(type={type(y)})")
        if non_tensor_inputs:
            raise TypeError("Task expects tensor inputs, found: " + ", ".join(non_tensor_inputs))
        if x.device.type != "cpu":
            x = x.detach().cpu()
        if y.device.type != "cpu":
            y = y.detach().cpu()
        # Assign values
        self.x = x.to(device, non_blocking=True)
        self.y = y.to(device, non_blocking=True)
        self.query = int(query)
        self.device = device
        self.shuffle = bool(shuffle)
        # Compute way, shot, and process labels
        self.original_labels = self.y.tolist()  # Get list in the order of tensor labels
        shot_counts = Counter(self.original_labels)
        self.way = len(shot_counts)
        self.shot_list = list(shot_counts.values())
        self.shot = self.shot_list[0] - self.query if len(set(self.shot_list)) == 1 else -1  # Set to -1 if shots are inconsistent
        self.processed_labels = self._process_labels().to(device, non_blocking=True)
        # Compute split index
        self._split_index = self.way * self.query
        self._support_cache = None
        self._query_cache = None

    def _process_labels(self):
        """
        Convert original labels to [0, 1, 2, 3, 4] style labels
        id: original label
        label: processed label
        """
        unique_labels = list(dict.fromkeys(self.original_labels))  # 使用dict.fromkeys保持原列表的顺序去重
        if self.shuffle:
            random.shuffle(unique_labels)
        mapping = {raw_label: new_label for new_label, raw_label in enumerate(unique_labels)}
        processed_labels = [mapping[raw_label] for raw_label in self.original_labels]
        return torch.tensor(processed_labels, dtype=torch.long)

    @property
    def support_set(self):
        if self._support_cache is None:
            support_x = self.x[:-self._split_index]
            support_y = self.processed_labels[:-self._split_index]
            self._support_cache = (
                support_x.to(self.device, non_blocking=True),
                support_y.to(self.device, non_blocking=True),
            )
        return self._support_cache

    @property
    def query_set(self):
        if self._query_cache is None:
            query_x = self.x[-self._split_index:]
            query_y = self.processed_labels[-self._split_index:]
            self._query_cache = (
                query_x.to(self.device, non_blocking=True),
                query_y.to(self.device, non_blocking=True),
            )
        return self._query_cache


class NetworkClassifier(torch.nn.Module):
    def __init__(self, network, classifier, scale=None):
        super().__init__()
        self.network = network
        self.classifier = classifier
        self.scale = scale

    def forward(self, x):
        x = self.network(x)
        x = self.classifier(x)
        return x
    
    def forward_weights(self, x, params):
        network_params = {k[len('network.'):]: v for k, v in params.items() if k.startswith('network.')}
        classifier_params = {k[len('classifier.'):]: v for k, v in params.items() if k.startswith('classifier.')}
        x = self.network.forward_weights(x, network_params)
        # Then pass through classifier's forward_weights
        x = self.classifier.forward_weights(x, classifier_params)
        return x


def load_weights(model, weights, logger=print):
    """Load checkpoint parameters into a model with partial-match reporting.

    Usage:
        load_weights(model, "/path/to/best_model.pth", logger=my_logger)

    Args:
        model: A ``torch.nn.Module`` instance ready to receive parameters.
        weights: Path-like pointing to the checkpoint produced by ``torch.save``.
        logger: Callable used for status messages; defaults to ``print``.

    Raises:
        TypeError: If ``logger`` is not callable or checkpoint format is invalid.
        FileNotFoundError: If the weights path does not exist.
        ValueError: When no parameters match between model and checkpoint.
    """
    if not callable(logger):
        raise TypeError("logger must be a callable for message reporting")

    weight_path = os.fspath(weights)
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Weights file not found: {weight_path}")

    ############## Extract checkpoint and model state_dict ##############
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    # Unpack the stored state dict based on common serialization patterns.
    if isinstance(checkpoint, dict):
        if "params" in checkpoint and isinstance(checkpoint["params"], dict):
            state_dict = checkpoint["params"]
        elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        raise TypeError("Checkpoint does not contain a valid state dict")

    model_state = model.state_dict()

    ############### Four cases for parameter matching ###############
    # 1. Both checkpoint and model have the key, and shapes match —— matched
    matched = {key: tensor for key, tensor in state_dict.items() if key in model_state and model_state[key].shape == tensor.shape}
    if not matched:
        raise ValueError("No matching keys found between model and checkpoint")
    # 2. Both checkpoint and model have the key, but shapes do not match —— shape_mismatches
    shape_mismatches = [
        (key, tuple(state_dict[key].shape), tuple(model_state[key].shape))
        for key in state_dict.keys()
        if key in model_state and model_state[key].shape != state_dict[key].shape
    ]
    # 3. Key in checkpoint but not in model —— missing_in_model
    missing_in_model = [key for key in state_dict.keys() if key not in model_state]
    # 4. Key in model but not in checkpoint —— missing_in_checkpoint
    missing_in_checkpoint = [key for key in model_state.keys() if key not in state_dict]
    
    if missing_in_checkpoint:
        logger(f"Model parameters not provided by checkpoint: {', '.join(missing_in_checkpoint)}")
    if missing_in_model:
        logger(f"Checkpoint parameters not found in model: {', '.join(sorted(missing_in_model))}")
    if shape_mismatches:
        mismatch_msgs = [
            f"{key} (checkpoint: {ckpt_shape}, model: {model_shape})"
            for key, ckpt_shape, model_shape in shape_mismatches
        ]
        logger(
            "Keys present in both but with mismatched shapes: "
            + "; ".join(mismatch_msgs)
        )
    ##################  Update model's state_dict, only update matched part #####################
    updated_state = model_state.copy()
    updated_state.update(matched)
    model.load_state_dict(updated_state)

    success_rate = len(matched) / len(model_state) if model_state else 1.0
    logger(f"Model loaded {len(matched)} of {len(model_state)} parameters ({success_rate * 100:.2f}%) from {weight_path}")
    
def count_parameters(model):
    """
    Count the total number of model parameters and return in a readable format (e.g. 1.23M, 456.7K, 12.3B, 1.2G).
    """
    num = sum(p.numel() for p in model.parameters())

    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    elif num >= 1e8:
        return f"{num / 1e8:.2f}G"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return str(num)

def get_gflops(model, input_size=(1, 3, 84, 84)):
    """
    Calculate the GFLOPS of the model (forward only, in GigaFLOPS). Depends on ptflops.
    """
    try:
        from ptflops import get_model_complexity_info
    except ImportError:
        print("Please run 'pip install ptflops' first.")
        return None
    model.eval()
    with torch.no_grad():
        macs, params = get_model_complexity_info(model, input_size[1:], as_strings=False, print_per_layer_stat=False)
    gflops = macs * 2 / 1e9  # 1 MAC = 2 FLOPs
    return gflops





def make_patches(x: torch.Tensor,
                 y: torch.Tensor,
                 patch_num: int = 30,
                 keep_origin: bool = True):
        """
        Input  x: [N, C, H, W]  CPU tensor
             y: [N]           CPU tensor
        Output new_x: [N*(patch_num+1), C, H, W]
             new_y: [N*(patch_num+1)]
        """
    assert x.ndim == 4 and y.ndim == 1 and x.size(0) == y.size(0)
    N, C, H, W = x.shape
    scale = (0.08, 1.0)

    new_x, new_y = [], []
    for i in range(N):
        img = x[i]                      # [C,H,W]
        patches = [img] if keep_origin else []
        for _ in range(patch_num):
            h_c = torch.randint(int(H * scale[0]), H + 1, (1,)).item()
            w_c = torch.randint(int(W * scale[0]), W + 1, (1,)).item()
            top = torch.randint(0, H - h_c + 1, (1,)).item()
            left = torch.randint(0, W - w_c + 1, (1,)).item()
            patch = resized_crop(img, top, left, h_c, w_c, (H, W))
            patches.append(patch)

        new_x.extend(patches)
        new_y.extend([y[i].item()] * len(patches))

    return torch.stack(new_x), torch.tensor(new_y, dtype=y.dtype)