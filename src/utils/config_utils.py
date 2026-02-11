import random
import numpy as np
import torch


def update_config_by_args(config, args):
    """
    Overwrite parameters in config with those from args if they have the same name.
    Args:
        config: dict, original configuration, up to two levels of nesting
        args: Namespace or dict, source of parameters
    Returns:
        config: config with parameters overwritten by args if present; if args has a parameter not in config, it will be added.
    """
    # 如果args是Namespace类型，则转换为dict类型
    if hasattr(args, '__dict__'):
        args_dict = vars(args)
    else:
        args_dict = dict(args)
    args_keys = set(args_dict.keys())
    
    # 遍历config，进行覆盖
    for key, value in config.items():
        if isinstance(value, dict):
            for sub_key in value.keys():
                if sub_key == "name" and key in args_keys and args_dict[key] is not None:
                    config[key][sub_key] = args_dict[key]
                if sub_key in args_keys and args_dict[sub_key] is not None:
                    config[key][sub_key] = args_dict[sub_key]
        else:
            # 如果value不是字典，则直接检查键
            if key in args_keys and args_dict[key] is not None:
                config[key] = args_dict[key]
    return config

def set_seed(seed):
    """
    Set random seed to ensure experiment reproducibility.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

def set_device(gpu):
    """
    Set device to the specified GPU or CPU and return device info.
    If the specified GPU ID exceeds available GPUs, default to GPU 0.
    """
    env_info = {}
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        if gpu >= device_count:
            gpu = 0
            print("Warning: Specified GPU ID exceeds available GPUs, defaulting to GPU 0.")
        device = torch.device(f"cuda:{gpu}")
        env_info["gpu_id"] = gpu
        env_info["num_gpus"] = device_count
        env_info["gpu_name"] = torch.cuda.get_device_name(gpu)
        env_info["gpu_memory"] = f"{torch.cuda.get_device_properties(gpu).total_memory / (1024 ** 3):.2f}GB"
        print(f"\nUsing GPU: {gpu}, {env_info['gpu_name']}, {env_info['gpu_memory']}.")
        env_info["cuda_version"] = torch.version.cuda
        env_info["cudnn_version"] = torch.backends.cudnn.version()
    else:
        device = torch.device("cpu")
        env_info["num_gpus"] = 0
        print("Using CPU.")
    env_info["pytorch_version"] = str(torch.__version__)
    return device, env_info
