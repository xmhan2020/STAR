import torch.optim as optim


models = {}

def register_model(name):
    def decorator(cls):
        models[name] = cls
        return cls
    return decorator

def make_model(encoder, **kwargs):
    name = kwargs.pop("name", None)
    if name not in models:
        raise ValueError(f"Model {name} not found")
    return models[name](encoder, **kwargs)


