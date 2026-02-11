trainers = {}
def register_trainer(name):
    def decorator(cls):
        trainers[name] = cls
        return cls
    return decorator

def make_trainer(name, config):
    if name not in trainers:
        raise ValueError(f"Trainer {name} not found. Available trainers: {list(trainers.keys())}")
    return trainers[name](config)