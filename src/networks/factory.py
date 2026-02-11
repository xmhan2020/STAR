import torch.optim as optim

def _build_sgd(parameters, **kwargs):
    lr = kwargs.get("lr", 0.01)
    momentum = kwargs.get("momentum", 0.9)  # pytorch default is 0, but 0.9 is commonly used
    nesterov = kwargs.get("nesterov", False)  # pytorch default is False
    weight_decay = kwargs.get("weight_decay", 0.0)  # pytorch default is 0
    return optim.SGD(
        parameters,
        lr=lr,
        momentum=momentum,
        nesterov=nesterov,
        weight_decay=weight_decay,
    )

def _build_adam(parameters, **kwargs):
    lr = kwargs.get("lr", 0.001)  # pytorch default is 0.001
    weight_decay = kwargs.get("weight_decay", 0.0)  # pytorch default is 0
    return optim.Adam(
        parameters,
        lr=lr,
        weight_decay=weight_decay,
    )

def _build_adamw(parameters, **kwargs):
    lr = kwargs.get("lr", 0.001)  # pytorch default is 0.001
    weight_decay = kwargs.get("weight_decay", 0.0)  # pytorch default is 0
    return optim.AdamW(
        parameters,
        lr=lr,
        weight_decay=weight_decay,
    )

_OPTIMIZER_BUILDERS = {
    "sgd": _build_sgd,
    "adam": _build_adam,
    "adamw": _build_adamw,
}


def _build_step_scheduler(optimizer, **kwargs):
    gamma = kwargs.get("gamma", 0.1)
    return optim.lr_scheduler.StepLR(
        optimizer,
        step_size=kwargs["step_size"],
        gamma=gamma,
    )

def _build_multistep_scheduler(optimizer, **kwargs):
    gamma = kwargs.get("gamma", 0.1)
    return optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=kwargs["milestones"],  # milestones: List of epoch indices
        gamma=gamma,
    )

def _build_cosine_scheduler(optimizer, **kwargs):
    return optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=kwargs["epochs"],
    )

def _build_warmup_cosine_scheduler(optimizer, **kwargs):
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=kwargs.get("start_factor", 0.01),
        end_factor=kwargs.get("end_factor", 1.0),
        total_iters=kwargs["warmup_epochs"],
    )
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=kwargs["epochs"] - kwargs["warmup_epochs"],
    )
    return optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[kwargs["warmup_epochs"]],
    )

_SCHEDULER_BUILDERS = {
    "step": _build_step_scheduler,
    "multistep": _build_multistep_scheduler,
    "cosine": _build_cosine_scheduler,
    "warmup_cosine": _build_warmup_cosine_scheduler,
}


backbone = {}
def register_backbone(name):
    def decorator(cls):
        backbone[name] = cls
        return cls
    return decorator

def make_backbone(name, drop_rate=0.0, block_ratio=0.0):
    if name not in backbone:
        raise ValueError(f"Backbone {name} not registered.")
    return backbone[name](drop_rate, block_ratio)

classifier = {}
def register_classifier(name):
    def decorator(cls):
        classifier[name] = cls
        return cls
    return decorator

def make_classifier(**kwargs):
    name = kwargs.pop("name")
    if name not in classifier:
        raise ValueError(f"Classifier {name} not registered.")
    return classifier[name](**kwargs)

def make_optimizer(parameters, **kwargs):
    name = kwargs.pop("name")
    builder = _OPTIMIZER_BUILDERS.get(name.lower())
    if builder is None:
        raise ValueError(f"Optimizer {name} not found")
    return builder(parameters, **kwargs)


def make_scheduler(optimizer, **kwargs):
    name = kwargs.pop("name")
    builder = _SCHEDULER_BUILDERS.get(name.lower())
    if builder is None:
        raise ValueError(f"Scheduler {name} not found")
    return builder(optimizer, **kwargs)

