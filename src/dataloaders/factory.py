import torchvision.transforms as transforms
from .h5_dataset import H5Dataset, TTA


samplers_dict = {}

def register_sampler(name):
    def decorator(cls):
        samplers_dict[name] = cls
        return cls
    return decorator


def make_sampler(labels, **kwargs):
    """
    Sampled examples: support set first, then query set.
    Example for way=5 shot=1 query=2:
    labels: [2, 6, 1, 5, 7, 2, 2, 6, 6, 1, 1, 5, 5, 7, 7]
    """
    name = kwargs.pop('name', 'replace')
    if name not in samplers_dict:
        raise ValueError(f"Sampler {name} not found")
    return samplers_dict[name](labels, **kwargs)


def make_dataset(name, split, transform):
    return H5Dataset(name, split, transform)

def make_tta_dataset(name, views, image_size, resize_size, MEAN, STD):
    return TTA(name, views, image_size, resize_size, MEAN, STD)


def make_transform(name="no_aug", image_size=84, MEAN=[0.485, 0.456, 0.406], STD=[0.229, 0.224, 0.225]):
    if name == "no_aug":
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])
    # Light augmentation: light crop + horizontal flip + color jitter + normalization
    elif name == "light_aug":
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.875, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])
    # Medium augmentation: wider crop scale + moderate color jitter + slight grayscale + normalization
    elif name == "medium_aug":
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])
    # Heavy augmentation: stronger crop range + strong color jitter + higher grayscale probability + RandomErasing
    elif name == "heavy_aug":
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.08, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.2), ratio=(0.3, 3.3))
        ])
    elif name == "cifar_heavy_aug":
        return transforms.Compose([
            transforms.RandomCrop(image_size, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.2), ratio=(0.3, 3.3))
        ])
    else:
        raise ValueError(f"Transform {name} not found")