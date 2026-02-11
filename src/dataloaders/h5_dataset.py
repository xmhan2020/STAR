import os
import torch
import h5py
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF


class H5Dataset(Dataset):
    def __init__(self, name, split, transform):
        """
        name: Name of the dataset
        split: Dataset split, options: train, val, test, all
        transform: Image transformative operations
        """
        # data_dir
        data_dir = os.path.join('data', name)
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory {data_dir} does not exist")

        # split
        valid_splits = ['train', 'val', 'test', 'all']
        if split not in valid_splits:
            raise ValueError(f"Invalid split. Choose from {valid_splits}")

        # transform
        if transform is None:
            raise ValueError("transform is required")
        self.transform = transform

        # Read h5 file
        self.h5_file_path = os.path.join(data_dir, f'{split}.h5')
        with h5py.File(self.h5_file_path, 'r') as f:
            self.labels = f['labels'][:].tolist()
        self.num_classes = len(set(self.labels))
        print(f"Initialized {split} split of {name}: {len(self.labels)} images, {self.num_classes} classes.")

    def __len__(self):
        return len(self.labels)  
        
    def __getitem__(self, index):
        # Get image and label of ndarray type
        with h5py.File(self.h5_file_path, 'r') as f:
            image = f['images'][index]
            label = f['labels'][index]
        # Convert ndarray to PIL Image
        image = Image.fromarray(image)
        # Apply transform, converting image and label to tensor
        image = self.transform(image)
        label = torch.tensor(label, dtype=torch.long)
        return image, label


class TTA(Dataset):
    def __init__(
        self,
        name: str,
        views: int = 2,
        image_size: int = 84,
        resize_size: int = 96,
        MEAN: list = [0.474, 0.446, 0.395],
        STD: list = [0.277, 0.265, 0.280]
    ):
        # data_dir
        data_dir = os.path.join('data', name)
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory {data_dir} does not exist")

        if views not in (1, 2, 5, 10):
            raise ValueError("views must be one of {1, 2, 5, 10}")
        self.views = int(views)
        self.image_size = int(image_size)
        self.resize_size = int(resize_size)

        self.normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=MEAN, std=STD),
            ]
        )

        # Read h5 file
        self.h5_file_path = os.path.join(data_dir, 'test.h5')
        with h5py.File(self.h5_file_path, 'r') as f:
            self.labels = f['labels'][:].tolist()
        self.num_classes = len(set(self.labels))
        print(f"Initialized test split of {name} TTA dataset: {len(self.labels)} images, {self.num_classes} classes.")

    def __len__(self):
        return len(self.labels)  
        
    def __getitem__(self, index):
        # Get image and label of ndarray type
        with h5py.File(self.h5_file_path, 'r') as f:
            image = f['images'][index]
            label = f['labels'][index]
        # Convert ndarray to PIL Image
        image = Image.fromarray(image)
        original_image = transforms.Resize(self.image_size)(image)
        original_image = self.normalize(original_image) 

        # Build views on PIL, then ToTensor+Normalize, finally stack.
        if self.views == 1:
            views = [original_image]
        elif self.views == 2:
            base = transforms.Resize(self.image_size)(image)
            views = [base, TF.hflip(base)]
            views = [self.normalize(v) for v in views]
        elif self.views == 5:
            resized = transforms.Resize(self.resize_size)(image)
            crops = transforms.FiveCrop(self.image_size)(resized)  # tuple of 5 PIL images
            views = list(crops)
            views = [self.normalize(v) for v in views]
        else:  # self.views == 10
            resized = transforms.Resize(self.resize_size)(image)
            crops = transforms.TenCrop(self.image_size)(resized)  # tuple of 10 PIL images
            views = list(crops)
            views = [self.normalize(v) for v in views]
        
        label = torch.tensor(label, dtype=torch.long)
        return original_image, views, label
