# STAR Project

This repository contains the implementation of STAR and other few-shot learning algorithms.

## Folder Structure

```
STAR/
├── configs/            # Configuration files (YAML) for experiments
│   ├── cifar-fs/
│   ├── fc100/
│   ├── mini/           # mini-ImageNet configs
│   └── tiered/         # tiered-ImageNet configs
├── data/               # Dataset directory (see Data Preparation)
├── src/
│   ├── dataloaders/    # Dataset loading implementation
│   ├── models/         # Model definitions
│   ├── networks/       # Backbone architectures (ResNet12, Conv4, WRN, etc.)
│   ├── trainers/       # Algorithm-specific trainers (STAR, MAML, Pretrain, etc.)
│   └── utils/          # Utility functions
├── main.py             # Main entry point for training and testing
└── results/            # Output directory for logs and checkpoints
```

## Data Preparation

The code expects datasets to be placed in the `data/` directory.
It is **strongly recommended** to use datasets in **HDF5 (`.h5`)** format for efficiency.

The expected directory structure is:
```
data/
└── <dataset_name>/     # Folder name must match 'dataset' value in config (e.g., mini-ImageNet, cifar-fs)
    ├── train.h5
    ├── val.h5
    └── test.h5
```

If your data is in a different format (e.g., raw images), you will need to implement a new `Dataset` class in `src/dataloaders/`.

## Usage

### 1. Pretraining

To pretrain the backbone network (e.g., ResNet12), use the `pretrainer` trainer with the appropriate config file.

```bash
python main.py --trainer pretrainer --config configs/cifar-fs/pretrain_cifar-fs_heavy_resnet12.yaml
```

### 2. Running STAR and Other Algorithms

To train/test using specific few-shot learning algorithms (like STAR), specify the trainer name and the configuration file.

**Example for STAR:**
```bash
python main.py --trainer star --config configs/mini/protonet_mini_resnet12_light.yaml
```

**Available Trainers:**
- `star`
- `pretrainer`
- `maml`
- `feat`
- `rfs`
- `baseline++`
- `simpleshot`
- `relationnet`
- `matchingnet_workflow`

### 3. Hyperparameter Tuning

You can adjust hyperparameters using one of two methods:

**Method 1: Modify Config Files**
Directly edit the parameters in the `.yaml` files located in the `configs/` directory.

**Method 2: Command Line Overrides**
You can override specific config parameters directly from the command line when running `main.py`.

Example:
```bash
python main.py --trainer star \
    --config configs/mini/protonet_mini_resnet12_light.yaml \
    --lr 0.001 \
    --gpu 0 \
    --shot 5
```

**Common Command Line Arguments:**
- `--dataset`: Override the dataset used.
- `--network`: Override the backbone network (e.g., `resnet12`, `conv4`).
- `--shot`: Set the number of shots (k-shot).
- `--epochs`: Set the total number of training epochs.
- `--lr`: Override learning rate.
- `--gpu`: Specify the GPU ID to use.
- `--only_test`: Skip training and only run evaluation.

Start `python main.py --help` to see all available options.
