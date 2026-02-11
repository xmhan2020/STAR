import time
import os
import math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


def print_log(message, log_path):
    """
    Print log message to console and specified log file.
    """
    print(message)
    with open(log_path, "a") as f:
        f.write(message + "\n")

class Timer():
    def __init__(self):
        self.start_time = time.time()  # Record start time

    def measure(self, precision=1):
        elapsed_time = (time.time() - self.start_time) / precision  # Calculate elapsed time with precision adjustment
        elapsed_time = int(elapsed_time)  # Round down to nearest second
        if elapsed_time >= 3600:  # If more than an hour
            hours = elapsed_time // 3600
            minutes = (elapsed_time % 3600) // 60
            return f'{hours}h{minutes:02d}m' # 1h03m
        if elapsed_time >= 60:  # If more than a minute
            return f'{(elapsed_time // 60):02d}m'  # Format as minutes
        return f'{elapsed_time:02d}s'  # Otherwise, format as seconds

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

class Averager():
    def __init__(self):
        self.count = 0  # Number of elements added
        self._mean = 0  # Current mean of added elements

    def update(self, value):
        # value: float
        self._mean = (self._mean * self.count + value) / (self.count + 1)  # Update mean with new value
        self.count += 1

    @property
    def mean(self):
        return self._mean

def count_acc(ypred, ytrue):
    """
    Args:
        ypred (torch.Tensor with device): The logits predicted by the model. Shape: [batch_size, num_classes]
        ytrue (torch.Tensor with device): The true labels. Shape: [batch_size]

    Returns:
        accuracy (torch.Tensor with device): The accuracy of the predictions as a percentage.
    """
    predicted_labels = ypred.argmax(dim=1)
    accuracy = (predicted_labels == ytrue).float().mean()
    return accuracy  # tensor with device

def compute_confidence_interval(data):
    data_array = np.array(data)  # Convert input data to a numpy array for easier manipulation
    mean = np.mean(data_array)  # Calculate the mean of the dataset
    standard_deviation = np.std(data_array)  # Calculate the standard deviation of the dataset
    confidence_margin = 1.96 * (standard_deviation / np.sqrt(len(data_array)))  # Calculate the 95% confidence margin
    return mean, confidence_margin

def plot_training_curves(results, results_dir, acc_only=False):
    """
    Args:
        results: dict, contains training results, keys include:
            'train_loss_list': list of float, training loss
            'val_loss_list': list of float, validation loss
            'train_acc_list': list of float, training accuracy
            'val_acc_list': list of float, validation accuracy
            'lr_list': list of float, learning rate
        results_dir: str, directory to save the image
        acc_only: bool, if True, only plot accuracy curves
    Returns:
        None, directly saves the image to results_dir
    Note:
        This function plots training and validation metric curves and marks the best points on the curves.
        The left y-axis shows metric values, the right y-axis shows learning rate.
        The image is saved as training_curves.pdf with 300dpi resolution.
    Example:
        plot_training_curves(results, 'results/exp1')
    """

    def _best(values, mode):
        best_value = max(values) if mode == 'max' else min(values)
        return best_value, values.index(best_value) + 1

    train_loss_list = results['train_loss_list']
    val_loss_list = results['val_loss_list']
    train_acc_list = results['train_acc_list']
    val_acc_list = results['val_acc_list']
    val_epochs = results.get('val_epochs', list(range(1, len(val_acc_list) + 1)))
    lr_list = results['lr_list']

    epochs = list(range(1, len(train_acc_list) + 1))
    metrics = [
        {
            'name': 'Accuracy',
            'train': train_acc_list,
            'val': val_acc_list,
            'mode': 'max',
            'train_label': 'Train Accuracy',
            'val_label': 'Validation Accuracy',
            'title': 'Training and Validation Accuracy Curves with Learning Rate',
        }
    ]

    if not acc_only:
        metrics.append(
            {
                'name': 'Loss',
                'train': train_loss_list,
                'val': val_loss_list,
                'mode': 'min',
                'train_label': 'Train Loss',
                'val_label': 'Validation Loss',
                'title': 'Training and Validation Loss Curves with Learning Rate',
            }
        )

    fig, axes = plt.subplots(1, len(metrics), figsize=(10 * len(metrics), 8), tight_layout=True)
    axes = [axes] if len(metrics) == 1 else list(axes)

    for ax, metric in zip(axes, metrics):
        best_train_value, best_train_epoch = _best(metric['train'], metric['mode'])
        best_val_value, best_val_epoch = _best(metric['val'], metric['mode'])
        best_val_epoch = val_epochs[best_val_epoch - 1]

        ax.plot(epochs, metric['train'], 'b-', label=metric['train_label'], linewidth=2, alpha=0.8)
        ax.plot(val_epochs, metric['val'], 'r-', label=metric['val_label'], linewidth=2, alpha=0.8)

        ax.scatter(
            best_val_epoch,
            best_val_value,
            color='red',
            s=100,
            zorder=5,
            label=f"Best Val {metric['name']}: {best_val_value:.4f} (Epoch {best_val_epoch})",
        )
        ax.scatter(
            best_train_epoch,
            best_train_value,
            color='blue',
            s=100,
            zorder=5,
            label=f"Best Train {metric['name']}: {best_train_value:.4f} (Epoch {best_train_epoch})",
        )

        all_values = metric['train'] + metric['val']
        y_min, y_max = min(all_values), max(all_values)
        margin = max((y_max - y_min) * 0.05, 0.01)
        ax.set_ylim(y_min - margin, y_max + margin)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel(metric['name'], fontsize=12, color='black')
        ax.tick_params(axis='y', labelcolor='black')
        ax.grid(True, alpha=0.3)
        ax.set_title(metric['title'], fontsize=14, fontweight='bold')

        lr_ax = ax.twinx()
        lr_ax.plot(epochs, lr_list, 'g--', label='Learning Rate', linewidth=1.5, alpha=0.7)
        lr_ax.set_ylabel('Learning Rate', fontsize=12, color='green')
        lr_ax.tick_params(axis='y', labelcolor='green')

        text_y_offset = margin
        ax.text(
            best_val_epoch + 0.5,
            best_val_value + text_y_offset,
            f"Best Val: {best_val_value:.4f}",
            fontsize=10,
            ha='left',
            va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
        )
        ax.text(
            best_train_epoch + 0.5,
            best_train_value + text_y_offset,
            f"Best Train: {best_train_value:.4f}",
            fontsize=10,
            ha='left',
            va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7),
        )

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = lr_ax.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc='upper left')

    save_path = os.path.join(results_dir, 'training_curves.pdf')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Image saved to: {save_path}")
