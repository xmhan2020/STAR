from collections import Counter
from email import utils
from typing import Tuple

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch

from .. import dataloaders 

plt.rcParams.update(
    {
        'font.size': 12,  # Base font size
        'axes.titlesize': 13,  
        'axes.labelsize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 12,
    }
)


def classes_analysis(classes_history, dataset_num_classes):
    """
    Accumulate class sampling counts and co-occurrence matrix.
    Args:
        classes_history: [[task1_classes], [task2_classes], ...], list of class labels for each task
        dataset_num_classes: int, total number of classes in the dataset
    Returns:
        class_counter: Counter, sampling count for each class
        metrics_history: Tuple of lists, containing the following four lists:
            - cv_r_history: coefficient of variation of class sampling counts over tasks
            - cv_lambda_history: coefficient of variation of co-occurrence matrix over tasks
            - r_range_history: range of class sampling counts over tasks
            - lambda_range_history: range of co-occurrence matrix over tasks
    """
    
    all_classes = [cls for task in classes_history for cls in task]
    class_counter = Counter(all_classes)
    v = dataset_num_classes
    eps = 1e-8
    S = np.zeros(v, dtype=np.int32)  # Class sampling counts
    C = np.zeros((v, v), dtype=np.int32)  # Co-occurrence matrix

    cv_r_history = []
    cv_lambda_history = []
    r_range_history = []
    lambda_range_history = []

    for task_labels in classes_history:
        # Update S and C
        for i in task_labels:
            S[i] += 1
        for i in task_labels:
            for j in task_labels:
                if i < j:
                    C[i][j] += 1

        # r calculation
        r_star = np.mean(S)
        cv_r = np.std(S) / (r_star if r_star > eps else eps)
        r_range = np.max(S) - np.min(S)
        cv_r_history.append(cv_r)
        r_range_history.append(r_range)
    
        # lambda manual calculation
        C_new = C[np.triu_indices(v, k=1)]
        lambda_star = np.sum(C_new) * 2 / (v * (v - 1))
        cv_lambda = np.std(C_new) / (lambda_star if lambda_star > eps else eps)
        lambda_range = np.max(C_new) - np.min(C_new)
        cv_lambda_history.append(cv_lambda)
        lambda_range_history.append(lambda_range)
    return class_counter, (cv_r_history, cv_lambda_history, r_range_history, lambda_range_history)


def indices_analysis(indices_history, dataset_size) -> Tuple[list, Counter]:
    """
    Accumulate both coverage and sample sampling counts.
    Args:
        indices_history: [[task1_indices], [task2_indices], ...], list of sample indices for each task
        dataset_size: int, total number of samples in the dataset
    Returns:
        coverage: list of float, dataset coverage over number of tasks
        freq_counter: Counter, frequency distribution of sampling counts
    """
    seen_indices = set()  
    coverage = []
    freq = np.zeros(dataset_size, dtype=np.int32)
    for task_indices in indices_history:
        indices = np.asarray(task_indices, dtype=np.int64)
        seen_indices.update(indices.tolist())  # update method can quickly add multiple elements from an iterable
        freq[indices] += 1
        coverage.append(len(seen_indices) / dataset_size)
    freq_counter = Counter(freq.tolist())  # {sampling times: frequency}
    return coverage, freq_counter

########## indices plotting ##########
def plot_coverage_curve(ax, coverage, all_marked=False):
    """
    Plot coverage curve on the given ax and mark the first point reaching 100%.
    Args:
        ax: matplotlib.axes.Axes, axis object for plotting
        coverage: list of float, dataset coverage over number of tasks
    Returns:
        None, plots directly on ax
    """
    # Define color list
    colors = ['#004285', '#c66218', '#ffbf00', '#742883', '#1a7c6b', '#b6282b']

    task_steps = np.arange(1, len(coverage) + 1)
    ax.plot(task_steps, coverage, color=colors[0])

    # Mark the first point reaching 80%, 90%, 99%, 100%
    if all_marked:
        thresholds = [0.8, 0.9, 0.99, 1.0]
        threshold_labels = ['80%', '90%', '99%', '100%']
    else:
        thresholds = [1.0]
        threshold_labels = ['100%']
    marked = [False] * len(thresholds)
    for i, cov in enumerate(coverage):
        for t_idx, t in enumerate(thresholds):
            if (not marked[t_idx]) and cov >= t:
                ax.scatter(task_steps[i], coverage[i], color=colors[t_idx % len(colors)+1], label=f'{threshold_labels[t_idx]} Coverage', marker='o', facecolors='none')
                ax.annotate(f'{task_steps[i]}', (task_steps[i], coverage[i]),
                            textcoords="offset points", xytext=(-15, 10), ha='center', color=colors[t_idx % len(colors)+1])
                marked[t_idx] = True
    # Keep only one legend
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys())

    ax.set_xlabel('Number of episodes')
    ax.set_ylabel('Dataset Coverage')
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.4)

def plot_frequency_bar(ax, freq_counter):
    """
    Plot the frequency distribution bar chart of sample sampling times on the given ax.
    Args:
        ax: matplotlib.axes.Axes, axis object for plotting
        freq_counter: Counter, frequency distribution of sampling times
    Returns:
        None, plots directly on ax
    """
    # Define color list
    colors = ['#004285', '#c66218', '#ffbf00', '#742883', '#1a7c6b', '#b6282b']

    freq_items = sorted(freq_counter.items())  # Sort by sampling times
    freq_labels = [item[0] for item in freq_items]
    freq_values = [item[1] for item in freq_items]

    min_times = min(freq_labels)
    max_times = max(freq_labels)
    bar_container = ax.bar(freq_labels, freq_values, color=colors[0], label=f'Times range: {max_times - min_times}')

    ax.set_xlabel('Sampling Times per Example')
    ax.set_ylabel('Example Count')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.legend()

########### class plotting ##########
def plot_class_distribution_bar(ax, class_counter):
    """
    Plot the class distribution bar chart on the given ax.
    Args:
        ax: matplotlib.axes.Axes, axis object for plotting
        class_counter: Counter, sample count for each class
    Returns:
        None, plots directly on ax
    """
    # Define color list
    colors = ['#004285', '#c66218', '#ffbf00', '#742883', '#1a7c6b', '#b6282b']

    # Sort classes to ensure correct display order
    class_items = sorted(class_counter.items(), key=lambda kv: int(kv[0]))
    class_labels = [int(item[0]) for item in class_items]
    class_values = [item[1] for item in class_items]
    range_count = max(class_values) - min(class_values)
    avg = np.mean(class_values)
    ax.bar(class_labels, class_values, color=colors[0], label=f'Class count range: {range_count}')
    ax.axhline(y=avg, color=colors[1], linestyle='--', label=f'Average: {avg:.2f}')
    ax.legend(loc='lower left')
    ax.set_xlabel('Class Label')
    ax.set_ylabel('Class Count')
    ax.grid(axis='y', linestyle='--', alpha=0.4)

def plot_cv_and_range(ax, cv_range_history, window_size=100, ):
    """
    Plot the curves of four metrics over number of tasks on the given ax.
    Args:
        ax: matplotlib.axes.Axes, axis object for plotting
        cv_range_history: Tuple of lists, containing the following four lists:
            - cv_r_history: list of float, coefficient of variation of class sampling counts over tasks
            - cv_lambda_history: list of float, coefficient of variation of co-occurrence matrix over tasks
            - r_range_history: list of int, range of class sampling counts over tasks
            - lambda_range_history: list of int, range of co-occurrence matrix over tasks
        window_size: int, window size for moving average
    Returns:
        None, plots directly on ax
    """
    # Define color list
    colors = ['#004285', '#c66218', '#ffbf00', '#742883', '#1a7c6b', '#b6282b']

    cv_r_history, cv_lambda_history, r_range_history, lambda_range_history = cv_range_history
    # Compute moving average of range
    r_range_smooth = np.convolve(r_range_history, np.ones(window_size) / window_size, mode='valid')
    lambda_range_smooth = np.convolve(lambda_range_history, np.ones(window_size) / window_size, mode='valid')

    task_steps = np.arange(1, len(cv_r_history) + 1)  # Task number
    smooth_steps = np.arange(window_size, len(r_range_history) + 1)  # Smoothed task number

    # Plot trends of cv_r and cv_lambda (left axis)
    ax.plot(task_steps, cv_r_history, label='CV($r$)', color=colors[0], linestyle='-')
    ax.plot(task_steps, cv_lambda_history, label='CV($\\lambda$)', color=colors[1], linestyle='-')
    ax.set_xlabel('Task Number')
    ax.set_ylabel('CV Metrics')

    # Create right axis and plot trends of r_range and lambda_range
    ax2 = ax.twinx()
    ax2.plot(smooth_steps, r_range_smooth, label=f'$r$ Range (EM{window_size})', color=colors[2], linestyle='--')
    ax2.plot(smooth_steps, lambda_range_smooth, label=f'$\\lambda$ Range (EM{window_size})', color=colors[3], linestyle='--')
    ax2.set_ylabel('Range Metrics')

    # Merge legends
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left')

    # Grid
    ax.grid(axis='y', linestyle='--', alpha=0.4)



class TaskSampler:
    def __init__(self, indices_history):
        self.indices_history = indices_history

    def __iter__(self):
        for task_indices in self.indices_history:
            yield task_indices

    def __len__(self):
        return len(self.indices_history)

def save_tasks(dataset_name, split, seed, **sampler_kwargs):
    sampler_name = sampler_kwargs.get('name')
    way = sampler_kwargs.get('way')
    shot = sampler_kwargs.get('shot')

    transform = dataloaders.make_transform(name="no_aug", image_size=84)
    dataset = dataloaders.make_dataset(name=dataset_name, split=split, transform=transform)
    sampler = dataloaders.make_sampler(labels=dataset.labels, **sampler_kwargs, record_history=True)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=8, pin_memory=True)

    os.makedirs("tasks", exist_ok=True)

    json_path = os.path.join("tasks", f"{dataset_name}_{split}_{sampler_name}_{way}way_{shot}shot_seed{seed}.json")
    pdf_path = os.path.join("tasks", f"{dataset_name}_{split}_{sampler_name}_{way}way_{shot}shot_seed{seed}.pdf")

    for x, y in tqdm(loader):
        pass
    classes_history = sampler.classes_history
    indices_history = sampler.indices_history
    with open(json_path, "w") as f:
        json.dump({
        "classes_history": classes_history,
        "indices_history": indices_history}, f, indent=4)

    class_counter, metrics_history = classes_analysis(
        classes_history,
        dataset_num_classes=dataset.num_classes
    )
    coverage, freq_counter = indices_analysis(
        indices_history,
        dataset_size=len(dataset) 
    )

    fig, ax = plt.subplots(1, 4, figsize=(18, 4), tight_layout=True)

    # classes analysis plots
    plot_class_distribution_bar(ax[0], class_counter)
    plot_cv_and_range(ax[1], metrics_history)
    # indices analysis plots
    plot_coverage_curve(ax[2], coverage)
    plot_frequency_bar(ax[3], freq_counter)

    fig.savefig(pdf_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return classes_history, indices_history
