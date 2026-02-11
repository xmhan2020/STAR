import random
from collections import defaultdict
import torch
from .factory import register_sampler


@register_sampler('replace')
class ReplaceSampler:
    def __init__(self, labels, num_episodes=10, way=5, shot=1, query=15, record_history=False):
        ############## Handle labels ##################
        # 1. If labels is a tensor, convert to list
        if torch.is_tensor(labels):
            labels = labels.tolist()
        self.labels_list = labels
        # 2. Get all unique class list
        self.unique_classes = list(set(self.labels_list))
        # 3. Build mapping from label to indices
        self.labels_to_indices = defaultdict(list)  # {label: [indices]}
        for idx, label in enumerate(self.labels_list):
            self.labels_to_indices[label].append(idx)
        #############################################
        self.num_episodes = num_episodes
        self.way = way
        self.shot = shot
        self.query = query
        self.record_history = record_history
        # Initialize sampling history
        self.reset()

    def reset(self):
        """
        This method should be called externally before each epoch to reset the sampler state, otherwise history will accumulate.
        """
        self.classes_history = []
        self.indices_history = []

    def __iter__(self):
        """
        Generate a list of sample indices for a task with replacement, support set first, then query set.
        For example, way=2, shot=1, query=1, the generated indices correspond to labels [1, 2, 1, 1, 2, 2],
        not sorted by class as [1, 1, 1, 2, 2, 2].
        """
        for _ in range(self.num_episodes):
            # Randomly select way classes
            sampled_classes = random.sample(self.unique_classes, self.way)

            # Sample shot + query indices for each class
            support_indices = []
            query_indices = []
            task_indices = []
            for cls in sampled_classes:
                sampled_indices = random.sample(self.labels_to_indices[cls], self.shot + self.query)  # Sample shot + query samples per class
                support_indices.extend(sampled_indices[:self.shot])  # First shot as support set
                query_indices.extend(sampled_indices[self.shot:])  # Remaining as query set
            task_indices = support_indices + query_indices
            if self.record_history: 
                self.classes_history.append(sampled_classes)
                self.indices_history.append(task_indices)
            yield task_indices

    def __len__(self):
        return self.num_episodes




