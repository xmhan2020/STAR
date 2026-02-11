import random
from collections import defaultdict
import torch
from .factory import register_sampler


class RoundRobinSampler:
    def __init__(self, num_classes, way) -> None:
        self.num_classes = num_classes
        self.way = way
        self.cursor = 0
        self.chunks = self._build_chunks()

    def _build_chunks(self):
        """Divide class indices into blocks of size way"""
        labels = list(range(self.num_classes))
        random.shuffle(labels)
        chunks = []
        for i in range(0, self.num_classes, self.way):
            chunk = labels[i:i + self.way]
            if len(chunk) < self.way:
                selected = labels[:i]  # Supplement from previously selected classes
                chunk.extend(random.sample(selected, k=(self.way - len(chunk))))
            chunks.append(chunk)
        return chunks

    def next(self):
        if self.cursor == len(self.chunks):  # All blocks used up, rebuild blocks
            self.cursor = 0
            self.chunks = self._build_chunks()
        chunk = self.chunks[self.cursor]
        self.cursor += 1
        return chunk
    
  
class Plan:
    def __init__(self, label, indices, shot, query):
        self.label = label
        self.indices = indices
        self.shot = shot
        self.query = query
        self.cursor = 0
        self.chunks = self._build_chunks()
        
    def __len__(self):
        return len(self.chunks)

    def _build_chunks(self):
        """Divide the index list into blocks by class, each block of size shot + query"""
        random.shuffle(self.indices)
        chunks = []
        for i in range(0, len(self.indices), self.shot + self.query):
            chunk = self.indices[i:i + self.shot + self.query]  # list slicing out of range is safe, will auto truncate
            # If the last block is not enough for shot + query, supplement from already selected samples
            if len(chunk) < self.shot + self.query:
                selected = self.indices[:i]  # supplement from previously selected samples
                chunk.extend(random.sample(selected, k=(self.shot + self.query - len(chunk))))
            chunks.append(chunk)
        return chunks

    def next(self):
        if self.cursor == len(self.chunks):  # All blocks used up, rebuild blocks
            self.cursor = 0
            self.chunks = self._build_chunks()
        chunk = self.chunks[self.cursor]
        self.cursor += 1
        return chunk


@register_sampler('round')
class RoundRobinNoReplaceSampler:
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

        self.classes_history = [] 
        self.indices_history = []
        self.class_sampler = RoundRobinSampler(num_classes=len(self.unique_classes), way=self.way)
        self.plans = {}
        for label in self.unique_classes:
            indices = self.labels_to_indices[label]
            self.plans[label] = Plan(label, indices, shot=self.shot, query=self.query)


    def __len__(self):
        return self.num_episodes 

    def __iter__(self):
        for i in range(self.num_episodes):
            task_labels = self.class_sampler.next()

            ############# Select task samples #############
            support_indices = []
            query_indices = []
            task_indices = []
            for label in task_labels:
                plan = self.plans[label]
                chunk = plan.next()
                support_indices.extend(chunk[:self.shot])
                query_indices.extend(chunk[self.shot:])
            task_indices = support_indices + query_indices
            ###############################################
            # Update available label list
            if self.record_history:
                self.indices_history.append(task_indices)
                self.classes_history.append(task_labels)
            yield task_indices



