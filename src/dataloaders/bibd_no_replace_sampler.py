import random
import numpy as np
from copy import deepcopy
from tqdm import tqdm
from collections import defaultdict
import torch
from .factory import register_sampler


class BIBDSampler:
    def __init__(self, num_classes, way, rho=None) -> None:
        """
        Args:
            num_classes: int, number of unique classes in the dataset
            way: int, number of classes selected per task (k)
            rho: float or None, relative weight of the co-occurrence term in the cost function; if None, use default value 2/(k-1)
        """
        self.num_classes = num_classes
        self.way = way
        self.rho = 2 / (way - 1) if rho is None else rho

        self.S = np.zeros(num_classes, dtype=int)  # 类别采样次数
        self.C = np.zeros((num_classes, num_classes), dtype=int)  # 共现矩阵
        # self.S: number of times each class is sampled
        # self.C: co-occurrence matrix

    def _update_state(self, task_labels):
        for i in task_labels:
            self.S[i] += 1
        for i in task_labels:
            for j in task_labels:
                if i < j:
                    self.C[i][j] += 1

    def next(self, available_labels=None):
        """
        Use "incremental greedy" to select way classes from available_labels, avoiding enumeration of all combinations.

        Objective function:
            cost(T) = sum_{i in T} S[i] + rho * sum_{i<j in T} C[i][j]

        Algorithm idea: Start from the empty set, at each step select the class i with the smallest marginal cost,
        where marginal cost Δ(i|S_t) = S[i] + rho * sum_{j in S_t} C[i][j].
        By maintaining m[u] = sum_{j in S_t} C[u][j], the complexity of each selection step is reduced to O(v).

        Complexity: O(v * way), which is orders of magnitude faster than enumerating C(v, way).

        The return value is consistent with sample_task, and will update internal state (S/C/b).
        """
        if available_labels is None:  # 如果是空，则从所有类别中选择
            candidates = list(range(self.num_classes))
        else:
            candidates = list(dict.fromkeys(available_labels))

        # m[u] = ∑_{j in currently selected} C[u][j]
        m = defaultdict(int)
        selected = []
        candidate_set = set(candidates)

        for _ in range(self.way):
            best_val = float("inf")
            best_list = []
            for i in candidate_set:
                # 边际代价：S[i] + rho * m[i]
                val = self.S[i] + self.rho * m[i]  # 如果 i 不在 m 中，则 m[i] = 0
                if val < best_val:
                    best_val = val
                    best_list = [i]
                elif val == best_val:
                    best_list.append(i)

            # Break ties randomly to increase diversity
            i_star = random.choice(best_list)
            selected.append(i_star)
            candidate_set.remove(i_star)  # 确保类别不重复

            # Update m[u] += C[u][i_star]
            for u in candidate_set:
                if u < i_star:
                    m[u] += self.C[u][i_star]
                elif u > i_star:
                    m[u] += self.C[i_star][u]

        task_labels = tuple(selected)

        # As in the original method: update internal state and compute metrics
        self._update_state(task_labels)
        return task_labels

  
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
        if self.cursor == -1:  # All blocks used up, randomly sample a block to return
            return random.sample(self.indices, k=(self.shot + self.query))
        chunk = self.chunks[self.cursor]
        self.cursor += 1
        if self.cursor == len(self.chunks):
            self.cursor = -1
        return chunk


@register_sampler('bibd')
class BIBDNoReplaceSampler:
    def __init__(self, labels, num_episodes=1, way=5, shot=1, query=15, record_history=False):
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
        self.class_sampler = BIBDSampler(len(self.unique_classes), self.way)
        self.reset()
    
    def reset(self):
        """
        This method should be called externally before each epoch to reset the sampler state, otherwise history will accumulate.
        """
        self.plans = {}  # {label: Plan}
        for key, indices in self.labels_to_indices.items():
            self.plans[key] = Plan(key, indices, self.shot, self.query)
        self.available_labels = deepcopy(self.unique_classes)


    def __len__(self):
        return self.num_episodes * sum(len(plan.chunks) for plan in self.plans.values()) // self.way  # Just an estimate

    def __iter__(self):
        for i in tqdm(range(self.num_episodes), desc="Bibd sampling episodes", leave=True):
            self.reset()
            while self.available_labels:
                ############ Select task labels ############
                if len(self.available_labels) < self.way:
                    temp = [label for label in self.unique_classes if label not in self.available_labels]
                    extend_labels = random.sample(temp, k=(self.way - len(self.available_labels)))
                    self.available_labels.extend(extend_labels)
                task_labels = self.class_sampler.next(self.available_labels)

                ###########################################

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
                ##############################################
                # Update available label list
                self.available_labels = [label for label in self.available_labels if self.plans[label].cursor != -1]
                if self.record_history:
                    self.classes_history.append(task_labels)
                    self.indices_history.append(task_indices)
                yield task_indices



