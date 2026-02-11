import os
import json
from tqdm import tqdm
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import networks, utils
from .base import BaseTrainer
from .factory import register_trainer


@register_trainer('simpleshot')
class SimpleShotWorkflow(BaseTrainer):
    def __init__(self, config):
        super().__init__(config)
        self.network = networks.make_backbone(**self.config['network']).to(self.device)
        self.classifer = nn.Linear(self.network.hdim, 5)
        self.encoder = utils.NetworkClassifier(self.network, self.classifer)
        self.mean_embedding = self.compute_center()
        self.log(f"SimpleShot Trainer initialized. CL2N.")
        
    def compute_prototypes(self, task):
        support_x, support_y, query_x, query_y = task.support_set[0], task.support_set[1], task.query_set[0], task.query_set[1]
        support_features = self.network(support_x)  # n*k, feature_dim
        one_hot = F.one_hot(support_y, task.way).float()  # (n*k, num_class)
        prototypes = one_hot.T @ support_features  # (num_class, feature_dim)
        prototypes = prototypes / one_hot.sum(dim=0, keepdim=True).T  # Prevent division by zero
        # Query set features
        query_features = self.network(query_x)
        return prototypes, query_features

    def compute_center(self):
        train_loader = self.get_classification_loader('train')
        self.network.eval()
        total_sum = None
        total_count = 0
        with torch.no_grad():
            for x, y in tqdm(train_loader, desc="Computing mean embedding of train set:"):
                x = x.to(self.device)
                feats = self.network(x)
                if total_sum is None:
                    total_sum = feats.sum(dim=0, keepdim=True)  # (1, feature_dim)   
                else:
                    total_sum += feats.sum(dim=0, keepdim=True)  # (1, feature_dim)
                total_count += feats.size(0)
            mean_embedding = total_sum / total_count  # (1, feature_dim)
        return mean_embedding.squeeze(0)  # (feature_dim,)

        
    def eval(self, test_loader):
        for param in self.network.parameters():
            param.requires_grad = False
        self.network.eval()
        # Testing
        acc_list = []
        for x, y in tqdm(test_loader, desc=f"SimpleShot Testing {self.config['test_sampler']['shot']}-shot:"):
            # Prepare data
            task = utils.Task(x, y, query=15, device=self.device)
            prototypes, query_features = self.compute_prototypes(task)
            # Centering
            prototypes = prototypes - self.mean_embedding
            query_features = query_features - self.mean_embedding
            # L2 Normalization
            query_features = F.normalize(query_features, p=2, dim=-1)
            prototypes = F.normalize(prototypes, p=2, dim=-1)
            # 计算距离并评估
            logits = -(torch.cdist(query_features.unsqueeze(0), prototypes.unsqueeze(0), p=2)**2).squeeze(0)
            acc = utils.count_acc(logits, task.query_set[1]).item()
            acc_list.append(acc)
        return acc_list


    def test(self):
        # Build model
        self.log("\nEntering test mode...")
        weights_path = self.config.get('test_weights_path', None)
        if weights_path is None:
            raise ValueError("SimpleShot test mode requires pre-trained weights path 'test_weights_path'.")
        utils.load_weights(self.encoder, weights_path)
        self.encoder.to(self.device)
        
        # 1-shot testing
        self.config[f'test_sampler']['shot'] = 1
        test_loader = self.get_task_loader('test')
        acc_list = self.eval(test_loader)
        acc, confidence = utils.compute_confidence_interval(acc_list)
        self.log(f"Accuracy: {acc:.4f} ± {confidence:.4f}")
        with open(os.path.join(self.config['results_dir'], f'{acc:.4f}+{confidence:.4f}.json'), 'a') as f:
            json.dump({"acc": acc, "confidence": confidence, "acc_list": acc_list}, f, indent=4)

        # 5-shot
        self.config[f'test_sampler']['shot'] = 5
        acc_list_5shot = []
        test_loader_5shot = self.get_task_loader('test')
        acc_list_5shot = self.eval(test_loader_5shot)
        acc, confidence = utils.compute_confidence_interval(acc_list_5shot)
        self.log(f"5-Shot Accuracy: {acc:.4f} ± {confidence:.4f}")
        with open(os.path.join(self.config['results_dir'], f'{acc:.4f}+{confidence:.4f}_5shot.json'), 'a') as f:
            json.dump({"acc": acc, "confidence": confidence, "acc_list": acc_list_5shot}, f, indent=4)

    def run(self, only_test=False):
        if only_test:
            self.test()
        else:
            raise NotImplementedError("SimpleShot 目前仅支持测试模式。")
  
