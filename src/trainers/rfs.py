import os
import json

from tqdm import tqdm
from copy import deepcopy
import torch
import torch.nn.functional as F

from sklearn import metrics
from sklearn.linear_model import LogisticRegression

from .. import networks, utils
from .base import BaseTrainer
from .factory import register_trainer


@register_trainer("rfs")
class RFS(BaseTrainer):
    def __init__(self, config):
        super().__init__(config)
        self.network = networks.make_backbone(**self.config['network']).to(self.device)
        self.classifier = self.reset_classifier()
        self.encoder = utils.NetworkClassifier(self.network, self.classifier)
        if self.config.get("center", False):
            self.mean_embedding = self.compute_center()
        else:
            self.mean_embedding = 0.0
        self.log(f"RFS Trainer initialized. No augmentation. No centering.")
    
    def reset_classifier(self):
        return LogisticRegression(penalty='l2',
                             random_state=self.config.get('seed', 0),
                             C=1.0,
                             solver='lbfgs',
                             max_iter=1000)
    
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

        acc_list = []
        for x, y in tqdm(test_loader, desc=f"RFS Testing {self.config['test_sampler']['shot']}-shot:"):
            self.classifier = self.reset_classifier()
            # Prepare data
            task = utils.Task(x, y, query=15, device=self.device)
            # support
            support_x, support_y = task.support_set[0], task.support_set[1]
            support_features = self.network(support_x) - self.mean_embedding
            support_features = F.normalize(support_features, dim=1).detach().cpu().numpy()
            support_ys = support_y.detach().cpu().numpy()
            # query
            tta = int(self.config.get('patch', 0))
            query_features = self.network(task.query_set[0]) - self.mean_embedding
            query_features = F.normalize(query_features, dim=1).detach().cpu().numpy()
            query_ys = task.query_set[1].detach().cpu().numpy()
            # Classifier training and evaluation
            self.classifier.fit(support_features, support_ys)
            query_ys_pred = self.classifier.predict(query_features)
            acc = metrics.accuracy_score(query_ys, query_ys_pred)
            acc_list.append(acc)
        return acc_list
                

    def test(self):
        self.log("\nEntering test mode...")
        weights_path = self.config.get('test_weights_path', None)
        if weights_path is None:
            raise ValueError("RFS test mode requires pre-trained weights path 'test_weights_path'.")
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
            raise NotImplementedError("RFS 目前仅支持测试模式。")