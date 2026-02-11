import os
import json

from tqdm import tqdm
from copy import deepcopy
import torch
import torch.nn.functional as F

from .. import networks, utils
from .base import BaseTrainer
from .factory import register_trainer


@register_trainer("baseline++")
class BaselineWorkflow(BaseTrainer):
    def __init__(self, config):
        super().__init__(config)
        self.network = networks.make_backbone(**self.config['network'])
        self.classifier = networks.make_classifier(name="cosine_linear", hdim=self.network.hdim, num_classes=5)
        self.encoder = utils.NetworkClassifier(self.network, self.classifier)
        self.log("Baseline++ Trainer initialized.")

    def eval(self, test_loader):
        acc_list = []
        params = deepcopy(self.encoder.state_dict())
        for x, y in tqdm(test_loader, desc=f"Baseline++ Testing {self.config['test_sampler']['shot']}-shot:"):
            # Do not update parameters, BN mean/var, nor dropout
            self.encoder.load_state_dict(params)
            optimizer = torch.optim.SGD(self.classifier.parameters(), lr=0.01, momentum=0.9, weight_decay=0.001)
            for param in self.encoder.network.parameters():
                param.requires_grad = False
            self.encoder.network.eval()
        
            task = utils.Task(x, y, query=15, device=self.device)
            support_x, support_y, query_x = task.support_set[0], task.support_set[1], task.query_set[0]
            for _ in range(100):  # 100 gradient updates
                n_support = task.support_set[0].shape[0]
                shuffle_indices = torch.randperm(n_support)
                support_x = task.support_set[0][shuffle_indices]
                support_y = task.support_set[1][shuffle_indices]
                support_y_pred = self.encoder(support_x)
                loss = F.cross_entropy(support_y_pred, support_y)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            with torch.no_grad():
                query_y_pred = self.encoder(query_x)
            acc = utils.count_acc(query_y_pred, task.query_set[1]).item()
            acc_list.append(acc)
        return acc_list

    
    def test(self):
        self.log("\nEntering test mode...")
        weights_path = self.config.get('test_weights_path', None)
        if weights_path is None:
            raise ValueError("Test mode requires pre-trained weights path 'test_weights_path'.")
        utils.load_weights(self.encoder, weights_path)
        self.encoder.to(self.device)
        
        # 1-shot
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
            raise NotImplementedError("BaselineWorkflow currently only supports test mode.")