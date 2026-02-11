import os
import json
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import networks, utils
from .base import BaseTrainer
from .factory import register_trainer


@register_trainer('relationnet')
class RelationNet(BaseTrainer):
    def __init__(self, config):
        super().__init__(config)
        # Prepare model
        self.network = networks.make_backbone(**self.config['network'])
        self.classifier = networks.make_classifier(**self.config['aux_classifier']).to(self.device)
        self.relation_net = nn.Sequential(
            nn.Linear(self.network.hdim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        self.encoder = utils.NetworkClassifier(self.network, self.relation_net)
        if not self.config.get('train_weights_path'):
            self.log("Pre-trained weights path 'train_weights_path' not provided. Training from random initialization!")
        else:
            utils.load_weights(self.encoder, self.config['train_weights_path'])
        self.encoder.to(self.device)
        if self.config.get('freeze_backbone', False):
            for param in self.network.parameters():
                param.requires_grad = False
            self.log("Freezing backbone parameters, training Relation Net only.")

        # Optimizer and scheduler
        self.optimizer = networks.make_optimizer(self.encoder.parameters(), **self.config['optimizer'])
        self.scheduler = networks.make_scheduler(self.optimizer, **self.config['scheduler']) if self.config.get('scheduler') else None
        self.log(f"Network: {self.config['network']['name']} with drop_rate {self.config['network']['drop_rate']} and block_ratio {self.config['network']['block_ratio']}. Total model parameters: {utils.count_parameters(self.encoder)}. Aux_weight: {self.config.get('aux_weight', 0.0)}. Shot: {self.config['train_sampler']['shot']}.")

    def relation_logits(self, task):
        # # Compute features
        # features = self.network(task.x)  # (n*k + q*k, feature_dim)
        # support_features = features[: -task._split_index]  # n*k, feature_dim
        # query_features = features[-task._split_index:]  # q*k, feature_dim
    
        # Compute features
        support_features = self.network(task.support_set[0])  # n*k, feature_dim
        query_features = self.network(task.query_set[0])  # q*k, feature_dim
        features = torch.cat([support_features, query_features], dim=0)

        # Compute prototypes
        one_hot = F.one_hot(task.support_set[1], task.way).float()  # (n*k, num_class)
        prototypes = one_hot.T @ support_features  # (num_class, feature_dim)
        prototypes = prototypes / one_hot.sum(dim=0, keepdim=True).T  # Prevent division by zero

        # Concatenate prototypes and query features to compute relation scores
        num_query = query_features.shape[0]
        num_class = prototypes.shape[0]
        # Expand dimensions
        query_features_expand = query_features.unsqueeze(1).expand(-1, num_class, -1)  # (num_query, num_class, feature_dim)
        prototype_features_expand = prototypes.unsqueeze(0).expand(num_query, -1, -1)      # (num_query, num_class, feature_dim)
        concat_features = torch.cat([prototype_features_expand, query_features_expand], dim=-1)           # (num_query, num_class, 2*feature_dim)
        # Compute similarity via relation net
        logits = self.relation_net(concat_features.reshape(-1, concat_features.shape[-1])).squeeze(-1)  # (num_query * num_class,)
        # Ground truth one-hot encoding
        query_y_onehot = F.one_hot(task.query_set[1], num_class).float().to(self.device)  # (num_query, num_class)
        smoothing = self.config.get('label_smoothing', 0.0)
        if smoothing > 0:
            query_y_onehot = query_y_onehot * (1 - smoothing) + smoothing / (num_class - 1)
            
        # mse
        loss = F.mse_loss(logits.reshape(num_query, num_class), query_y_onehot, reduction='mean')
        acc = utils.count_acc(logits.reshape(num_query, num_class), task.query_set[1])
        return loss, acc, features
        
    def train(self):
        self.log("\nEntering training mode...")  
        train_loader = self.get_few_shot_loader('train')
        self._val_loader = None  # Lazy initialization
        if hasattr(self.network, 'set_drop_progress'):
            self.network.set_drop_progress(self.config['epochs'] * len(train_loader))
        
        train_loss_list, train_acc_list, lr_list = [], [], []
        best_acc, best_epoch, val_loss_list, val_acc_list, val_epochs = 0., 0, [], [], []

        for epoch in range(self.config['epochs']):
            train_loss, train_acc = utils.Averager(), utils.Averager()
            current_lr = self.optimizer.param_groups[0]['lr']
            lr_list.append(current_lr)
            self.encoder.train()
            for x, y in tqdm(train_loader, desc=f"RelationNet Epoch {epoch+1}/{self.config['epochs']}, lr={current_lr:.6f}"):
                task = utils.Task(x, y, query=self.config['train_sampler']['query'], device=self.device)
                loss, acc, features = self.relation_logits(task)
                aux_loss = F.cross_entropy(self.classifier(features), task.y)

                total_loss = loss + self.config['aux_weight'] * aux_loss
                total_loss.backward()
                
                self.optimizer.step()
                self.optimizer.zero_grad()

                train_loss.update(loss.item())
                train_acc.update(acc.item())

            self.scheduler.step() if self.scheduler else None
            train_loss_list.append(train_loss.mean)
            train_acc_list.append(train_acc.mean)
            self.log(f"train loss: {train_loss.mean:.4f}, train acc: {train_acc.mean:.4f}")

            # Validation per epoch
            val_loss, val_acc = self.val()

            val_epochs.append(epoch + 1)
            val_loss_list.append(val_loss)
            val_acc_list.append(val_acc)

            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch + 1
                torch.save(dict(params=self.encoder.state_dict()), os.path.join(self.config['results_dir'], f"best_model.pth"))
                self.log(f"Best model updated!!! val loss: {val_loss:.4f}, val acc: {val_acc:.4f}")
            else:
                self.log(f"[Best score]: {best_acc:.4f}, [best epoch]: {best_epoch}, val loss: {val_loss:.4f}, val acc: {val_acc:.4f}")
            
            # Print ETA
            self.log(f"ETA: {self.timer.measure()}/{self.timer.measure((epoch+1)/self.config['epochs'])}\n")

        # Save training results and plot training curves
        results = { "best_acc": best_acc,
                    "best_epoch": best_epoch,
                    "time_cost": self.timer.measure(),
                    "train_loss_list": train_loss_list,
                    "train_acc_list": train_acc_list, 
                    "val_epochs": val_epochs,
                    "val_loss_list": val_loss_list, 
                    "val_acc_list": val_acc_list,
                    "lr_list": lr_list}
        with open(os.path.join(self.results_dir, f'{best_acc:.4f}_train_history.json'), 'w') as f:
            json.dump(results, f, indent=4)
        utils.plot_training_curves(results, self.results_dir)

    def val(self):
        if self._val_loader is None:
            self._val_loader = self.get_task_loader('val')
            
        self.encoder.eval()
        val_loss, val_acc = [], []
        for x, y in tqdm(self._val_loader, desc="Validating:"):
            task = utils.Task(x, y, self.config['val_sampler']['query'], self.device)
            with torch.no_grad():
                loss, acc, _ = self.relation_logits(task)
            val_loss.append(loss.item())
            val_acc.append(acc.item())

        val_loss, _ = utils.compute_confidence_interval(val_loss)
        val_acc, _ = utils.compute_confidence_interval(val_acc)
        return val_loss, val_acc

    def test(self):
        # Load model parameters
        self.log("\nEntering test mode...")
        if not self.config.get('test_weights_path', None):
            raise ValueError("Test mode requires pre-trained weights path 'test_weights_path'.")
        else:
            utils.load_weights(self.encoder, self.config['test_weights_path'])
        self.encoder.eval()
        # Testing
        acc_list = []
        test_loader = self.get_task_loader('test')
        for x, y in tqdm(test_loader, desc="Testing:"):
            task = utils.Task(x, y, query=self.config['test_sampler']['query'], device=self.device)
            with torch.no_grad():
                _, acc, _ = self.relation_logits(task)
            acc_list.append(acc.item())
                
        acc, confidence = utils.compute_confidence_interval(acc_list)
        self.log(f"Accuracy: {acc:.4f} ± {confidence:.4f}")
        with open(os.path.join(self.config['results_dir'], f'{acc:.4f}+{confidence:.4f}.json'), 'a') as f:
            json.dump({"acc": acc, "confidence": confidence, "acc_list": acc_list}, f, indent=4)

    def run(self, only_test=False):
        if only_test:
            self.test()
            return
        else:
            self.train()
            self.config['test_weights_path'] = os.path.join(self.config['results_dir'], 'best_model.pth')
            self.test()
  
