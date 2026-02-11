import os
import json
from tqdm import tqdm
import random
import torch
from copy import deepcopy
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

from .. import networks, utils
from .base import BaseTrainer
from .factory import register_trainer


@register_trainer('star')
class Star(BaseTrainer):
    def __init__(self, config):
        super().__init__(config)
        # Prepare model
        self.network = networks.make_backbone(**self.config['network'])
        self.classifier = networks.make_classifier(**self.config['aux_classifier'])
        self.scale = nn.Parameter(torch.tensor(self.config.get('scale', 10.0)))
        self.encoder = utils.NetworkClassifier(self.network, self.classifier, scale=self.scale)
        if not self.config.get('train_weights_path'):
            self.log("Pre-trained weights path 'train_weights_path' not provided. Training from random initialization!")
        else:
            utils.load_weights(self.encoder, self.config['train_weights_path'])
        self.encoder.to(self.device)

        # Optimizer and scheduler
        self.optimizer = networks.make_optimizer(self.encoder.parameters(), **self.config['optimizer'])
        self.scheduler = networks.make_scheduler(self.optimizer, **self.config['scheduler']) if self.config.get('scheduler') else None
        self.log(f"Network: {self.config['network']['name']} with drop_rate {self.config['network']['drop_rate']} and block_ratio {self.config['network']['block_ratio']}. Total model parameters: {utils.count_parameters(self.encoder)}. Aux_weight: {self.config.get('aux_weight', 0.0)}. Shot: {self.config['train_sampler']['shot']}. Forward_mode: {self.config.get('forward_mode', 'UFD')}")

    def cosine_logits(self, task):
        # 计算 features
        if self.config.get('forward_mode', 'UFD') == 'SFD':
            support_features = self.network(task.support_set[0])  # n*k, feature_dim
            query_features = self.network(task.query_set[0])  # q*k, feature_dim
            features = torch.cat([support_features, query_features], dim=0)
        else:  # UFD
            features = self.network(task.x)  # (n*k + q*k, feature_dim)
            if self.config.get('feature_norm', 'none') == 'row':
                features = (features - features.mean(dim=1, keepdim=True)) / (features.std(dim=1, keepdim=True) + 1e-8)
            elif self.config.get('feature_norm', 'none') == 'col':
                features = (features - features.mean(dim=0, keepdim=True)) / (features.std(dim=0, keepdim=True) + 1e-8)
            # No processing if 'none'
            support_features = features[: -task._split_index]  # n*k, feature_dim
            query_features = features[-task._split_index:]  # q*k, feature_dim
        

        # Compute prototypes
        one_hot = F.one_hot(task.support_set[1], task.way).float()  # (n*k, num_class)
        prototypes = one_hot.T @ support_features  # (num_class, feature_dim)
        prototypes = prototypes / one_hot.sum(dim=0, keepdim=True).T  # Prevent division by zero
        # Compute cosine similarity
        logits = torch.mm(F.normalize(query_features, p=2, dim=-1), F.normalize(prototypes, p=2, dim=-1).t())

        # Compute prototypes for all features
        all_one_hot = F.one_hot(task.processed_labels, task.way).float()  # (n*k + q*k, num_class)
        all_prototypes = all_one_hot.T @ features  # (num_class, feature_dim)
        all_prototypes = all_prototypes / all_one_hot.sum(dim=0, keepdim=True).T  # Prevent division by zero
        # Compute logits for all features
        all_logits = torch.mm(F.normalize(features, p=2, dim=-1), F.normalize(all_prototypes, p=2, dim=-1).t())
        return logits * self.scale, all_logits * self.scale
        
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
            for x, y in tqdm(train_loader, desc=f"Protonet Epoch {epoch+1}/{self.config['epochs']}, lr={current_lr:.6f}"):
                task = utils.Task(x, y, query=self.config['train_sampler']['query'], device=self.device)
                query_y_pred, all_pred = self.cosine_logits(task)
                acc = utils.count_acc(query_y_pred, task.query_set[1])
                loss = F.cross_entropy(query_y_pred, task.query_set[1], label_smoothing=self.config.get('label_smoothing', 0.0))
                aux_loss = F.cross_entropy(all_pred, task.processed_labels, label_smoothing=self.config.get('label_smoothing', 0.0))

                total_loss = loss + self.config.get('aux_weight', 0.0) * aux_loss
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
                query_y_pred, _ = self.cosine_logits(task)
            loss = F.cross_entropy(query_y_pred, task.query_set[1])  # tensor with device
            acc = utils.count_acc(query_y_pred, task.query_set[1])  # tensor with device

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
                query_y_pred, _ = self.cosine_logits(task)
            acc = utils.count_acc(query_y_pred, task.query_set[1]).item()
            acc_list.append(acc)
                
        acc, confidence = utils.compute_confidence_interval(acc_list)
        self.log(f"Accuracy: {acc:.4f} ± {confidence:.4f}")
        with open(os.path.join(self.config['results_dir'], f'{acc:.4f}+{confidence:.4f}.json'), 'a') as f:
            json.dump({"acc": acc, "confidence": confidence, "acc_list": acc_list}, f, indent=4)

    
    def tta_test(self):
        # Load model parameters
        self.log("\nEntering TTA test mode...")
        if not self.config.get('test_weights_path', None):
            raise ValueError("TTA test mode requires pre-trained weights path 'test_weights_path'.")
        else:
            utils.load_weights(self.encoder, self.config['test_weights_path'])
        self.encoder.eval()
        self.encoder.to(self.device)

        # Testing
        acc_list = []
        test_loader = self.get_tta_loader('test')
        self.log(f"TTA config:\n\tviews: {self.config.get('views', 10)}\n\tquery_tta: {self.config.get('query_tta', None)}\n\tsupport_tta: {self.config.get('support_tta', None)}\n\tsupport_finetune: {self.config.get('support_finetune', None)}")
        
        weights_backup = deepcopy(self.encoder.state_dict())
        for x, views_data, y in tqdm(test_loader, desc=f"TTA Testing view {self.config.get('views', 10)}:"):
            self.encoder.load_state_dict(weights_backup)  # Restore weights
            task = utils.Task(x, y, query=self.config['test_sampler']['query'], device=self.device)
            support_x, support_y = task.support_set[0], task.support_set[1]
            query_x, query_y = task.query_set[0], task.query_set[1]
        
            self._finetune(support_x, support_y)
            # 1) Step 1: Compute support features, three cases: none, feature, feature_fuse
            with torch.no_grad():
                support_tta = self.config.get('support_tta', None)
                original_support_features = self.network(support_x)  # n*k, feature_dim
                def support_view_features():
                    support_features = 0
                    for v in views_data:
                        v_support = v[:-task._split_index].to(self.device)
                        support_features += self.network(v_support)
                    support_features = support_features / self.config.get('views', 10)  # Average
                    return support_features
                if support_tta == 'feature':
                    support_features = support_view_features()
                elif support_tta == 'feature_fuse':
                    support_features = support_view_features()
                    support_features = (original_support_features + support_features) / 2  # Add to original features and average
                else:  # none
                    support_features = original_support_features

                #  2) Step 2: Compute prototypes
                one_hot = F.one_hot(support_y, task.way).float()  # (n*k, num_class)
                prototypes = one_hot.T @ support_features  # (num_class, feature_dim)
                prototypes = prototypes / one_hot.sum(dim=0, keepdim=True).T  # Prevent division by zero

                # 3) Step 3: Query features and logits calculation, four cases: feature, feature_fuse, logit, logit_fuse, none
                query_tta = self.config.get('query_tta', None)
                original_query_features = self.network(query_x)  # q*k, feature_dim
                def query_view_features():
                    query_features = 0
                    for v in views_data:
                        v_query = v[-task._split_index:].to(self.device)  # Extract query part
                        query_features += self.network(v_query)  # q*k, feature_dim
                    query_features = query_features / self.config.get('views', 10)  # Average
                    return query_features
                def query_logit_features():
                    logits = 0
                    for v in views_data:
                        v_query = v[-task._split_index:].to(self.device)  # Extract query part
                        v_query_features = self.network(v_query)  # q*k, feature_dim
                        v_logits = torch.mm(F.normalize(v_query_features, p=2, dim=-1), F.normalize(prototypes, p=2, dim=-1).t())
                        logits += v_logits
                    logits = logits / self.config.get('views', 10)  # Average
                    return logits
                if query_tta == 'feature':  # Use augmented features only
                    query_features = query_view_features()
                    logits = torch.mm(F.normalize(query_features, p=2, dim=-1), F.normalize(prototypes, p=2, dim=-1).t())
                elif query_tta == 'feature_fuse':
                    query_features = query_view_features()
                    query_features = (original_query_features + query_features) / 2  # Add to original features and average
                    logits = torch.mm(F.normalize(query_features, p=2, dim=-1), F.normalize(prototypes, p=2, dim=-1).t())
                elif query_tta == 'logit':
                    logits = query_logit_features()
                elif query_tta == 'logit_fuse':
                    logits = query_logit_features()
                    original_logits = torch.mm(F.normalize(original_query_features, p=2, dim=-1), F.normalize(prototypes, p=2, dim=-1).t())
                    logits = (original_logits + logits) / 2  # Add to original logits and average
                else:  # none
                    logits = torch.mm(F.normalize(original_query_features, p=2, dim=-1), F.normalize(prototypes, p=2, dim=-1).t())
                    
                
            acc = utils.count_acc(logits, query_y).item()
            acc_list.append(acc)
                
        acc, confidence = utils.compute_confidence_interval(acc_list)
        self.log(f"TTA Accuracy: {acc:.4f} ± {confidence:.4f}")
        with open(os.path.join(self.config['results_dir'], f'{acc:.4f}+{confidence:.4f}.json'), 'a') as f:
            json.dump({"acc": acc, "confidence": confidence, "acc_list": acc_list}, f, indent=4)


    def _finetune(self, support_x, support_y):
        iters = 5
        lr = self.config.get('inner_lr', 1e-5)
        
        # Freeze BN layers
        for module in self.network.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                module.eval()
                module.requires_grad_(False)  

        if self.config.get("support_finetune", None) == "linear":
            temp_classifier = nn.Linear(self.network.hdim, self.config['test_sampler']['way']).to(self.device)
            parameters = list(temp_classifier.parameters()) + list(self.network.parameters())
            optimizer = torch.optim.AdamW(parameters, lr=lr)
            for iter in range(iters):
                feats = self.network(support_x)  # [Ns, D]
                logits = temp_classifier(feats)  # [Ns, N]
                loss = F.cross_entropy(logits, support_y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        elif self.config.get("support_finetune", None) == "proto_linear":
            temp_classifier = nn.Linear(self.network.hdim, self.config['test_sampler']['way']).to(self.device)
            feats = self.network(support_x)  # [Ns, D]
            # Compute prototypes
            one_hot = F.one_hot(support_y, self.config['test_sampler']['way']).float()  # (n*k, num_class)
            prototypes = one_hot.T @ feats  # (num_class, feature_dim)
            prototypes = prototypes / one_hot.sum(dim=0, keepdim=True).T  # Prevent division by zero
            prototypes = F.normalize(prototypes, p=2, dim=1)  # L2 normalization

            with torch.no_grad():
                temp_classifier.weight.copy_(prototypes)
                temp_classifier.bias.zero_()

            parameters = list(temp_classifier.parameters()) + list(self.network.parameters())
            optimizer = torch.optim.AdamW(parameters, lr=lr)
            
            for iter in range(iters):
                feats = self.network(support_x)  # [Ns, D]
                logits = temp_classifier(feats)  # [Ns, N]
                loss = F.cross_entropy(logits, support_y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        elif self.config.get("support_finetune", None) == "proto":
            optimizer = torch.optim.AdamW(self.network.parameters(), lr=lr)
            for iter in range(iters):
                feats = self.network(support_x)  # [Ns, D]
                # Compute prototypes
                one_hot = F.one_hot(support_y, self.config['test_sampler']['way']).float()  # (n*k, num_class)
                prototypes = one_hot.T @ feats  # (num_class, feature_dim)
                prototypes = prototypes / one_hot.sum(dim=0, keepdim=True).T  # Prevent division by zero
                # Compute logits
                logits = torch.mm(F.normalize(feats, p=2, dim=-1), F.normalize(prototypes, p=2, dim=-1).t())
                loss = F.cross_entropy(logits * self.scale, support_y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        elif self.config.get("support_finetune", None) == "loo":
            optimizer = torch.optim.AdamW(self.network.parameters(), lr=lr)
            for iter in range(iters):
                feats = self.network(support_x)  # [Ns, D]
                num_classes = self.config['test_sampler']['way']
                one_hot = F.one_hot(support_y, num_classes).float()  # [Ns, N]
                
                # Compute sums and counts 
                class_sums = one_hot.T @ feats  # [N, D]
                class_counts = one_hot.sum(dim=0)  # [N]
                
                # Expand dimensions for vectorized calculation
                # [Ns, N, D] = Contribution of each sample to each class
                expanded_feats = feats.unsqueeze(1).expand(-1, num_classes, -1)  # [Ns, N, D]
                expanded_one_hot = one_hot.unsqueeze(2)  # [Ns, N, 1]
                
                # Contribution of each sample to its own class
                self_contributions = expanded_one_hot * expanded_feats  # [Ns, N, D]
                
                # LOO class sums: Subtract current sample's contribution from total sum
                loo_class_sums = class_sums.unsqueeze(0) - self_contributions  # [Ns, N, D]
                
                # LOO counts: Subtract current sample's one-hot from counts
                loo_class_counts = class_counts.unsqueeze(0) - one_hot  # [Ns, N]
                
                # Compute LOO prototypes
                loo_prototypes = loo_class_sums / (loo_class_counts.unsqueeze(2) + 1e-12)  # [Ns, N, D]
                
                # Normalize and compute similarity
                norm_feats = F.normalize(feats, p=2, dim=-1)  # [Ns, D]
                norm_loo_prototypes = F.normalize(loo_prototypes, p=2, dim=-1)  # [Ns, N, D]
                
                # Compute similarity: Use corresponding LOO prototype for each sample i
                logits = torch.sum(
                    norm_feats.unsqueeze(1) * norm_loo_prototypes, 
                    dim=-1
                )  # [Ns, N]
                
                loss = F.cross_entropy(logits * self.scale, support_y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        

    def run(self, only_test=False):
        if only_test:
            self.tta_test()
            return
        else:
            self.train()
            self.config['test_weights_path'] = os.path.join(self.config['results_dir'], 'best_model.pth')
            self.tta_test()
            
