import os
import json
from tqdm import tqdm
import torch
import torch.nn.functional as F

from .base import BaseTrainer
from .factory import register_trainer
from .. import networks, utils


@register_trainer('pretrainer')
class PreTrainer(BaseTrainer):
    def __init__(self, config):
        super().__init__(config)
        self.network = networks.make_backbone(**self.config['network'])
        self.classifier = networks.make_classifier(**self.config['classifier'])
        self.encoder = utils.NetworkClassifier(self.network, self.classifier).to(self.device)

        self.optimizer = networks.make_optimizer(self.encoder.parameters(), **self.config['optimizer'])
        self.scheduler = networks.make_scheduler(self.optimizer, **self.config['scheduler']) if self.config.get('scheduler') else None
        self.log(f"Backbone: {self.config['network']['name']}, params: {utils.count_parameters(self.encoder)}, {self.config['train_transform']['name']}, imagesize: {self.config['train_transform']['image_size']}, batch_size: {self.config['batch_size']}, drop_rate: {self.config['network']['drop_rate']}, block_ratio: {self.config['network'].get('block_ratio', 0.0)}")

    
    def train(self):
        self.log("\nEntering training mode...") 
        train_loader = self.get_classification_loader('train')
        self._val_loader = None  # Lazy initialization
        if hasattr(self.network, 'set_drop_progress'):
            self.network.set_drop_progress(self.config['epochs'] * len(train_loader))  # Set total steps for linearly increasing drop_rate

        train_loss_list, train_acc_list, lr_list = [], [], []
        best_acc, best_epoch, val_loss_list, val_acc_list, val_epochs = 0., 0, [], [], []
        
        for epoch in range(self.config['epochs']):
            train_loss, train_acc = utils.Averager(), utils.Averager()
            current_lr = self.optimizer.param_groups[0]['lr']
            lr_list.append(current_lr)
            self.encoder.train()
            for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config['epochs']}, lr= {current_lr:.6f}"):
                x, y = x.to(self.device), y.to(self.device)
                y_pred = self.encoder(x)
                acc = utils.count_acc(y_pred, y)
                loss = F.cross_entropy(y_pred, y)
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

                train_loss.update(loss.item())
                train_acc.update(acc.item())
            
            self.scheduler.step() if self.scheduler else None
            train_loss_list.append(train_loss.mean)
            train_acc_list.append(train_acc.mean)
            self.log(f"train loss: {train_loss.mean:.4f}, train acc: {train_acc.mean:.4f}")
            
            # Validate every val_interval epochs, first and last are mandatory
            if (epoch + 1) % self.config.get('val_interval', 1) == 0 or epoch == self.config['epochs'] - 1 or epoch == 0:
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
        torch.save(dict(params=self.encoder.state_dict()), os.path.join(self.results_dir, 'last_model.pth'))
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
    
    
    def cosine_logits(self, task):
        # # Compute features
        # features = self.network(task.x)  # (n*k + q*k, feature_dim)
        # support_features = features[: -task._split_index]  # n*k, feature_dim
        # query_features = features[-task._split_index:]  # q*k, feature_dim
        # Compute features
        support_features = self.network(task.support_set[0])  # n*k, feature_dim
        query_features = self.network(task.query_set[0])  # q*k, feature_dim
        # Compute prototypes
        one_hot = F.one_hot(task.support_set[1], task.way).float()  # (n*k, num_class)
        prototypes = one_hot.T @ support_features  # (num_class, feature_dim)
        prototypes = prototypes / one_hot.sum(dim=0, keepdim=True).T  # Prevent division by zero
        # Compute cosine similarity
        logits = torch.mm(F.normalize(query_features, p=2, dim=-1), F.normalize(prototypes, p=2, dim=-1).t())
        return logits 

    def val(self):
        if self._val_loader is None:
            self._val_loader = self.get_task_loader('val')
            
        self.encoder.eval()
        val_loss, val_acc = [], []
        for x, y in tqdm(self._val_loader, desc="Validating:"):
            task = utils.Task(x, y, self.config['val_sampler']['query'], self.device)
            with torch.no_grad():
                query_y_pred = self.cosine_logits(task)
            loss = F.cross_entropy(query_y_pred, task.query_set[1])  # tensor with device
            acc = utils.count_acc(query_y_pred, task.query_set[1])  # tensor with device

            val_loss.append(loss.item())
            val_acc.append(acc.item())

        val_loss, _ = utils.compute_confidence_interval(val_loss)
        val_acc, _ = utils.compute_confidence_interval(val_acc)
        return val_loss, val_acc
    
    
    def test(self):
        # Build model
        self.log("\nEntering test mode...")
        weights_path = self.config.get('test_weights_path', None)
        if weights_path is None:
            raise ValueError("Test mode requires pre-trained weights path 'test_weights_path'.")
        
        utils.load_weights(self.encoder, weights_path)
        self.encoder.eval()

        # 1-shot
        acc_list = []
        test_loader = self.get_task_loader('test')
        for x, y in tqdm(test_loader, desc="Testing:"):
            task = utils.Task(x, y, query=15, device=self.device)
            with torch.no_grad():
                query_y_pred = self.cosine_logits(task)
            acc = utils.count_acc(query_y_pred, task.query_set[1]).item()
            acc_list.append(acc)
                
        acc, confidence = utils.compute_confidence_interval(acc_list)
        self.log(f"Accuracy: {acc:.4f} ± {confidence:.4f}")
        with open(os.path.join(self.config['results_dir'], f'{acc:.4f}+{confidence:.4f}.json'), 'a') as f:
            json.dump({"acc": acc, "confidence": confidence, "acc_list": acc_list}, f, indent=4)

        # 5-shot
        self.config[f'test_sampler']['shot'] = 5
        acc_list_5shot = []
        test_loader_5shot = self.get_task_loader('test')
        for x, y in tqdm(test_loader_5shot, desc="Testing:"):
            task = utils.Task(x, y, query=15, device=self.device)
            with torch.no_grad():
                query_y_pred = self.cosine_logits(task)
            acc = utils.count_acc(query_y_pred, task.query_set[1]).item()
            acc_list_5shot.append(acc)
                
        acc, confidence = utils.compute_confidence_interval(acc_list_5shot)
        self.log(f"5-Shot Accuracy: {acc:.4f} ± {confidence:.4f}")
        with open(os.path.join(self.config['results_dir'], f'{acc:.4f}+{confidence:.4f}_5shot.json'), 'a') as f:
            json.dump({"acc": acc, "confidence": confidence, "acc_list": acc_list_5shot}, f, indent=4)

    def run(self, only_test=False):
        if only_test:
            self.test()
            return
        else:
            self.train()
            self.config['test_weights_path'] = os.path.join(self.config['results_dir'], 'best_model.pth')
            self.test()

                
