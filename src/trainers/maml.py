import os
import json
from tqdm import tqdm
from copy import deepcopy
import torch
import torch.nn.functional as F
import torch.nn as nn

from .. import networks, utils, models
from .base import BaseTrainer
from .factory import register_trainer


@register_trainer("maml")
class MAMLWorkflow(BaseTrainer):
    def __init__(self, config):
        super().__init__(config)
        # Prepare model
        self.network = networks.make_backbone(**self.config['network'])
        self.classifier = networks.make_classifier(**self.config['classifier'])
        self.aux_classifier = networks.make_classifier(**self.config['aux_classifier'])
        self.aux_encoder = utils.NetworkClassifier(self.network, self.aux_classifier)
        self.encoder = utils.NetworkClassifier(self.network, self.classifier)
        if not self.config.get('train_weights_path'):
            self.log("No pre-trained weights path 'train_weights_path' provided, training will start from random initialization!")
        else:
            utils.load_weights(self.aux_encoder, self.config['train_weights_path'])
        self.model = models.make_model(self.encoder, **self.config['model']).to(self.device)
        self.aux_encoder.to(self.device)
        # Auxiliary loss computation
        self.aux_loss = utils.AuxiliaryClassifierLoss(self.network, self.aux_classifier, weight=self.config.get('aux_weight', 0.0))
        self.aux_loss.log_status(self.log)
        # Optimizer and scheduler
        all_parameters = list(self.encoder.parameters()) + list(self.aux_classifier.parameters())
        self.optimizer = networks.make_optimizer(all_parameters, **self.config['optimizer'])
        self.scheduler = networks.make_scheduler(self.optimizer, **self.config['scheduler']) if self.config.get('scheduler') else None
        self.log(f"Network: {self.config['network']['name']} with drop_rate {self.config['network']['drop_rate']} and block_ratio {self.config['network']['block_ratio']}. Total model parameters: {utils.count_parameters(self.model)}.")
    
    def train(self):
        self.log("\nEntering training mode...")  
        train_loader = self.get_few_shot_loader('train')
        self._val_loader = None  # Lazy initialization
        if hasattr(self.network, 'set_drop_progress'):
            self.network.set_drop_progress(self.config['epochs'] * len(train_loader))

        train_loss_list, train_acc_list, lr_list = [], [], []
        best_acc, best_epoch, val_loss_list, val_acc_list, val_epochs = 0., 0, [], [], []
        patience = self.config.get('patience')

        for epoch in range(self.config['epochs']):
            train_loss, train_acc = utils.Averager(), utils.Averager()
            current_lr = self.optimizer.param_groups[0]['lr']
            lr_list.append(current_lr)
            self.model.train()
            for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config['epochs']}, lr={current_lr:.6f}"):
                aux_loss = self.aux_loss.compute(x, y)

                task = utils.Task(x, y, query=self.config['train_sampler']['query'], device=self.device)
                query_y_pred = self.model(task)/self.config['temperature']
                acc = utils.count_acc(query_y_pred, task.query_set[1])
                loss = F.cross_entropy(query_y_pred, task.query_set[1], label_smoothing=self.config.get('labels_smoothing', 0.0))

                total_loss = loss + aux_loss
                total_loss.backward()
                
                self.optimizer.step()
                self.optimizer.zero_grad()

                train_loss.update(loss.item())
                train_acc.update(acc.item())

            self.scheduler.step() if self.scheduler else None
            train_loss_list.append(train_loss.mean)
            train_acc_list.append(train_acc.mean)
            self.log(f"train loss: {train_loss.mean:.4f}, train acc: {train_acc.mean:.4f}")

            # Validate every val_interval, always validate at first and last epoch
            if (epoch + 1) % self.config.get('val_interval', 1) == 0 or epoch == self.config['epochs'] - 1 or epoch == 0:
                val_loss, val_acc = self.val()

                val_epochs.append(epoch + 1)
                val_loss_list.append(val_loss)
                val_acc_list.append(val_acc)

                if val_acc > best_acc:
                    best_acc = val_acc
                    best_epoch = epoch + 1
                    torch.save(dict(params=self.model.encoder.state_dict()), os.path.join(self.config['results_dir'], f"best_model.pth"))
                    self.log(f"Best model updated!!! val loss: {val_loss:.4f}, val acc: {val_acc:.4f}")
                else:
                    self.log(f"[Best score]: {best_acc:.4f}, [best epoch]: {best_epoch}, val loss: {val_loss:.4f}, val acc: {val_acc:.4f}")
                    if patience is not None and best_epoch > 0:
                        if (epoch + 1) - best_epoch >= patience:
                            self.log(f"Early Stop triggered, stopping at epoch {epoch+1}.")
                            break
            
            # Print ETA
            self.log(f"ETA: {self.timer.measure()}/{self.timer.measure((epoch+1)/self.config['epochs'])}\n")

        # Save training results and plot training curves
        torch.save(dict(params=self.model.state_dict()), os.path.join(self.results_dir, 'last_model.pth'))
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
            
        self.model.eval()
        val_loss, val_acc = [], []
        running_dict = dict(self.model.encoder.named_buffers())
        running_dict_copy = deepcopy(running_dict)
        for x, y in tqdm(self._val_loader, desc="Validating:"):
            task = utils.Task(x, y, self.config['val_sampler']['query'], self.device)
            query_y_pred = self.model.forward_eval(task)/self.config['temperature']
            loss = F.cross_entropy(query_y_pred, task.query_set[1])  # tensor with device
            acc = utils.count_acc(query_y_pred, task.query_set[1])  # tensor with device

            val_loss.append(loss.item())
            val_acc.append(acc.item())

            running_dict.update(running_dict_copy)
        val_loss, _ = utils.compute_confidence_interval(val_loss)
        val_acc, _ = utils.compute_confidence_interval(val_acc)
        return val_loss, val_acc
    

    def test(self):
        # Build model
        self.log("\nEntering test mode...")
        weights_path = self.config.get('test_weights_path', None)
        if weights_path is None:
            raise ValueError("Test mode requires pre-trained weights path 'test_weights_path'.")
        utils.load_weights(self.model.encoder, weights_path)
        self.model.to(self.device)
        self.model.eval()
        params = deepcopy(self.model.encoder.state_dict())

        acc_list = []
        test_loader = self.get_task_loader('test')
        for x, y in tqdm(test_loader, desc="Testing:"):
            task = utils.Task(x, y, self.config['test_sampler']['query'], self.device)
            query_y_pred = self.model.forward_eval(task)
            acc = utils.count_acc(query_y_pred, task.query_set[1])  # tensor with device
            acc_list.append(acc.item())
            self.model.encoder.load_state_dict(params)
                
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

