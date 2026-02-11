import os
import json
from networkx import config
from tqdm import tqdm
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader

from .. import dataloaders, utils


class BaseTrainer:
    def __init__(self, config):
        self.config = config
        self.device = config['device']
        self.results_dir = config['results_dir']
        self.log = lambda msg: utils.print_log(msg, config['log_path'])
        self.timer = utils.Timer()

    def get_classification_loader(self, split):
        """
        config must include the following fields:
            - dataset: dataset name
            - train_split / val_split / test_split: dataset split name (sometimes test set is used for validation, so distinction is needed)
            - train_transform / val_transform / test_transform: data augmentation config
            - batch_size: batch size
        """
        transform = dataloaders.make_transform(**self.config[f'{split}_transform'])
        dataset = dataloaders.make_dataset(name=self.config['dataset'], split=self.config[f'{split}_split'], transform=transform)
        return DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=(split == 'train'), num_workers=8, pin_memory=True)

    def get_few_shot_loader(self, split):
        transform = dataloaders.make_transform(**self.config[f'{split}_transform'])
        dataset = dataloaders.make_dataset(name=self.config['dataset'], split=self.config[f'{split}_split'], transform=transform)
        sampler = dataloaders.make_sampler(dataset.labels, **self.config[f'{split}_sampler'])
        return DataLoader(dataset, batch_sampler=sampler, num_workers=8, pin_memory=True)
    
    def get_task_loader(self, split):
        dataset_name = self.config['dataset']
        sampler_name = self.config[f'{split}_sampler']['name']
        way = self.config[f'{split}_sampler']['way']
        shot = self.config[f'{split}_sampler']['shot']
        seed = self.config.get('seed')

        json_path = os.path.join("tasks", f"{dataset_name}_{split}_{sampler_name}_{way}way_{shot}shot_seed{seed}.json")
        
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                indices_history = json.load(f)['indices_history']
            self.log(f"Loaded task list {json_path}.")
        else:
            self.log(f"Task list {json_path} does not exist, generating...")
            _, indices_history = utils.save_tasks(dataset_name, split, seed, **self.config[f'{split}_sampler'])
            self.log("Task list saved.")

        transform = dataloaders.make_transform(**self.config[f'{split}_transform'])
        dataset = dataloaders.make_dataset(name=self.config['dataset'], split=self.config[f'{split}_split'], transform=transform)
        task_sampler = utils.TaskSampler(indices_history)
        return DataLoader(dataset, batch_sampler=task_sampler, num_workers=8, pin_memory=True)

    def get_tta_loader(self, split):
        dataset_name = self.config['dataset']
        sampler_name = self.config[f'{split}_sampler']['name']
        way = self.config[f'{split}_sampler']['way']
        shot = self.config[f'{split}_sampler']['shot']
        seed = self.config.get('seed')

        json_path = os.path.join("tasks", f"{dataset_name}_{split}_{sampler_name}_{way}way_{shot}shot_seed{seed}.json")
        
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                indices_history = json.load(f)['indices_history']
            self.log(f"Loaded task list {json_path}.")
        else:
            self.log(f"Task list {json_path} does not exist, generating...")
            _, indices_history = utils.save_tasks(dataset_name, split, seed, **self.config[f'{split}_sampler'])
            self.log("Task list saved.")

        dataset = dataloaders.make_tta_dataset(**self.config['tta_dataset'])
        task_sampler = utils.TaskSampler(indices_history)
        return DataLoader(dataset, batch_sampler=task_sampler, num_workers=8, pin_memory=True)
        
        

        
