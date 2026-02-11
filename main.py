import argparse
import yaml
import os
from datetime import datetime
import src.utils as utils
import src.trainers as trainers


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", type=str, required=True, help="Trainer name")
    parser.add_argument("--config", type=str, required=True, help="Path to the config file")
    parser.add_argument("--only_test", action="store_true", help="Only run testing")
    
    parser.add_argument("--dataset", type=str, default=None, help="Dataset to override the config file")
    # Add parameters to override configuration here
    parser.add_argument("--version", type=str, default=None, help="Version info for the experiment, first level dir under results/")
    parser.add_argument("--tag", type=str, default=None, help="Tag for the experiment, second level dir under results/<dataset>_<version>/<tag>_<time_stamp>/")
    parser.add_argument("--gpu", type=int, default=None, help="GPU id to use")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate to override the config file")
    parser.add_argument("--temperature", type=float, default=None, help="Temperature to override the config file")
    parser.add_argument("--network", type=str, default=None, help="Network architecture to override the config file")
    parser.add_argument("--label_smoothing", type=float, default=None, help="Label smoothing to override the config file")
    parser.add_argument("--aux_weight", type=float, default=None, help="Lambda for auxiliary loss to override the config file")

    parser.add_argument("--drop_rate", type=float, default=None, help="Drop rate to override the config file")
    parser.add_argument("--block_ratio", type=float, default=None, help="Block ratio to override the config file")
    parser.add_argument("--views", type=int, default=None, help="Number of TTA views to override the config file")
    parser.add_argument("--support_finetune", type=str, default=None, help="Support set finetuning method to override the config file")
    parser.add_argument("--inner_lr", type=float, default=None, help="Inner loop learning rate for support set finetuning to override the config file")

    parser.add_argument("--model", type=str, default=None, help="Model type to override the config file")
    parser.add_argument("--forward_mode", type=str, default=None, help="Forward mode to override the config file")
    parser.add_argument("--feature_norm", type=str, default=None, help="Feature normalization method to override the config file")

    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs to override the config file")
    parser.add_argument("--train_weights_path", type=str, default=None, help="Path to pre-trained weights for meta-training")
    parser.add_argument("--test_weights_path", type=str, default=None, help="Path to pre-trained weights for testing")
    parser.add_argument("--seed", type=int, default=None, help="Random seed to override the config file")
    parser.add_argument("--shot", type=int, default=None, help="Number of shots to override the config file")
    parser.add_argument("--num_episodes", type=int, default=None, help="Number of test episodes to override the config file")
    parser.add_argument("--warmup_epochs", type=int, default=None, help="Number of warmup epochs to override the config file")
    parser.add_argument("--scale", type=float, default=None, help="scale parameter to override the config file")
    args = parser.parse_args()
    
    ############################ Setup Environment ############################
    # Read config file, override with command line args
    with open(os.path.join('configs', args.config), "r") as f:
        config = yaml.safe_load(f)
    config = utils.update_config_by_args(config, args)
    config['config'] = args.config  # Save config file path
    
    # Set random seed, environment and device
    seed = config.get('seed', 0)
    gpu = config.get('gpu', 0)
    utils.set_seed(seed)
    device, env = utils.set_device(gpu)
    config['device'] = str(device)
    config['env'] = env

    # Set paths, save logs and configuration
    time_stamp = datetime.now().strftime('%Y-%m-%d_%H:%M:%S')
    results_dir = os.path.join("results", f'{config["dataset"]}_{config["version"]}', f'{config["tag"]}_{time_stamp}')
    os.makedirs(results_dir, exist_ok=True)
    config['results_dir'] = results_dir
    config['log_path'] = os.path.join(results_dir, 'log.txt')
    with open(os.path.join(results_dir, "config.yaml"), "w") as f:  # Save configuration file
        yaml.dump(config, f)
    #####################################################################

    # pipeline
    pipeline = trainers.make_trainer(args.trainer, config)
    pipeline.run(args.only_test)
    print('Done!')

    