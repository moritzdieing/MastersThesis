import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import torch

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.data.preprocessing import create_crossval_loaders
from DeepHill.model.deephill_model import DeepHillModel
from DeepHill.model.deephill_weibull_model import DeepHillWeibullModel
from DeepHill.model.benchmark_model import BenchmarkMLP
from DeepHill.training.training import run_training
from DeepHill.training.lightning_module import DeepHillLightningModule
from DeepHill.model.benchmark_weibull import BenchmarkWeibull

from scripts.utils import get_folder_path

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    
    train_loaders, val_loaders, test_loaders, test_stats = create_crossval_loaders(
        data_cfg.folds, 
        data_cfg.batch_size, 
        data_cfg.vary_resolution, 
        data_cfg.dataset_size,
        data_cfg.threshold_loading, 
        data_cfg.sr_threshold, 
        data_cfg.full_observations,
        data_cfg.sr_grid,
        weibull=train_cfg.weibull
    )
    
    sr_folder = '/sr_unlim' if data_cfg.sr_grid else ''
    if train_cfg.benchmark:
        train_cfg.lr = 1e-3
        train_cfg.patience = 5
        filename = 'mlp-benchmark'
        if train_cfg.weibull:
            model_folder = f'models{sr_folder}/benchmarkWeib_{get_folder_path(data_cfg, train_cfg.benchmark)}'
            model = BenchmarkWeibull()            
        else:
            model_folder = f'models{sr_folder}/benchmark_{get_folder_path(data_cfg, train_cfg.benchmark)}'
            model = BenchmarkMLP()
    else:
        train_cfg.lr = 5e-4
        train_cfg.patience = 5
        filename = 'deep-hill-best-model'
        if train_cfg.weibull:
            model_folder = f'models{sr_folder}/weibullEnc_{get_folder_path(data_cfg, train_cfg.benchmark)}'
            model = DeepHillWeibullModel(
                in_channels=model_cfg.in_channels,
                enc_hidden_dim=model_cfg.enc_hidden_dim,
                dec_hidden_dim=model_cfg.dec_hidden_dim,
                blocks=model_cfg.dec_blocks,
                shift_scale=not data_cfg.sr_grid
            )
        else:
            train_cfg.lr = 5e-4
            train_cfg.patience = 5
            model_folder = f'models{sr_folder}/modelEnc_{get_folder_path(data_cfg, train_cfg.benchmark)}'
            model = DeepHillModel(
                in_channels=model_cfg.in_channels,
                enc_hidden_dim=model_cfg.enc_hidden_dim,
                dec_hidden_dim=model_cfg.dec_hidden_dim,
                blocks=model_cfg.dec_blocks,
            )
    
    for fold in range(data_cfg.folds):
        best_model_path = run_training(model, device, train_loaders, val_loaders, test_loaders, train_cfg, data_cfg, model_folder, filename, fold)
    print("Done!")
