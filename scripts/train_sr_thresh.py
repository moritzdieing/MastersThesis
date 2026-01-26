import torch

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.data.preprocessing import create_crossval_loaders
from DeepHill.model.deephill_model import DeepHillModel
from DeepHill.model.benchmark_model import BenchmarkMLP
from DeepHill.training.training import run_training
from DeepHill.training.lightning_module import DeepHillLightningModule

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    
    sr_threshs = [0.9,0.7,0.5,0.3]
    for sr_thresh in sr_threshs:
        data_cfg.sr_threshold = sr_thresh
        train_loaders, val_loaders, test_loaders, test_stats = create_crossval_loaders(
            data_cfg.folds, 
            data_cfg.batch_size, 
            data_cfg.vary_resolution, 
            data_cfg.dataset_size, 
            data_cfg.sr_threshold, 
            data_cfg.full_observations
        )
        
        res_str = 'var' if data_cfg.vary_resolution else 'fix'
        obs_str = 'full' if data_cfg.full_observations else 'partial'
        model_folder = f'sr_models/model_{obs_str}_obs_{res_str}_res'
        filename = f'deep-hill-best-model-sr-thresh{sr_thresh}'
        model = DeepHillModel(
            in_channels=model_cfg.in_channels,
            full_obs=data_cfg.full_observations,
            enc_hidden_dim=model_cfg.enc_hidden_dim,
            dec_hidden_dim=model_cfg.dec_hidden_dim,
            blocks=model_cfg.dec_blocks
        )
        
        for fold in range(data_cfg.folds):
            best_model_path = run_training(model, device, train_loaders, val_loaders, test_loaders, train_cfg, data_cfg, model_folder, filename, fold)
        
