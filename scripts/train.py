
import torch

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.data.preprocessing import create_crossval_loaders
from DeepHill.model.deephill_model import DeepHillModel
from DeepHill.training.training import run_training
from DeepHill.training.lightning_module import DeepHillLightningModule

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    
    train_loaders, val_loaders, test_loaders, test_stats = create_crossval_loaders(
        data_cfg.folds, 
        data_cfg.batch_size, 
        data_cfg.vary_resolution, 
        data_cfg.dataset_size, 
        data_cfg.sr_threshold, 
        data_cfg.full_observations
    )
    
    model = DeepHillModel(
        in_channels=model_cfg.in_channels,
        full_obs=data_cfg.full_observations,
        enc_hidden_dim=model_cfg.enc_hidden_dim,
        dec_hidden_dim=model_cfg.dec_hidden_dim,
        blocks=model_cfg.dec_blocks
    )
    
    for fold in range(data_cfg.folds):
        best_model_path = run_training(model, device, train_loaders, val_loaders, test_loaders, train_cfg, data_cfg, fold)
    
