import torch

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.data.preprocessing import create_crossval_loaders
from DeepHill.model.deephill_model import DeepHillModel
from DeepHill.training.training import run_training
from DeepHill.training.lightning_module import DeepHillLightningModule

def main():
    # Currently set this here, maybe change later    
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    
    data_cfg.sr_grid = False
    train_loaders, val_loaders, test_loaders, test_stats = create_crossval_loaders(
        data_cfg.folds, 
        data_cfg.batch_size, 
        data_cfg.vary_resolution, 
        data_cfg.dataset_size,
        data_cfg.threshold_loading, 
        data_cfg.sr_threshold, 
        data_cfg.full_observations,
        data_cfg.sr_grid
    )
    model = DeepHillModel(
        in_channels=model_cfg.in_channels,
        enc_hidden_dim=model_cfg.enc_hidden_dim,
        dec_hidden_dim=model_cfg.dec_hidden_dim,
        blocks=model_cfg.dec_blocks
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    best_model_path = run_training(model, train_loaders, val_loaders, test_loaders, train_cfg, data_cfg, 0)
    lit_model = DeepHillLightningModule.load_from_checkpoint(
        checkpoint_path=best_model_path,
        model=model,
        lr=train_config.lr, weight_decay=train_config.weight_decay
    )
    lit_model.eval()
    lit_model.freeze()

    
    
    
    
if __name__ == "__main__":
    main()