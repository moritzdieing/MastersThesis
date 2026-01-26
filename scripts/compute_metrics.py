import torch

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.data.preprocessing import create_crossval_loaders
from DeepHill.model.deephill_model import DeepHillModel
from DeepHill.training.training import run_training
from DeepHill.training.lightning_module import DeepHillLightningModule
from DeepHill.evaluation.evaluate_model import evaluate_single_model
from DeepHill.evaluation.compute_metrics import MetricComputer

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    
    _, _, test_loaders, test_stats = create_crossval_loaders(
        data_cfg.folds, 
        data_cfg.batch_size, 
        data_cfg.vary_resolution, 
        data_cfg.dataset_size, 
        data_cfg.sr_threshold, 
        data_cfg.full_observations
    )
    
    # model folder used to load the best models
    res_str = 'var' if data_cfg.vary_resolution else 'fix'
    obs_str = 'full' if data_cfg.full_observations else 'partial'
    model_folder = f'model_{obs_str}_obs_{res_str}_res'
    hill_alpha = 0
    
    predictions, targets = [], []
    for fold in range(data_cfg.folds):
        model = DeepHillModel(
            in_channels=model_cfg.in_channels,
            full_obs=data_cfg.full_observations,
            enc_hidden_dim=model_cfg.enc_hidden_dim,
            dec_hidden_dim=model_cfg.dec_hidden_dim,
            blocks=model_cfg.dec_blocks
        )
        best_model_path = f'results/models/{model_folder}/fold_{fold}/deep-hill-best-model.ckpt'
        lit_model = DeepHillLightningModule.load_from_checkpoint(
            checkpoint_path=best_model_path,
            model=model,
            lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
        )
        p, t = evaluate_single_model(lit_model, device, test_loaders[fold], test_stats[fold], hill_alpha)
        predictions.append(p)
        targets.append(t)
        
    metric_computer = MetricComputer(predictions, targets, model_folder, data_cfg.folds, hill_alpha)
    for fold in range(data_cfg.folds):
        metric_computer.compute_fold_metrics(fold)
    metric_computer.compute_complete_metrics()   
    