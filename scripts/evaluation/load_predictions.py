
import torch

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.data.preprocessing import create_crossval_loaders
from DeepHill.model.deephill_model import DeepHillModel
from DeepHill.model.benchmark_model import BenchmarkMLP
from DeepHill.training.lightning_module import DeepHillLightningModule
from DeepHill.evaluation.evaluate_model import evaluate_single_model

def load_predictions(hill_alpha=0):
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
        data_cfg.threshold_loading,
        data_cfg.full_observations
    )
    
    # model folder used to load the best models
    res_str = 'var' if data_cfg.vary_resolution else 'fix'
    obs_str = 'full' if data_cfg.full_observations else 'partial'
    model_folder = f'model_{obs_str}_obs_{res_str}_res'
    
    predictions, targets = [], []
    for fold in range(data_cfg.folds):
        if train_cfg.benchmark:
            model_folder = f'benchmark_{obs_str}_obs_{res_str}_res'
            filename = 'mlp-benchmark'
            model = BenchmarkMLP()
        else:
            model_folder = f'model_{obs_str}_obs_{res_str}_res'
            filename = 'deep-hill-best-model'
            model = DeepHillModel(
                in_channels=model_cfg.in_channels,
                full_obs=data_cfg.full_observations,
                enc_hidden_dim=model_cfg.enc_hidden_dim,
                dec_hidden_dim=model_cfg.dec_hidden_dim,
                blocks=model_cfg.dec_blocks
            )
        best_model_path = f'results/models/{model_folder}/fold_{fold}/{filename}.ckpt'
        lit_model = DeepHillLightningModule.load_from_checkpoint(
            checkpoint_path=best_model_path,
            model=model,
            lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
        )
        p, t = evaluate_single_model(lit_model, device, test_loaders[fold], test_stats[fold], hill_alpha)
        predictions.append(p)
        targets.append(t)
    return predictions, targets, model_folder