
import torch

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.data.empirical_preproc import create_crossval_loaders
from DeepHill.model.deephill_model import DeepHillModel
from DeepHill.model.deephill_weibull_model import DeepHillWeibullModel
from DeepHill.model.benchmark_model import BenchmarkMLP
from DeepHill.training.lightning_module import DeepHillLightningModule
from DeepHill.evaluation.evaluate_model import evaluate_single_model

from scripts.utils import get_folder_path

def load_predictions(hill_alpha=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    
    # set since always fixed:
    data_cfg.full_observations = False
    data_cfg.vary_resolution = True
    data_cfg.empirical_data = True

    # have this currently
    train_cfg.outputs = 1

    _, _, test_loaders, test_stats = create_crossval_loaders(
        data_cfg.folds, 
        data_cfg.batch_size
    )
    
    predictions, targets = [], []
    for fold in range(data_cfg.folds):
        if train_cfg.benchmark:
            model_folder = f'benchmark_{get_folder_path(data_cfg, train_cfg.benchmark)}'
            filename = 'mlp-benchmark'
            model = BenchmarkMLP()
        else:
            filename = 'deep-hill-best-model'
            if train_cfg.weibull:
                model_folder = f'weibull_{get_folder_path(data_cfg, train_cfg.benchmark)}'
                model = DeepHillWeibullModel(
                    in_channels=model_cfg.in_channels,
                    enc_hidden_dim=model_cfg.enc_hidden_dim,
                    dec_hidden_dim=model_cfg.dec_hidden_dim,
                    blocks=model_cfg.dec_blocks,
                    outputs=train_cfg.outputs
                )
            else:
                model_folder = f'model_{get_folder_path(data_cfg, train_cfg.benchmark)}'
                model = DeepHillModel(
                    in_channels=model_cfg.in_channels,
                    enc_hidden_dim=model_cfg.enc_hidden_dim,
                    dec_hidden_dim=model_cfg.dec_hidden_dim,
                    blocks=model_cfg.dec_blocks,
                    outputs=train_cfg.outputs
                )
        model_folder = f'fine_grid/{model_folder}' if data_cfg.fine_grid else model_folder
        best_model_path = f'results/emp_models/{model_folder}/fold_{fold}/{filename}.ckpt'
        lit_model = DeepHillLightningModule.load_from_checkpoint(
            checkpoint_path=best_model_path,
            model=model,
            lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
        )
        p, t = evaluate_single_model(lit_model, device, test_loaders[fold], test_stats[fold], hill_alpha, empirical_data=data_cfg.empirical_data)
        predictions.append(p)
        targets.append(t)
    # only in this case to make sure it is always in the emp folder
    model_folder = f'emp_models/{model_folder}'
    return predictions, targets, model_folder