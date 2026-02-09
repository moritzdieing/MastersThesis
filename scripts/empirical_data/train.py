
import torch

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.data.empirical_preproc import create_crossval_loaders
from DeepHill.model.deephill_model import DeepHillModel
from DeepHill.model.deephill_weibull_model import DeepHillWeibullModel
from DeepHill.model.benchmark_model import BenchmarkMLP
from DeepHill.training.training import run_training
from DeepHill.training.lightning_module import DeepHillLightningModule

from scripts.utils import get_folder_path

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)

    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()

    # set since always fixed:
    data_cfg.full_observations = False
    data_cfg.vary_resolution = True

    # have this currently
    train_cfg.outputs = 1

    train_loaders, val_loaders, test_loaders, test_stats = create_crossval_loaders(
        data_cfg.folds, 
        data_cfg.batch_size
    )

    fine_folder = '/fine_grid' if data_cfg.fine_grid else ''
    if train_cfg.benchmark:
        model_folder = f'emp_models{fine_folder}/benchmark_{get_folder_path(data_cfg, train_cfg.benchmark)}'
        filename = 'mlp-benchmark'
        model = BenchmarkMLP()
    else:
        filename = 'deep-hill-best-model'
        if train_cfg.weibull:
            model_folder = f'emp_models{fine_folder}/weibull_{get_folder_path(data_cfg, train_cfg.benchmark)}'
            model = DeepHillWeibullModel(
                in_channels=model_cfg.in_channels,
                enc_hidden_dim=model_cfg.enc_hidden_dim,
                dec_hidden_dim=model_cfg.dec_hidden_dim,
                blocks=model_cfg.dec_blocks,
                outputs=train_cfg.outputs,
                shift_scale=False
            )
        else:
            model_folder = f'emp_models{fine_folder}/model_{get_folder_path(data_cfg, train_cfg.benchmark)}'
            model = DeepHillModel(
                in_channels=model_cfg.in_channels,
                enc_hidden_dim=model_cfg.enc_hidden_dim,
                dec_hidden_dim=model_cfg.dec_hidden_dim,
                blocks=model_cfg.dec_blocks,
                outputs=train_cfg.outputs
            )

    for fold in range(data_cfg.folds):
        best_model_path = run_training(model, device, train_loaders, val_loaders, test_loaders, train_cfg, data_cfg, model_folder, filename, fold)
    print("Done!")