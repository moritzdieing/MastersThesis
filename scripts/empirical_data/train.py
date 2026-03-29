import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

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
    model_cfg.outputs = 1

    train_loaders, val_loaders, test_loaders, test_stats = create_crossval_loaders(
        data_cfg.folds, 
        data_cfg.batch_size,
        data_cfg.data_location,
        weibull=train_cfg.weibull
    )

    if train_cfg.benchmark:
        train_cfg.lr = 1e-3
        train_cfg.patience = 5
        model_folder = f'emp_models/v2/{data_cfg.data_location}/benchmark_{get_folder_path(data_cfg, train_cfg.benchmark)}'
        filename = 'mlp-benchmark'
        model = BenchmarkMLP(outputs=model_cfg.outputs)
    else:
        filename = 'deep-hill-best-model'
        if train_cfg.weibull:
            # for eva with 5e-4 and 5
            # canadawith 2e-3 and 7
            train_cfg.lr = 2e-3
            train_cfg.patience = 7
            model_folder = f'emp_models/v2/{data_cfg.data_location}/weibull_{get_folder_path(data_cfg, train_cfg.benchmark)}'
            model = DeepHillWeibullModel(
                in_channels=model_cfg.in_channels,
                enc_hidden_dim=model_cfg.enc_hidden_dim,
                dec_hidden_dim=model_cfg.dec_hidden_dim,
                blocks=model_cfg.dec_blocks,
                outputs=model_cfg.outputs,
                shift_scale=False # set this back to false, just testing for extrapolation
            )
        else:
            train_cfg.lr = 5e-4
            train_cfg.patience = 5
            model_folder = f'emp_models/v2/{data_cfg.data_location}/model_{get_folder_path(data_cfg, train_cfg.benchmark)}'
            model = DeepHillModel(
                in_channels=model_cfg.in_channels,
                enc_hidden_dim=model_cfg.enc_hidden_dim,
                dec_hidden_dim=model_cfg.dec_hidden_dim,
                blocks=model_cfg.dec_blocks,
                outputs=model_cfg.outputs
            )

    for fold in range(data_cfg.folds):
        best_model_path = run_training(model, device, train_loaders, val_loaders, test_loaders, train_cfg, data_cfg, model_folder, filename, fold)
    print("Done!")