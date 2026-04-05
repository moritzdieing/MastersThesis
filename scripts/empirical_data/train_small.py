import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

import torch

from DipsNet.config import DataConfig, ModelConfig, TrainingConfig
from DipsNet.data.empirical_preproc import create_crossval_loaders
from DipsNet.model.dipsnet_benchmark import DIPSnetBenchmark
from DipsNet.model.dipsnet_model_model import DIPSnetSmall, DIPSnet
from DipsNet.model.benchmark_model import BenchmarkMLP
from DipsNet.training.training import run_training
from DipsNet.training.lightning_module import DipsNetLightningModule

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
    model_cfg.outputs = 1

    # vary depending on model
    center_crop = 25

    train_loaders, val_loaders, test_loaders, test_stats = create_crossval_loaders(
        data_cfg.folds, 
        data_cfg.batch_size,
        f'czechAbl15x15',
        weibull=True,
        center_crop=center_crop
    )

    filename = 'deep-hill-best-model'
    # for eva with 5e-4 and 5
    # canada with 2e-3 and 7
    train_cfg.lr = 5e-4
    train_cfg.patience = 5
    model_folder = f'emp_models/v2/czechAbl{center_crop}x{center_crop}/weibull_{get_folder_path(data_cfg, train_cfg.benchmark)}'
    if center_crop == 15:
        model = DIPSnetSmall(
            in_channels=model_cfg.in_channels,
            enc_hidden_dim=model_cfg.enc_hidden_dim,
            dec_hidden_dim=model_cfg.dec_hidden_dim,
            blocks=model_cfg.dec_blocks,
            outputs=model_cfg.outputs,
        )
    else:
        model = DIPSnet(
            in_channels=model_cfg.in_channels,
            enc_hidden_dim=model_cfg.enc_hidden_dim,
            dec_hidden_dim=model_cfg.dec_hidden_dim,
            blocks=model_cfg.dec_blocks,
            outputs=model_cfg.outputs,
        )

    for fold in range(data_cfg.folds):
        best_model_path = run_training(model, device, train_loaders, val_loaders, test_loaders, train_cfg, data_cfg, model_folder, filename, fold)
    print("Done!")