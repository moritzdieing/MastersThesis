
import torch
import geopandas as gpd
import pandas as pd

from DipsNet.config import DataConfig, ModelConfig, TrainingConfig
from DipsNet.data.empirical_preproc import create_crossval_loaders
from DipsNet.model.dipsnet_benchmark import DIPSnetBenchmark
from DipsNet.model.dipsnet_model_model import DIPSnetSmall, DIPSnet
from DipsNet.model.benchmark_model import BenchmarkMLP
from DipsNet.training.lightning_module import DipsNetLightningModule
from DipsNet.evaluation.evaluate_model import evaluate_single_model

from scripts.utils import get_folder_path

# this is only used for the context ablation study
def load_predictions_small(hill_alpha=0, overwrite_location=None, data_location=None, center_crop=15):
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
    model_cfg.outputs = 1

    if data_location is not None:
        data_cfg.data_location = data_location
    _, _, test_loaders, test_stats = create_crossval_loaders(
        data_cfg.folds, 
        data_cfg.batch_size,
        data_cfg.data_location,
        weibull=train_cfg.weibull,
        overwrite_location=overwrite_location,
        center_crop=center_crop
    )
    
    predictions, targets = [], []
    spatial_predictions = []

    for fold in range(data_cfg.folds):
        filename = 'deep-hill-best-model'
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

        best_model_path = f'results/emp_models/v2/czechAbl{center_crop}x{center_crop}/weibull_partial_obs_var_res/fold_{fold}/{filename}.ckpt'
        lit_model = DipsNetLightningModule.load_from_checkpoint(
            checkpoint_path=best_model_path,
            model=model,
            lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
        )
        p, t = evaluate_single_model(lit_model, device, test_loaders[fold], test_stats[fold], hill_alpha, empirical_data=data_cfg.empirical_data)
        predictions.append(p)
        targets.append(t)

        if add_to_metadata:
            metadata_path = f'data/empirical_data/{overwrite_location}/fold_{fold}_test.parquet'
            metadata = gpd.read_parquet(metadata_path)

            metadata["pred_sr"] = p
            metadata["target_sr"] = t
            metadata["fold"] = fold
            spatial_predictions.append(metadata)

    return predictions, targets