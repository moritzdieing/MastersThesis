
import torch
import geopandas as gpd
import pandas as pd

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.data.empirical_preproc import create_crossval_loaders
from DeepHill.model.deephill_model import DeepHillModel
from DeepHill.model.deephill_weibull_model import DeepHillWeibullModel
from DeepHill.model.benchmark_model import BenchmarkMLP
from DeepHill.training.lightning_module import DeepHillLightningModule
from DeepHill.evaluation.evaluate_model import evaluate_single_model

from scripts.utils import get_folder_path

def load_predictions(hill_alpha=0, overwrite_location=None, data_location=None, add_to_metadata=False, evaluate=False):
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

    if data_location is not None:
        data_cfg.data_location = data_location
    _, _, test_loaders, test_stats = create_crossval_loaders(
        data_cfg.folds, 
        data_cfg.batch_size,
        data_cfg.data_location,
        weibull=train_cfg.weibull,
        overwrite_location=overwrite_location
    )
    
    predictions, targets = [], []
    spatial_predictions = []

    for fold in range(data_cfg.folds):
        if train_cfg.benchmark:
            model_folder = f'benchmark_{get_folder_path(data_cfg, train_cfg.benchmark)}'
            filename = 'mlp-benchmark'
            model = BenchmarkMLP(outputs=train_cfg.outputs)
        else:
            filename = 'deep-hill-best-model'
            if train_cfg.weibull:
                model_folder = f'weibull_{get_folder_path(data_cfg, train_cfg.benchmark)}'
                model = DeepHillWeibullModel(
                    in_channels=model_cfg.in_channels,
                    enc_hidden_dim=model_cfg.enc_hidden_dim,
                    dec_hidden_dim=model_cfg.dec_hidden_dim,
                    blocks=model_cfg.dec_blocks,
                    outputs=train_cfg.outputs,
                    shift_scale=False, # TODO: ALSO CHANGE BACK 
                    evaluate=evaluate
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
        best_model_path = f'results/emp_models/v2/{data_cfg.data_location}/{model_folder}/fold_{fold}/{filename}.ckpt'
        lit_model = DeepHillLightningModule.load_from_checkpoint(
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

    if add_to_metadata:
        spatial_predictions = gpd.GeoDataFrame(
            pd.concat(spatial_predictions, ignore_index=True),
            geometry="geometry"
        )
        return predictions, targets, spatial_predictions
    else:
        # only in this case to make sure it is always in the emp folder
        model_folder = f'emp_models/v2/{data_cfg.data_location}/{model_folder}'
        return predictions, targets, model_folder