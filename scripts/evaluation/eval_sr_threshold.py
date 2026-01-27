import statistics
import numpy as np
import torch

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.evaluation.plot_sr_thresh import plot_sr_thresh
from collections import defaultdict
from sklearn.metrics import mean_squared_error
from DeepHill.data.preprocessing import create_crossval_loaders
from DeepHill.training.lightning_module import DeepHillLightningModule
from DeepHill.evaluation.evaluate_model import evaluate_single_model
from DeepHill.model.deephill_model import DeepHillModel


from scripts.evaluation.load_predictions import load_predictions

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg, model_cfg, train_cfg = DataConfig(), ModelConfig(), TrainingConfig()
    res_str = 'var' if data_cfg.vary_resolution else 'fix'
    obs_str = 'full' if data_cfg.full_observations else 'partial'
    base_folder = f'results/sr_models/model_{obs_str}_obs_{res_str}_res/'
    sr_threshs = [0.3,0.5,0.7,0.9,1.0]
    hill_alpha = 0

    sr_dict = defaultdict(list)
    extrapolate_only = False
    # data_cfg.full_observations = True # eval on full obs. data
    for sr_thresh in sr_threshs:
        data_cfg.sr_threshold = sr_thresh
        _, _, test_loaders, test_stats = create_crossval_loaders(
            data_cfg.folds, 
            data_cfg.batch_size, 
            data_cfg.vary_resolution, 
            data_cfg.dataset_size, 
            data_cfg.sr_threshold, 
            data_cfg.threshold_loading,
            data_cfg.full_observations
        )
        for fold in range(data_cfg.folds):
            best_model_path = base_folder + f'fold_{fold}/deep-hill-best-model-sr-thresh{sr_thresh}'
            model = DeepHillModel(
                in_channels=model_cfg.in_channels,
                full_obs=data_cfg.full_observations,
                enc_hidden_dim=model_cfg.enc_hidden_dim,
                dec_hidden_dim=model_cfg.dec_hidden_dim,
                blocks=model_cfg.dec_blocks
            )
            lit_model = DeepHillLightningModule.load_from_checkpoint(
                checkpoint_path=best_model_path,
                model=model,
                lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
            )
            predictions, targets = evaluate_single_model(lit_model, device, test_loaders[fold], test_stats[fold], hill_alpha)
            mse = mean_squared_error(np.array(predictions), np.array(targets))
            sr_dict[sr_thresh].append(mse)
        print(sr_dict)

    for key, val_list in sr_dict.items():
        sr_dict[key] = {
            'mean': statistics.mean(val_list),
            'std' : statistics.stdev(val_list)
        }

    plot_sr_thresh(sr_dict, model_folder, hill_idx)


