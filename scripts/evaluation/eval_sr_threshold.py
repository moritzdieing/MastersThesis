import statistics
import numpy as np
import torch
from collections import defaultdict
from sklearn.metrics import mean_squared_error

from DeepHill.config import DataConfig, ModelConfig, TrainingConfig
from DeepHill.evaluation.plot_sr_thresh import plot_sr_thresh, plot_sr_thresh_seaborn, seaborn_plot_sr_thresh_multi, seaborn_plot_sr_thresh_multi_broken, seaborn_plot_sr_thresh_multi_percent
from DeepHill.data.preprocessing import create_crossval_loaders
from DeepHill.training.lightning_module import DeepHillLightningModule
from DeepHill.evaluation.evaluate_model import evaluate_single_model
from DeepHill.evaluation.scatter_results import ScatterPlotter
from DeepHill.model.deephill_model import DeepHillModel
from DeepHill.model.deephill_weibull_model import DeepHillWeibullModel
from DeepHill.model.benchmark_model import BenchmarkMLP
from DeepHill.model.benchmark_weibull import BenchmarkWeibull
from DeepHill.evaluation.compute_metrics import MetricComputer

from scripts.evaluation.load_predictions import load_predictions
from scripts.utils import get_folder_path

def compute_metrcis(data_cfg, model_cfg, train_cfg, hill_alpha=0, store_metrics=False):
    test_suffix = f'checker_test_data_rand_flat_hill_ts25_full_obs.h5'
    # load with test suffix such that the normalization works properly
    if data_cfg.sr_grid:
        test_suffix = 'sr_' + test_suffix
    
    # set False again for model folder function
    data_cfg.full_observations = False

    sr_dict = defaultdict(list)
    for sr_thresh in sr_threshs:
        data_cfg.sr_threshold = sr_thresh
        data_cfg.threshold_loading = True
        full_preds, full_targets = [], []
        _, _, test_loaders, test_stats = create_crossval_loaders(
            data_cfg.folds,
            data_cfg.batch_size, 
            data_cfg.vary_resolution, 
            data_cfg.dataset_size, 
            data_cfg.threshold_loading,
            data_cfg.sr_threshold, 
            data_cfg.full_observations,
            data_cfg.sr_grid,
            test_suffix, # this will load a different test dataset but it is normalized like the train data
            weibull=train_cfg.weibull
        )

        p, t = [], []
        for fold in range(data_cfg.folds):

            if train_cfg.benchmark:
                if not train_cfg.weibull:
                    model_folder = f'benchmark_{get_folder_path(data_cfg, False)}'
                    model = BenchmarkMLP()
                else:
                    model_folder = f'benchmarkWeib_{get_folder_path(data_cfg, False)}'
                    model =  BenchmarkWeibull() 
                best_model_path = f'results/sr_models/v2/{model_folder}/fold_{fold}/mlp-benchmark-sr-thresh{sr_thresh}.ckpt'
            else:
                if train_cfg.weibull:
                    model_folder = f'weibull_{get_folder_path(data_cfg, False)}'
                    model = DeepHillWeibullModel(
                        in_channels=model_cfg.in_channels,
                        enc_hidden_dim=model_cfg.enc_hidden_dim,
                        dec_hidden_dim=model_cfg.dec_hidden_dim,
                        blocks=model_cfg.dec_blocks,
                        evaluate=False,
                        shift_scale=not data_cfg.sr_grid
                    )
                else:   
                    model_folder = f'model_{get_folder_path(data_cfg, False)}'
                    model = DeepHillModel(
                        in_channels=model_cfg.in_channels,
                        enc_hidden_dim=model_cfg.enc_hidden_dim,
                        dec_hidden_dim=model_cfg.dec_hidden_dim,
                        blocks=model_cfg.dec_blocks,
                    )
                best_model_path = f'results/sr_models/v3/{model_folder}/fold_{fold}/deep-hill-best-model-sr-thresh{sr_thresh}.ckpt'

            lit_model = DeepHillLightningModule.load_from_checkpoint(
                checkpoint_path=best_model_path,
                model=model,
                lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
            )
            predictions, targets = evaluate_single_model(lit_model, device, test_loaders[fold], test_stats[fold], hill_alpha, sr_thresh)
            # small addition to also compute metrics here 
            p.append(predictions)
            t.append(targets)
            mse = mean_squared_error(np.array(predictions), np.array(targets))
            sr_dict[sr_thresh].append(mse)
        
        if store_metrics:
            metric_computer = MetricComputer(p, t, f'sr_models/{model_folder}_{sr_thresh}', data_cfg.folds)
            for fold in range(data_cfg.folds):
                metric_computer.compute_fold_metrics(fold)
            metric_computer.compute_complete_metrics() 

            scatter_plotter = ScatterPlotter(p, t, f'sr_models/{model_folder}_{sr_thresh}', data_cfg.folds)
            for fold in range(data_cfg.folds):
                scatter_plotter.store_per_fold_scatter(fold)
            scatter_plotter.store_complete_scatter()

    complete_dict = {} 
    for key, val_list in sr_dict.items():
        complete_dict[key] = {
            'mean': statistics.mean(val_list),
            'std' : statistics.stdev(val_list)
        }
    return complete_dict, sr_dict, model_folder

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg, model_cfg, train_cfg = DataConfig(), ModelConfig(), TrainingConfig()
    sr_threshs = [0.1,0.2,0.3,0.4,0.5,0.7,0.9,1.0]
    hill_alpha = 0
    store_metrics = True

    single = True
    hill_comp = False
    if single:
        complete_dict, sr_dict, model_folder = compute_metrcis(data_cfg, model_cfg, train_cfg, hill_alpha, store_metrics)

        if hill_comp:
            hill_alpha = 1
            complete_dict1, sr_dict1, _ = compute_metrcis(data_cfg, model_cfg, train_cfg, hill_alpha, store_metrics)
            hill_alpha = 2
            complete_dict2, sr_dict2, _ = compute_metrcis(data_cfg, model_cfg, train_cfg, hill_alpha, store_metrics)

            models = ["Hill index 0", "Hill index 1", "Hill index 2"]
            seaborn_plot_sr_thresh_multi_percent(
                [complete_dict, complete_dict1, complete_dict2],
                [sr_dict, sr_dict1, sr_dict2],
                models,
                filename="srthresh_weib_percent.png"
            )
        else:
            filename = f'hill_idx{hill_alpha}_eval_full_obs.png'
            #plot_sr_thresh_seaborn(complete_dict, sr_dict, model_folder, hill_alpha, filename)
    else:
        models = ["Model", "Model + Weibull", "Benchmark", "Benchmark + Weibull"]

        # norm
        train_cfg.benchmark = False
        train_cfg.weibull = False
        complete_dict1, sr_dict1, _ = compute_metrcis(data_cfg, model_cfg, train_cfg, hill_alpha, store_metrics)

        train_cfg.benchmark = False
        train_cfg.weibull = True
        complete_dict2, sr_dict2, _ = compute_metrcis(data_cfg, model_cfg, train_cfg, hill_alpha, store_metrics)

        train_cfg.benchmark = True
        train_cfg.weibull = False
        complete_dict3, sr_dict3, _ = compute_metrcis(data_cfg, model_cfg, train_cfg, hill_alpha, store_metrics)
        
        train_cfg.benchmark = True
        train_cfg.weibull = True
        complete_dict4, sr_dict4, _ = compute_metrcis(data_cfg, model_cfg, train_cfg, hill_alpha, store_metrics)

        seaborn_plot_sr_thresh_multi_broken(
            [complete_dict1, complete_dict2, complete_dict3, complete_dict4],
            [sr_dict1, sr_dict2, sr_dict3, sr_dict4],
            models,
            hill_alpha,
            filename="srthresh_all_models_broken.png"
        )
    print('Done')