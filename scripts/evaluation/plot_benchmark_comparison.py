import torch

from DeepHill.config import DataConfig
from DeepHill.evaluation.metrics_to_boxplot import boxplot_metric

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = DataConfig()
    res_str = 'var' if data_cfg.vary_resolution else 'fix'
    obs_str = 'full' if data_cfg.full_observations else 'partial'
    hill_alpha = 0
    model_folder = f'{obs_str}_obs_{res_str}_res/hill_idx{hill_alpha}'
    
    metric_name = "mse"
    boxplot_metric(metric_name, model_folder, data_cfg.folds)