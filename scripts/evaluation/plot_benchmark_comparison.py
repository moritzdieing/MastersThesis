import torch

from DeepHill.config import DataConfig
from DeepHill.evaluation.metrics_to_boxplot import boxplot_metric

from scripts.utils import get_folder_path

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = DataConfig()
    hill_alpha = 0
    model_folder = f'{get_folder_path(data_cfg, False)}/hill_idx{hill_alpha}'
    
    metric_name = "rmse"
    boxplot_metric(metric_name, model_folder, data_cfg.folds)