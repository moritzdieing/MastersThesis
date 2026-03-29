import torch

from DeepHill.config import DataConfig
from DeepHill.evaluation.metrics_to_boxplot import boxplot_metric, seaborn_boxplot_metric

from scripts.utils import get_folder_path

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = DataConfig()

    data_cfg.full_observations = False
    data_cfg.vary_resolution = True
    data_cfg.empirical_data = True

    hill_alpha = 0
    model_folder = f'{get_folder_path(data_cfg, False)}/hill_idx{hill_alpha}'
    model_types = {f'emp_models/{data_cfg.data_location}/model': 'Model', 
                   f'emp_models/{data_cfg.data_location}/benchmark': 'Benchmark',
                   f'emp_models/{data_cfg.data_location}/weibull': 'Model + Weibull'}

    metric_name = "rmse"
    seaborn_boxplot_metric(metric_name, model_folder, data_cfg.folds, model_types, path_extra=f'emp_models/{data_cfg.data_location}/')