from DeepHill.config import DataConfig
from DeepHill.evaluation.scatter_results import ScatterPlotter

from scripts.empirical_data.load_predictions import load_predictions

if __name__ == "__main__":
    data_cfg = DataConfig()
    hill_alpha = 0
    predictions, targets, model_folder = load_predictions(hill_alpha)
        
    scatter_plotter = ScatterPlotter(predictions, targets, model_folder, data_cfg.folds, hill_alpha, log_scale=True)
    for fold in range(data_cfg.folds):
        scatter_plotter.store_per_fold_scatter(fold)
    scatter_plotter.store_complete_scatter()