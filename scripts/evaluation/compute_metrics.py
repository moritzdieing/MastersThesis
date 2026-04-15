from DipsNet.config import DataConfig
from DipsNet.evaluation.compute_metrics import MetricComputer

from scripts.evaluation.load_predictions import load_predictions

if __name__ == "__main__":
    data_cfg = DataConfig()
    hill_alpha = 0
    predictions, targets, model_folder = load_predictions(hill_alpha)
        
    metric_computer = MetricComputer(predictions, targets, model_folder, data_cfg.folds, hill_alpha)
    for fold in range(data_cfg.folds):
        metric_computer.compute_fold_metrics(fold)
    metric_computer.compute_complete_metrics()  
    print('Done!') 
    