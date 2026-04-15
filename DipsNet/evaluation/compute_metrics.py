import numpy as np
from collections import defaultdict
import statistics
import json
import pathlib

class MetricComputer():
    
    def __init__(self, all_predictions, all_targets, model_folder, folds, hill_idx=0):
        self.all_predictions = all_predictions
        self.all_targets = all_targets
        self.model_folder = model_folder
        self.folds = folds
        self.hill_idx = hill_idx
        base_path = pathlib.Path(f'results/metrics/{self.model_folder}/hill_idx{self.hill_idx}')
        base_path.mkdir(parents=True, exist_ok=True)
       
    @staticmethod 
    def compute_metrics(predictions, targets):
        eps = 1e-6

        residuals = predictions - targets
        mse = np.mean(residuals ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(residuals))
        
        mask = targets < eps
        masked_res = residuals[mask]
        masked_targ = targets[mask]
        wmape = (
            np.sum(np.abs(residuals)) /
            (np.sum(np.abs(targets)) + eps)
        ) * 100.0
        
        explained_var = 1.0 - np.var(residuals) / (np.var(targets) + eps)

        return {
            'mse': float(mse),
            'rmse': float(rmse),
            'mae': float(mae),
            'wmape': float(wmape),
            'expl_var': float(explained_var)
        }
        
    def compute_fold_metrics(self, fold):
        path = f'results/metrics/{self.model_folder}/hill_idx{self.hill_idx}/per_fold{fold}_metrics.json'
        metrics = self.compute_metrics(self.all_predictions[fold], self.all_targets[fold])
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
        
    def compute_complete_metrics(self):
        path = f'results/metrics/{self.model_folder}/hill_idx{self.hill_idx}/complete_metrics.json'
        complete_metrics = defaultdict(list)
        for fold in range(self.folds):
            metrics = self.compute_metrics(self.all_predictions[fold], self.all_targets[fold])
            for key, val in metrics.items():
                complete_metrics[key].append(val)
        
        for key, val in complete_metrics.items():
            complete_metrics[key] = {
                'mean': statistics.mean(val),
                'std': statistics.stdev(val)
            }
        
        with open(path, "w") as f:
            json.dump(complete_metrics, f, indent=2)