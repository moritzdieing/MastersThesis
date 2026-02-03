
import matplotlib.pyplot as plt
import numpy as np
import pathlib

class ScatterPlotter():
    
    def __init__(self, all_predictions, all_targets, model_folder, folds, hill_idx=0):
        self.all_predictions = all_predictions
        self.all_targets = all_targets
        self.model_folder = model_folder
        self.folds = folds
        self.hill_idx = hill_idx
        base_path = pathlib.Path(f'results/plots/scatter_plots/{self.model_folder}/hill_idx{self.hill_idx}')
        base_path.mkdir(parents=True, exist_ok=True)
        
    @staticmethod
    def create_store_plot(predictions, targets, colors, path, hill_idx, folds):
        corr = np.corrcoef(predictions, targets)[0, 1]
        plt.figure(figsize=(6, 6))
        scatter = plt.scatter(predictions, targets, s=5, c=colors, cmap="tab10", alpha=0.5, vmin=0, vmax=folds - 1)
        plt.plot(
            [min(predictions), max(predictions)],
            [min(predictions), max(predictions)],
            "k--",
        )
        plt.xlabel("Predicted species richness")
        plt.ylabel("Observed species richness")
        plt.title(f"Pearson Corr: {corr:.4f} (hill idx {hill_idx})")
        plt.tight_layout()
        plt.savefig(path, dpi=300, bbox_inches="tight")
        
    def store_per_fold_scatter(self, fold):
        path = f'results/plots/scatter_plots/{self.model_folder}/hill_idx{self.hill_idx}/per_fold{fold}_scatter.png'
        samples = self.all_predictions[fold].shape
        self.create_store_plot(self.all_predictions[fold], self.all_targets[fold], list(np.full(samples, fold)), path, self.hill_idx, self.folds)
        
    def store_complete_scatter(self, per_fold_samples=1000):
        path = f'results/plots/scatter_plots/{self.model_folder}/hill_idx{self.hill_idx}/complete_scatter.png'
        
        predictions = []
        targets = []
        colors = []
        for fold in range(self.folds):
            inds = np.random.choice(self.all_predictions[fold].shape[0], size=per_fold_samples, replace=False)
            predictions.extend(self.all_predictions[fold][inds])
            targets.extend(self.all_targets[fold][inds])
            colors.extend(list(np.full((per_fold_samples,), fold)))
        self.create_store_plot(predictions, targets, colors, path, self.hill_idx, self.folds)
