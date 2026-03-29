
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pathlib

class ScatterPlotter():
    
    def __init__(self, all_predictions, all_targets, model_folder, folds, hill_idx=0, log_scale=False):
        self.all_predictions = all_predictions
        self.all_targets = all_targets
        self.model_folder = model_folder
        self.folds = folds
        self.hill_idx = hill_idx
        self.log_scale = log_scale
        base_path = pathlib.Path(f'results/plots/scatter_plots/{self.model_folder}/hill_idx{self.hill_idx}')
        base_path.mkdir(parents=True, exist_ok=True)
        
    @staticmethod
    def create_store_plot(predictions, targets, colors, path, hill_idx, folds, log_scale=False):
        ind_pos = (
            (targets > 0) &
            np.isfinite(predictions) &
            np.isfinite(targets)
        )
        predictions = predictions[ind_pos]
        targets = targets[ind_pos]
        colors = colors[ind_pos]
        
        corr = np.corrcoef(predictions, targets)[0, 1]

        fig = plt.figure(figsize=(7, 7))
        gs = GridSpec(4, 4, figure=fig)

        ax_scatter = fig.add_subplot(gs[1:4, 0:3])
        ax_histx = fig.add_subplot(gs[0, 0:3], sharex=ax_scatter)
        ax_histy = fig.add_subplot(gs[1:4, 3], sharey=ax_scatter)

        ax_scatter.scatter(predictions, targets, s=5, c=colors, cmap="tab10", alpha=0.5, vmin=0, vmax=folds - 1)
        ax_scatter.plot(
            [min(min(predictions), 1), max(predictions) + 50],
            [min(min(predictions), 1), max(predictions) + 50],
            "k--",
        )
        if log_scale:
            bins_x = np.logspace(np.log10(min(predictions)), np.log10(max(predictions)), 50)
            bins_y = np.logspace(np.log10(min(targets)), np.log10(max(targets)), 50)

            ax_histx.hist(predictions, bins=bins_x, color="gray", alpha=0.7)
            ax_histy.hist(targets, bins=bins_y, orientation="horizontal",
                        color="gray", alpha=0.7)

            ax_histx.set_xscale("log")
            ax_histy.set_yscale("log")

        else:
            ax_histx.hist(predictions, bins=50, color="gray", alpha=0.7)
            ax_histy.hist(targets, bins=50, orientation="horizontal",
                        color="gray", alpha=0.7)

        ax_scatter.set_xlabel("Predicted species richness")
        ax_scatter.set_ylabel("Observed species richness")
        ax_scatter.set_title(f"Pearson Corr: {corr:.4f} (hill idx {hill_idx})")

        # Remove tick labels for cleaner look
        plt.setp(ax_histx.get_xticklabels(), visible=False)
        plt.setp(ax_histy.get_yticklabels(), visible=False)

        ax_histx.tick_params(axis="x", which="both", bottom=False)
        ax_histy.tick_params(axis="y", which="both", left=False)

        plt.tight_layout()
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        
    def store_per_fold_scatter(self, fold):
        path = f'results/plots/scatter_plots/{self.model_folder}/hill_idx{self.hill_idx}/per_fold{fold}_scatter.png'
        samples = self.all_predictions[fold].shape
        self.create_store_plot(np.array(self.all_predictions[fold]), np.array(self.all_targets[fold]), np.full(samples, fold), path, self.hill_idx, self.folds, self.log_scale)
        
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
        self.create_store_plot(np.array(predictions), np.array(targets), np.array(colors), path, self.hill_idx, self.folds, self.log_scale)
