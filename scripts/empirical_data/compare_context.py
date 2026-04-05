import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error
import pathlib

from DipsNet.config import DataConfig, ModelConfig, TrainingConfig
from scripts.empirical_data.load_predictions import load_predictions
from scripts.empirical_data.load_predictions_small import load_predictions_small


def compute_rmse_per_fold(predictions, targets):
    rmses = []
    for fold in range(len(predictions)):
        pred = np.array(predictions[fold])
        tgt = np.array(targets[fold])
        mask = np.isfinite(pred) & np.isfinite(tgt)
        if mask.sum() > 0:
            rmse = np.sqrt(mean_squared_error(tgt[mask], pred[mask]))
            rmses.append(rmse)
        else:
            rmses.append(np.nan)
    return np.array(rmses)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg, model_cfg, train_cfg = DataConfig(), ModelConfig(), TrainingConfig()
    hill_alpha = 0

    # --- MODEL 2 ---
    predictions1, targets1 = load_predictions_small(hill_alpha, data_location='czechAbl15x15', center_crop=15)
    rmse_model1 = compute_rmse_per_fold(predictions1, targets1)

    # --- MODEL 1 ---
    predictions2, targets2 = load_predictions_small(hill_alpha, data_location='czechAbl15x15', center_crop=25)
    rmse_model2 = compute_rmse_per_fold(predictions2, targets2)

    # --- Prepare long-form DataFrame for Seaborn ---
    data = []
    for i, rmse_values in enumerate([rmse_model1, rmse_model2]):
        model_label = ["DIPSnet", "DIPSnet Extra Context"][i]
        for fold_idx, rmse in enumerate(rmse_values):
            data.append({
                "Model": model_label,
                "Fold": fold_idx,
                "RMSE": rmse
            })
    df = pd.DataFrame(data)

    sns.set(style="white")
    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 13
    })
    plt.figure(figsize=(7,5))

    models = df["Model"].unique()
    palette = dict(zip(models, sns.color_palette("tab10", n_colors=len(models))))

    # Boxplot
    ax = sns.boxplot(
        x="Model",
        y="RMSE",
        hue="Model",
        data=df,
        palette=palette,
        width=0.6,
        fliersize=0,
        linewidth=1.5,
        dodge=False
    )

    sns.stripplot(
        x="Model",
        y="RMSE",
        data=df,
        hue="Model",              
        palette=palette,  
        jitter=0.0, 
        size=7,
        alpha=0.8,
        edgecolor="black",
        linewidth=0.5,
        dodge=False
    )

    # Labels and title
    ax.set_xlabel("")
    ax.set_ylabel("RMSE")

    plt.tight_layout()
    save_path = "results/plots/context_comparison/"
    pathlib.Path(save_path).mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path + "czech_rmse_comparison_seaborn.png", dpi=300)
    plt.close()
    print("Done!")