import json
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.cm import get_cmap
import pandas as pd

def seaborn_boxplot_metric(metric_name, model_folder, folds, model_types, path_extra=''):
    """
    Publication-ready boxplot comparing multiple models/benchmarks with per-fold scatter points.
    
    model_types: dict {folder_path: display_name}
    """
    # Prepare save path
    path_str = f'results/plots/metric_plots/{path_extra}model_{model_folder}/'
    pathlib.Path(path_str).mkdir(parents=True, exist_ok=True)

    # Collect data in long-form for Seaborn
    data = []
    for model_type_path, model_label in model_types.items():
        for fold in range(folds):
            path = f'results/metrics/{model_type_path}_{model_folder}/per_fold{fold}_metrics.json'
            with open(path, "r") as f:
                fold_data = json.load(f)
            value = fold_data[metric_name]
            data.append({
                "Model": model_label,
                "Fold": fold,
                metric_name.upper(): value
            })

    df = pd.DataFrame(data)

    # Set Seaborn style
    sns.set(style="whitegrid", font_scale=1.2)
    plt.figure(figsize=(6,6))

    # Boxplot
    ax = sns.boxplot(
        data=df,
        x="Model",
        y=metric_name.upper(),
        palette="pastel",
        width=0.6,
        fliersize=0,
        linewidth=1.5
    )

    # Scatter per-fold points with consistent fold colors
    cmap = get_cmap("tab10")
    models = df["Model"].unique()
    for i, model in enumerate(models):
        subset = df[df["Model"]==model]
        fold_ids = subset["Fold"].values
        y_values = subset[metric_name.upper()].values
        x_pos = np.full_like(y_values, i)  # x-position of the box
        plt.scatter(
            x_pos,
            y_values,
            c=fold_ids,
            cmap="tab10",
            s=60,
            alpha=0.8,
            edgecolor="black",
            linewidth=0.5,
            zorder=3
        )

    # Labels and title
    ax.set_xlabel("")
    ax.set_ylabel(metric_name.upper())
    ax.set_title(f"{metric_name.upper()} Comparison Across Models", fontsize=14)

    plt.tight_layout()
    plt.savefig(path_str + f'metric_{metric_name}_boxplot_seaborn.png', dpi=300, bbox_inches="tight")
    plt.close()