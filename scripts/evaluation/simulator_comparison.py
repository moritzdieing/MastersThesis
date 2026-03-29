import os
import json
import numpy as np
import matplotlib.pyplot as plt
import pathlib
import seaborn as sns
import pandas as pd
from matplotlib.cm import get_cmap

if __name__ == '__main__':
    folds = 6
    sr = 0.2
    metric = 'rmse'
    cols = {
        'Partial observations\n extrapolation': [
            f'results/metrics/sr_models/model_partial_obs_var_res_{sr}',
            f'results/metrics/sr_models/weibull_partial_obs_var_res_{sr}',
            f'results/metrics/sr_models/benchmark_partial_obs_var_res_{sr}',
            f'results/metrics/sr_models/benchmarkWeib_partial_obs_var_res_{sr}',
        ],
        'Partial observations\n interpolation': [
            f'results/metrics/sr_unlim/modelEnc_partial_obs_var_res',
            f'results/metrics/sr_unlim/weibullEnc_partial_obs_var_res',
            f'results/metrics/sr_unlim/benchmark_partial_obs_var_res',
            f'results/metrics/sr_unlim/benchmarkWeib_partial_obs_var_res',
        ],
        'Full observations': [
            f'results/metrics/sr_unlim/modelEnc_full_obs_var_res',
            f'results/metrics/sr_unlim/weibullEnc_full_obs_var_res',
            f'results/metrics/sr_unlim/benchmark_full_obs_var_res',
            f'results/metrics/sr_unlim/benchmarkWeib_full_obs_var_res',
        ]
    }

    categories = ["DIPSnet Benchmark", "DIPSnet","MuScaRi Benchmark", "MuScaRi"]


    data = []

    # ----------------------------
    # Collect data
    # ----------------------------
    for col_key, paths in cols.items():
        for i, category_name in enumerate(categories):
            for fold in range(folds):

                path = os.path.join(
                    paths[i],
                    f"hill_idx0/per_fold{fold}_metrics.json"
                )

                with open(path, "r") as f:
                    json_data = json.load(f)

                data.append({
                    "Country": col_key,
                    "Category": category_name,
                    "Fold": fold,
                    metric.upper(): json_data[metric]
                })

    df = pd.DataFrame(data)

    # ----------------------------
    # Plot styling
    # ----------------------------
    sns.set(style="whitegrid", font_scale=1.25)
    plt.figure(figsize=(10, 6))

    unique_categories = df["Category"].unique()
    palette = dict(zip(unique_categories, sns.color_palette("tab10", n_colors=len(unique_categories))))

    ax = sns.boxplot(
        data=df,
        x="Country",
        y=metric.upper(),
        hue="Category",
        palette=palette,
        width=0.65,
        fliersize=0,
        linewidth=1.6
    )

    # ----------------------------
    # Overlay fold-colored points
    # ----------------------------

    width = 0.65
    offsets = np.linspace(-width/3, width/3, len(unique_categories))

    for i, country in enumerate(cols.keys()):
        for j, category in enumerate(unique_categories):

            subset = df[
                (df["Country"] == country) &
                (df["Category"] == category)
            ]

            x_pos = i + offsets[j]
            y_values = subset[metric.upper()].values

            plt.scatter(
                np.full_like(y_values, x_pos),
                y_values,
                color=palette[category],
                s=70,
                alpha=0.9,
                edgecolor="black",
                linewidth=0.4,
                zorder=3
            )

    # ----------------------------
    # Labels
    # ----------------------------
    ax.set_xlabel("")
    ax.set_ylabel(metric.upper())
    ax.set_yscale('log')
    ax.set_title(f"{metric.upper()} Comparison across Simulator Cases", fontsize=15)

    ax.legend(title="Method", frameon=True)

    plt.tight_layout()

    # ----------------------------
    # Save
    # ----------------------------
    save_path = pathlib.Path(f"results/plots/simulator_comparison/")
    save_path.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        save_path / f"metric_{metric}_grouped_boxplot_seaborn.png",
        dpi=300
    )

    plt.close()