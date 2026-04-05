import os
import json
import numpy as np
import matplotlib.pyplot as plt
import pathlib
import seaborn as sns
import pandas as pd
from matplotlib.cm import get_cmap


def seaborn_boxplot_country_comparison(countries, metric, path_extra='country_comparison'):
    """
    Publication-ready grouped boxplot comparing Model, Benchmark and Weibull
    for each country with fold-colored scatter points.
    """

    folds = 6
    categories = {
        "model": "DIPSnet\nBenchmark",
        "weibull": "DIPSnet",
        "benchmark": "MuScaRi\nBenchmark"
    }

    data = []
    for c, name in countries.items():
        for category_key, category_name in categories.items():
            for fold in range(folds):

                path = os.path.join(
                    "results/metrics/emp_models/v2",
                    c,
                    f"{category_key}_partial_obs_var_res/hill_idx0/per_fold{fold}_metrics.json"
                )

                with open(path, "r") as f:
                    json_data = json.load(f)

                data.append({
                    "Country": name,
                    "Category": category_name,
                    "Fold": fold,
                    metric.upper(): json_data[metric]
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

    fig, axes = plt.subplots(1, len(countries), figsize=(15, 5), sharey=False)

    category_names = list(categories.values())
    palette = dict(zip(category_names, sns.color_palette("tab10", n_colors=len(category_names))))

    for ax, country in zip(axes, countries.values()):

        subset_df = df[df["Country"] == country]

        sns.boxplot(
            data=subset_df,
            x="Category",
            y=metric.upper(),
            hue="Category",
            palette=palette,
            width=0.65,
            fliersize=0,
            linewidth=1.6,
            ax=ax,
            dodge=False
        )

        # Overlay points
        for i, category in enumerate(category_names):

            sub = subset_df[subset_df["Category"] == category]
            y_values = sub[metric.upper()].values

            ax.scatter(
                np.full_like(y_values, i),
                y_values,
                color=palette[category],
                s=70,
                alpha=0.9,
                edgecolor="black",
                linewidth=0.4,
                zorder=3,
                rasterized=True  # keep PDFs fast
            )

        # Labels per subplot
        ax.set_title(country)
        ax.set_xlabel("")

    # Shared y-label only once
    axes[0].set_ylabel(metric.upper())

    # Legend (single, global)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="", loc="upper center", ncol=3, frameon=False)


    plt.tight_layout()  # leave space for top legend

    save_path = pathlib.Path(f"results/plots/{path_extra}/")
    save_path.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        save_path / f"metric_{metric}_subplots.png",
        dpi=300
    )

    plt.close()