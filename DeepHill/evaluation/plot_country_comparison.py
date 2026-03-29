import os
import json
import numpy as np
import matplotlib.pyplot as plt
import pathlib
import seaborn as sns
import pandas as pd
from matplotlib.cm import get_cmap


def boxplot_country_comparison(countries, metric, path_extra='country_comparison', folds=6):
    """
    Create a grouped boxplot comparing Model vs Benchmark for each country.
    """
    # Collect values for each country
    all_data = []  # list of lists: [[model_values, benchmark_values], ...]
    for c in countries:
        country_values = []
        for category in ["model", "benchmark"]:
            values = []
            for fold in range(folds):
                path = os.path.join(
                    'results/metrics/emp_models', 
                    c, 
                    f"{category}_partial_obs_var_res/hill_idx0/per_fold{fold}_metrics.json"
                )
                with open(path, "r") as f:
                    data = json.load(f)
                values.append(data[metric])

            country_values.append(np.array(values))
        all_data.append(country_values)  # [[model_values, benchmark_values], ...]

    # Prepare path
    path_str = f'results/plots/{path_extra}/'
    pathlib.Path(path_str).mkdir(parents=True, exist_ok=True)

    # Plotting
    plt.figure(figsize=(10,6))
    positions = []
    data_to_plot = []
    width = 0.35  # spacing between model and benchmark within a group
    gap = 1.0     # spacing between country groups

    for i, country_values in enumerate(all_data):
        base = i * (2*width + gap)
        positions.extend([base, base + width])
        data_to_plot.extend(country_values)

    # Create boxplot
    bp = plt.boxplot(data_to_plot, positions=positions, widths=width*0.8, patch_artist=True, showfliers=True)

    # Color boxes
    colors = ['skyblue', 'lightgreen'] * len(countries)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)

    # Scatter each fold on top of boxes, colored by fold
    for i, country_values in enumerate(all_data):
        for j, values in enumerate(country_values):  # j=0 model, j=1 benchmark
            x_pos = i * (2*width + gap) + j*width
            fold_ids = np.arange(folds)
            plt.scatter(
                np.full(len(values), x_pos),
                values,
                c=fold_ids,
                cmap="tab10",
                s=30,
                alpha=0.7,
                zorder=3
            )

    # X-axis labels at center of each country group
    group_centers = [i * (2*width + gap) + width/2 for i in range(len(countries))]
    plt.xticks(group_centers, countries)
    plt.ylabel(metric.upper())
    plt.title(f"{metric.upper()} Comparison Across Countries")
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.legend([bp["boxes"][0], bp["boxes"][1]], ["Model", "Benchmark"], loc='upper right')

    plt.tight_layout()
    plt.savefig(path_str + f'metric_{metric}_grouped_boxplot.png', dpi=300, bbox_inches="tight")
    plt.close()

def seaborn_boxplot_country_comparison(countries, metric, path_extra='country_comparison'):
    """
    Publication-ready grouped boxplot comparing Model, Benchmark and Weibull
    for each country with fold-colored scatter points.
    """

    folds = 6
    categories = {"model": "Model", "weibull": "Model + Weibull", "benchmark": "Benchmark"}

    data = []

    # ----------------------------
    # Collect data
    # ----------------------------
    for c, name in countries.items():
        for category_key, category_name in categories.items():
            for fold in range(folds):

                path = os.path.join(
                    "results/metrics/emp_models",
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

    # ----------------------------
    # Plot styling
    # ----------------------------
    sns.set(style="white", font_scale=1.25)
    plt.figure(figsize=(10, 6))

    category_names = list(categories.values())
    palette = dict(zip(category_names, sns.color_palette("tab10", n_colors=len(category_names))))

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

    width = 0.65
    offsets = np.linspace(-width/3, width/3, len(category_names))

    for i, country in enumerate(countries.values()):
        for j, category in enumerate(category_names):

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
    ax.set_xlabel("Country")
    ax.set_ylabel(metric.upper())
    ax.set_yscale('log')
    ax.set_title(f"{metric.upper()} Comparison Across Countries", fontsize=15)

    ax.legend(title="Method", frameon=True)

    plt.tight_layout()

    # ----------------------------
    # Save
    # ----------------------------
    save_path = pathlib.Path(f"results/plots/{path_extra}/")
    save_path.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        save_path / f"metric_{metric}_grouped_boxplot_seaborn.png",
        dpi=300
    )

    plt.close()