
import matplotlib.pyplot as plt
import numpy as np
import pathlib
import seaborn as sns
from matplotlib.cm import get_cmap

def plot_sr_thresh(complete_results, fold_results, model_folder, hill_idx, filename):
    path_str = f'results/plots/sampling_rate_threshold/{model_folder}/'
    base_path = pathlib.Path(path_str)
    base_path.mkdir(parents=True, exist_ok=True)

    rates = sorted(complete_results.keys())
    means = [complete_results[r]["mean"] for r in rates]
    stds  = [complete_results[r]["std"] for r in rates]

    plt.figure()
    plt.errorbar(
        rates,
        means,
        yerr=stds,
        marker='o',
        capsize=4
    )

    fold_ids = np.arange(len(list(fold_results.values())[0]))
    for sr, vals in fold_results.items():
        plt.scatter(
            np.full_like(vals, sr),
            vals,
            c=fold_ids,
            cmap="tab10",
            s=30,
            alpha=0.7,
            zorder=3,
        )

    plt.xlabel("Sampling rate")
    plt.ylabel("MSE")
    plt.title(f"MSE degradation vs sampling rate (hill idx: {hill_idx})")
    plt.xlim(0.1, 1.0)
    plt.grid(True)
    plt.savefig(path_str + filename, dpi=300, bbox_inches="tight")

def plot_sr_thresh_seaborn(complete_results, fold_results, model_folder, hill_idx, filename):

    path_str = f"results/plots/sampling_rate_threshold/{model_folder}/"
    pathlib.Path(path_str).mkdir(parents=True, exist_ok=True)

    sns.set(style="whitegrid", context="paper", font_scale=1.3)

    rates = sorted(complete_results.keys())
    means = np.array([complete_results[r]["mean"] for r in rates])
    stds  = np.array([complete_results[r]["std"] for r in rates])

    lower = means - stds
    upper = means + stds

    plt.figure(figsize=(7,5))

    # confidence band
    plt.fill_between(
        rates,
        lower,
        upper,
        alpha=0.25,
        label="Mean ± std"
    )

    # mean curve
    plt.plot(
        rates,
        means,
        marker="o",
        linewidth=2.5,
        markersize=6
    )

    # fold scatter
    cmap = get_cmap("tab10")
    folds = len(list(fold_results.values())[0])
    fold_ids = np.arange(folds)

    for sr, vals in fold_results.items():

        plt.scatter(
            np.full_like(vals, sr),
            vals,
            c=fold_ids,
            cmap=cmap,
            s=50,
            alpha=0.85,
            edgecolor="black",
            linewidth=0.3,
            zorder=3
        )

    plt.xlabel("Training Set Sampling Rate Threshold")
    plt.ylabel("MSE")

    # plt.yscale("log")

    plt.title(
        f"MSE vs Sampling Rate (hill idx={hill_idx})",
        fontsize=14
    )

    plt.xlim(0.1, 1.0)

    plt.legend(frameon=True)

    plt.tight_layout()

    plt.savefig(
        path_str + filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

def seaborn_plot_sr_thresh_multi(
        all_complete_results,
        all_fold_results,
        labels,
        hill_idx,
        filename
):

    path_str = f"results/plots/sampling_rate_threshold/"
    pathlib.Path(path_str).mkdir(parents=True, exist_ok=True)

    sns.set(style="whitegrid", context="paper", font_scale=1.3)

    plt.figure(figsize=(7,5))

    palette = sns.color_palette("colorblind", len(labels))
    cmap = get_cmap("tab10")

    for i, label in enumerate(labels):

        complete_results = all_complete_results[i]
        fold_results = all_fold_results[i]

        rates = sorted(complete_results.keys())
        means = np.array([complete_results[r]["mean"] for r in rates])
        stds  = np.array([complete_results[r]["std"] for r in rates])

        lower = means - stds
        upper = means + stds

        # confidence band
        plt.fill_between(
            rates,
            lower,
            upper,
            alpha=0.2,
            color=palette[i]
        )

        # mean curve
        plt.plot(
            rates,
            means,
            marker="o",
            linewidth=2.5,
            markersize=6,
            color=palette[i],
            label=label
        )

        folds = len(list(fold_results.values())[0])
        fold_ids = np.arange(folds)

    plt.xlabel("Training Set Sampling Rate Threshold")
    plt.ylabel("MSE")
    plt.yscale("log")

    plt.title(
        f"MSE vs Sampling Rate (hill idx={hill_idx})",
        fontsize=14
    )

    plt.xlim(0.1, 1.0)

    plt.legend(title="Method", frameon=True)

    plt.tight_layout()

    plt.savefig(
        path_str + filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

def seaborn_plot_sr_thresh_multi_percent(
        all_complete_results,
        all_fold_results,
        labels,
        filename
):

    path_str = f"results/plots/sampling_rate_threshold/"
    pathlib.Path(path_str).mkdir(parents=True, exist_ok=True)

    sns.set(style="whitegrid", context="paper", font_scale=1.3)

    plt.figure(figsize=(7,5))
    palette = sns.color_palette("colorblind", len(labels))
    cmap = get_cmap("tab10")

    for i, label in enumerate(labels):

        complete_results = all_complete_results[i]
        fold_results = all_fold_results[i]

        rates = sorted(complete_results.keys())
        means = np.array([complete_results[r]["mean"] for r in rates])
        stds  = np.array([complete_results[r]["std"] for r in rates])

        # --- Compute percentage increase relative to rate=1.0 ---
        value_at_1 = complete_results[1.0]["mean"]  # assuming 1.0 exists in the keys
        means_pct = ((means / value_at_1) - 1) * 100
        lower_pct = ((means - stds) / value_at_1 - 1) * 100
        upper_pct = ((means + stds) / value_at_1 - 1) * 100

        # confidence band
        plt.fill_between(
            rates,
            lower_pct,
            upper_pct,
            alpha=0.2,
            color=palette[i]
        )

        # mean curve
        plt.plot(
            rates,
            means_pct,
            marker="o",
            linewidth=2.5,
            markersize=6,
            color=palette[i],
            label=label
        )

    plt.xlabel("Training Set Sampling Rate Threshold")
    plt.ylabel("Percentage Increase vs Rate=1.0 (%)")
    plt.title(f"Percentage Increase of MSE vs Sampling Rate", fontsize=14)
    plt.xlim(0.1, 1.0)
    plt.legend(title="Method", frameon=True)

    plt.tight_layout()
    plt.savefig(path_str + filename, dpi=300, bbox_inches="tight")
    plt.close()

def seaborn_plot_sr_thresh_multi_broken(
        all_complete_results,
        all_fold_results,
        labels,
        hill_idx,
        filename
):

    path_str = f"results/plots/sampling_rate_threshold/"
    pathlib.Path(path_str).mkdir(parents=True, exist_ok=True)

    sns.set(style="whitegrid", context="paper", font_scale=1.3)

    palette = sns.color_palette("colorblind", len(labels))

    SPIKE_LABEL_IDX = 2    # index of "Benchmark" in labels

    # --- Pre-compute means/stds for all series ---
    all_series = []
    for i in range(len(labels)):
        complete_results = all_complete_results[i]
        rates = sorted(complete_results.keys())
        means = np.array([complete_results[r]["mean"] for r in rates])
        stds  = np.array([complete_results[r]["std"]  for r in rates])
        all_series.append((rates, means, stds))

    # --- Create broken axis following matplotlib pattern ---
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
    fig.subplots_adjust(hspace=0.08)

    # --- Plot the SAME data on BOTH axes ---
    for i, label in enumerate(labels):
        rates, means, stds = all_series[i]

        if i == 2:
            # ax1.fill_between(rates, means - stds, means + stds, alpha=0.2, color=palette[i])
            ax1.plot(rates, means, marker="o", linewidth=2.5, markersize=6,
                    color=palette[i], label=label)

        if not i == 2:
            ax2.fill_between(rates, means - stds, means + stds, alpha=0.2, color=palette[i])
        ax2.plot(rates, means, marker="o", linewidth=2.5, markersize=6,
                 color=palette[i], label=label)

    # --- Zoom each axis to its portion ---
    ax1.set_ylim(300, 1e7)      # top: spike region
    ax1.set_yscale('log')
    ax2.set_ylim(0, 300) # bottom: normal range

    ax1.set_xlim(0.1, 1.0)
    ax2.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    # --- Hide spines between panels ---
    ax1.spines.bottom.set_visible(False)
    ax2.spines.top.set_visible(False)
    ax1.xaxis.tick_top()
    ax1.tick_params(labeltop=False)
    ax2.xaxis.tick_bottom()

    # --- Slanted break markers (axes coordinates) ---
    d = .5
    kwargs_break = dict(marker=[(-1, -d), (1, d)], markersize=12,
                        linestyle="none", color='k', mec='k', mew=1, clip_on=False)
    ax1.plot([0, 1], [0, 0], transform=ax1.transAxes, **kwargs_break)
    ax2.plot([0, 1], [1, 1], transform=ax2.transAxes, **kwargs_break)

    # --- Labels, title, legend ---
    ax2.set_xlabel("Training Set Sampling Rate Threshold")
    fig.text(0.01, 0.5, "MSE", va="center", rotation="vertical", fontsize=13)
    ax1.set_title(f"MSE vs Sampling Rate (hill idx={hill_idx})", fontsize=14)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()

    # Merge, preserving order and avoiding duplicates
    seen = {}
    for h, l in zip(handles1 + handles2, labels1 + labels2):
        if l not in seen:
            seen[l] = h

    ax1.legend(seen.values(), seen.keys(), title="Method", frameon=True)

    plt.savefig(
        path_str + filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()