
import matplotlib.pyplot as plt
import numpy as np
import pathlib

def plot_sr_thresh(complete_results, fold_results, model_folder, hill_idx, extrapolate_only, filename):
    path_str = f'results/plots/sampling_rate_threshold/model_{model_folder}/'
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
    title_add = "extrapol. only" if extrapolate_only else "all samples"
    plt.title(f"MSE degradation vs sampling rate ({title_add} | hill idx: {hill_idx})")
    plt.xlim(0.3, 1.0)
    plt.grid(True)
    plt.savefig(path_str + filename, dpi=300, bbox_inches="tight")