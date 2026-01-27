
import matplotlib.pyplot as plt
import numpy as np
import pathlib

def plot_sr_thresh(results, model_folder, hill_idx, extrapolate_only, filename):
    path_str = f'results/plots/sampling_rate_threshold/{model_folder}/'
    base_path = pathlib.Path(path_str)
    base_path.mkdir(parents=True, exist_ok=True)

    rates = sorted(results.keys())
    means = [results[r]["mean"] for r in rates]
    stds  = [results[r]["std"] for r in rates]

    plt.figure()
    plt.errorbar(
        rates,
        means,
        yerr=stds,
        marker='o',
        capsize=4
    )

    plt.xlabel("Sampling rate")
    plt.ylabel("MSE")
    title_add = "extrapol. only" if extrapolate_only else "all samples"
    plt.title(f"MSE degradation vs sampling rate ({title_add} | hill idx: {hill_idx})")
    plt.xlim(0.3, 1.0)
    plt.grid(True)
    plt.savefig(path_str + filename, dpi=300, bbox_inches="tight")