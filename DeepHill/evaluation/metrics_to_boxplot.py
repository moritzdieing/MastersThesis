import json
import pathlib
import numpy as np
import matplotlib.pyplot as plt

def boxplot_metric(metric_name, model_folder, folds):
    path_str = f'results/plots/metric_plots/{model_folder}/'
    base_path = pathlib.Path(path_str)
    base_path.mkdir(parents=True, exist_ok=True)

    
    # collect values
    all_values = []

    model_types = ['model', 'benchmark']
    for model_type in model_types:
        values = []
        for fold in range(folds):
            path = f'results/metrics/{model_type}_{model_folder}/per_fold{fold}_metrics.json'
            with open(path, "r") as f:
                data = json.load(f)

            values.append(data[metric_name])
        all_values.append(np.array(values))

    plt.figure(figsize=(6, 6))
    plt.boxplot(all_values, labels=model_types, showfliers=True)
    plt.ylabel(metric_name.upper())
    plt.title(f"Model Benchmark comparison ({metric_name})")

    plt.tight_layout()
    plt.savefig(path_str + f'metric_{metric_name}_boxplot', dpi=300, bbox_inches="tight")