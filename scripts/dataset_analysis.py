
import xarray as xr
import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde

from generate_richness_model_data_rand import generate_cross_val_blocks

PATH_ENV_COVARIATES = "../data/CHELSA/CHELSA_EU.nc"
PATH_FINAL_DATA = "../data/final_data/"

def display_blocks(blocks):
    with xr.open_dataset("../data/intermediate_data/CHELSA_Switzerland.nc") as ds:
        env_covariates = ds.load()

    env_covariates = env_covariates.to_dataarray().transpose("x", "y", "variable").data

    block_idx = 1
    subarray = env_covariates[blocks[block_idx][0][0]:blocks[block_idx][0][1], blocks[block_idx][1][0]:blocks[block_idx][1][1], :]
    masked = np.ma.array(env_covariates, mask=False)
    masked[blocks[block_idx][0][0]:blocks[block_idx][0][1], blocks[block_idx][1][0]:blocks[block_idx][1][1], :] = np.ma.masked

    print(env_covariates.shape)
    plt.imshow(subarray[:,:,2].T, origin='upper', aspect='auto')
    plt.xlabel("X axis")
    plt.ylabel("Y axis")
    plt.colorbar(label="Value")
    plt.show()

def kde_coverage_2d(x_train, y_train,x_test, y_test,density_quantile=0.01):
    """
    Returns percentage of test points covered by train KDE.
    """
    kde_train = gaussian_kde(np.vstack([x_train, y_train]))

    train_density = kde_train(np.vstack([x_train, y_train]))
    threshold = np.quantile(train_density, density_quantile) # if density bigger quantity value than region considered to be cov by train data

    test_density = kde_train(np.vstack([x_test, y_test])) 
    covered = test_density > threshold # bool arr.: 1 if test area covered
    return covered.mean() * 100 # avg. test area covered

def create_cv_kde(base_path, hill_alpha, fold):
    with h5py.File(base_path + "training_data_rand_flat_hill_ts25_full_obs.h5", "r") as f:
        X_train = f["X"][:]
        y_train = f["Y"][:][:,-1,hill_alpha]
    X_train_mean = np.mean(X_train, axis=(1,2))
    print(X_train_mean.shape, y_train.shape)

    with h5py.File(base_path + "test_data_rand_flat_hill_ts25_full_obs.h5", "r") as f:
        X_test = f["X"][:]
        y_test = f["Y"][:][:,-1,hill_alpha]
    X_test_mean = np.mean(X_test, axis=(1,2))
    print(X_test_mean.shape, y_test.shape)

    n_features = X_train_mean.shape[-1]
    fig, axes = plt.subplots(1, n_features, figsize=(4*n_features, 4), sharex=True)

    for i in range(n_features):
        ax = axes[i]

        sns.kdeplot(
            x=y_train,
            y=X_train_mean[:, i],
            levels=5,
            color="tab:blue",
            linewidths=1.5,
            ax=ax,
            label="Train"
        )

        sns.kdeplot(
            x=y_test,
            y=X_test_mean[:, i],
            levels=5,
            color="tab:orange",
            linewidths=1.5,
            ax=ax,
            label="Test"
        )

        coverage = kde_coverage_2d(X_train_mean[:, i], y_train, X_test_mean[:, i], y_test)
        ax.text(
            0.02, 0.98,
            f"Coverage: {coverage:.1f}%",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
        )

        ax.set_title(f"Feature {i}")
        ax.set_xlabel("Label")
        if i == 0:
            ax.set_ylabel("Feature value")
        print(f'Added feature {i}.')

    plt.tight_layout()
    plt.savefig(f'../../dataset_stats/feature_kde_fold{fold}_hill{hill_alpha}.png', dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    blocks = generate_cross_val_blocks(2, 3, 576, 300)
    # display_blocks(blocks)
    folds = 6
    hill_alpha = 0
    for i in range(folds):
        base_path = PATH_FINAL_DATA + f'/cross_val/fold_{i}/'
        create_cv_kde(base_path, hill_alpha, i)
