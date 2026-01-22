
import xarray as xr
import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde, spearmanr
from matplotlib.patches import Patch

from scripts.generate_richness_model_data import assign_checkerboard_folds_array

PATH_ENV_COVARIATES = "../data/CHELSA/CHELSA_EU.nc"
PATH_FINAL_DATA = "../data/final_data/"

def display_blocks(checkerboard, block_idx):
    with xr.open_dataset("../data/intermediate_data/CHELSA_Switzerland.nc") as ds:
        env_covariates = ds.load()

    env_covariates = env_covariates.to_dataarray().transpose("x", "y", "variable").data

    # subarray = env_covariates[blocks[block_idx][0][0]:blocks[block_idx][0][1], blocks[block_idx][1][0]:blocks[block_idx][1][1], :]
    # masked = np.ma.array(env_covariates, mask=False)
    # masked[blocks[block_idx][0][0]:blocks[block_idx][0][1], blocks[block_idx][1][0]:blocks[block_idx][1][1], :] = np.ma.masked
    test_mask = checkerboard == block_idx
    train_mask = ~test_mask 

    print(env_covariates.shape)
    masked = test_mask[...,None] * env_covariates
    print(test_mask.shape)
    print(masked.shape)

    plt.imshow(masked[:,:,2].T, origin='upper', aspect='auto')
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
    print(f"Fold {fold}:")
    with h5py.File(base_path + "checker_training_data_rand_flat_hill_ts25_full_obs.h5", "r") as f:
        X_train = f["X"][:]
        y_train = f["Y"][:][:,-1,hill_alpha]
    X_train_mean = np.mean(X_train, axis=(1,2))

    with h5py.File(base_path + "checker_test_data_rand_flat_hill_ts25_full_obs.h5", "r") as f:
        X_test = f["X"][:]
        y_test = f["Y"][:][:,-1,hill_alpha]
    X_test_mean = np.mean(X_test, axis=(1,2))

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
        )

        sns.kdeplot(
            x=y_test,
            y=X_test_mean[:, i],
            levels=5,
            color="tab:orange",
            linewidths=1.5,
            ax=ax,
        )

        coverage = kde_coverage_2d(X_train_mean[:, i], y_train, X_test_mean[:, i], y_test)
        ax.text(
            0.02, 0.98,
            f"Test Coverage: {coverage:.1f}%",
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
            legend_handles = [
                Patch(facecolor="tab:blue", alpha=0.4, label="Train"),
                Patch(facecolor="tab:orange", alpha=0.4, label="Test")
            ]
            ax.legend(handles=legend_handles)
        print(f'Added feature {i}.')

    plt.tight_layout()
    plt.savefig(f'../../dataset_stats/checker_feature_kde_fold{fold}_hill{hill_alpha}.png', dpi=300, bbox_inches="tight")
    # plt.show()

def compute_coupling_strength(base_path, hill_alpha):
    with h5py.File(base_path + "checker_training_data_rand_flat_hill_ts25_full_obs.h5", "r") as f:
        X_train = f["X"][:]
        y_train = f["Y"][:][:,-1,hill_alpha]
    X_train_mean = np.mean(X_train, axis=(1,2))

    with h5py.File(base_path + "checker_test_data_rand_flat_hill_ts25_full_obs.h5", "r") as f:
        X_test = f["X"][:]
        y_test = f["Y"][:][:,-1,hill_alpha]
    X_test_mean = np.mean(X_test, axis=(1,2))

    n_features = X_train_mean.shape[1]

    rho_train = np.zeros(n_features)
    rho_test = np.zeros(n_features)

    for i in range(n_features):
        rho_train[i], _ = spearmanr(X_train_mean[:, i], y_train)
        rho_test[i], _  = spearmanr(X_test_mean[:, i], y_test)

    features = np.arange(n_features)
    bar_width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        features - bar_width / 2,
        rho_train,
        width=bar_width,
        label="Train",
        alpha=0.8
    )

    ax.bar(
        features + bar_width / 2,
        rho_test,
        width=bar_width,
        label="Test",
        alpha=0.8
    )

    ax.set_xticks(features)
    ax.set_xticklabels([f"Feature {i+1}" for i in features])
    ax.set_ylabel("Spearman correlation (ρ)")
    ax.set_title("Feature–label coupling")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()

    plt.tight_layout()
    plt.show()

def print_filtered_stats(base_path, sr_threshold):
    with h5py.File(base_path + "training_data_rand_flat_hill_ts25.h5", "r") as f:
        y_train = f["Y"][:][:,-1,:]

    with h5py.File(base_path + "test_data_rand_flat_hill_ts25.h5", "r") as f:
        y_test = f["Y"][:][:,-1,:]

    ind_train = y_train[:,3] < sr_threshold
    print(np.unique(ind_train, return_counts=True))
    y_train_ts = y_train[ind_train]
    print(y_train_ts.shape)

    ind_test = y_test[:,3] < sr_threshold
    print(np.unique(ind_test, return_counts=True))
    y_test_ts = y_test[ind_test]
    print(y_test_ts.shape)


if __name__ == "__main__":
    checkerboard = assign_checkerboard_folds_array((576, 300), 6, block_size=(576 / 6, 300 / 4))
    fold = 3
    # display_blocks(checkerboard, block_idx=fold)
    folds = 6
    hill_alpha = 0
    for i in range(folds):
        base_path = PATH_FINAL_DATA + f'/cross_val/fold_{i}/'
        # print_filtered_stats(base_path, 0.49)

        create_cv_kde(base_path, hill_alpha, i)
    # compute_coupling_strength(PATH_FINAL_DATA + f'/cross_val/fold_{fold}/', 1)
