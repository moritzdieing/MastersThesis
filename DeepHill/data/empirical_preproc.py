import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import geopandas as gpd

from DeepHill.data.datasets import EmpricalDataset

def transform_labels(labels: np.ndarray, mean=None, std=None):
    """
    Log transform & normalize labels. Sampling rate is excluded.
    """
    labels = np.log(labels + 1.0)
    if mean is None:
        mean = labels.mean(axis=0)
        std = labels.std(axis=0)
    return (labels - mean) / std, mean, std

def load_data(path: str):
    with h5py.File(path + '_features.h5', "r") as f:
        X = f["input_feats"][:]
    metadata = gpd.read_parquet(path + '.parquet')
    y = metadata['sr'].values
    resolution = metadata['resolution'].values
    sampling_rate = metadata['observed_area'].values
    return X, resolution, sampling_rate, y

def load_fold_data(fold: int):
    base_path = f'data/empirical_data/sbcv/fold_{fold}_'
    train_path = base_path + 'train'
    X_train, res_train, sr_train, y_train = load_data(train_path)
    val_path = base_path + 'val'
    X_val, res_val, sr_val, y_val = load_data(val_path)
    test_path = base_path + 'test'
    X_test, res_test, sr_test, y_test = load_data(test_path)

    y_train, mean, std = transform_labels(y_train)
    y_val, _, _ = transform_labels(y_val, mean, std)

    train_ds = EmpricalDataset(X_train, y_train, res_train, sr_train)
    val_ds = EmpricalDataset(X_val, y_val, res_val, sr_val)
    test_ds = EmpricalDataset(X_test, y_test, res_test, sr_test)

    return train_ds, val_ds, test_ds, (mean, std)

def create_crossval_loaders(folds: int, batch_size: int,):

    train_loaders, val_loaders, test_loaders = [], [], []
    test_stats = []

    for fold in range(folds):
        train_ds, val_ds, test_ds, test_stat = load_fold_data(fold)
        
        train_loaders.append(DataLoader(train_ds, batch_size=batch_size, shuffle=True))
        val_loaders.append(DataLoader(val_ds, batch_size=batch_size))
        test_loaders.append(DataLoader(test_ds, batch_size=batch_size))
        test_stats.append(test_stat)

    return train_loaders, val_loaders, test_loaders, test_stats