import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader
import geopandas as gpd

from DipsNet.data.datasets import EmpricalDataset

def transform_labels(labels: np.ndarray, mean=None, std=None):
    labels = np.log(labels + 1.0)
    if mean is None:
        mean = labels.mean(axis=0)
        std = labels.std(axis=0)
    return (labels - mean) / std, mean, std

def transform_features(train, sr, feat_scaler=None, sr_scaler=None, weibull=False):
    n, h, w, c = train.shape
    train = train.reshape(-1, c)
    sr = sr.reshape(-1, 1)
    if feat_scaler is None:
        feat_scaler = MinMaxScaler()
        sr_scaler = MinMaxScaler()
        train = feat_scaler.fit_transform(train)
        if not weibull:
            sr = sr_scaler.fit_transform(sr)
    else:
        train = feat_scaler.transform(train)
        if not weibull:
            sr = sr_scaler.transform(sr)
    train = train.reshape(n, h, w, c)
    sr = sr.squeeze()
    return train, sr, feat_scaler, sr_scaler

def load_data(path: str):
    with h5py.File(path + '_features.h5', "r") as f:
        X = f["input_feats"][:]
    metadata = gpd.read_parquet(path + '.parquet')
    y1 = metadata['sr'].values
    y2 = metadata['h1'].values
    y3 = metadata['h2'].values
    resolution = metadata['resolution'].values
    sampling_rate = metadata['observed_area'].values
    Y = np.stack([y1, y2, y3], axis=-1)[:, None, :]
    return X, resolution, sampling_rate, Y

def load_fold_data(fold: int, data_location: str, weibull: bool, overwrite_location=None, center_crop=None):
    base_path = f'data/empirical_data/{data_location}/fold_{fold}_'
    train_path = base_path + 'train'
    X_train, res_train, sr_train, y_train = load_data(train_path)
    val_path = base_path + 'val'
    X_val, res_val, sr_val, y_val = load_data(val_path)
    if overwrite_location is not None:
        base_path = f'data/empirical_data/{overwrite_location}/fold_{fold}_'
    test_path = base_path + 'test'
    X_test, res_test, sr_test, y_test = load_data(test_path)

    X_train, sr_train, feat_scaler, sr_scaler = transform_features(X_train, sr_train, weibull=weibull)
    X_val, sr_val, _, _ = transform_features(X_val, sr_val, feat_scaler, sr_scaler, weibull=weibull)
    X_test, sr_test, _, _ = transform_features(X_test, sr_test, feat_scaler, sr_scaler, weibull=weibull)

    y_train, mean, std = transform_labels(y_train)
    y_val, _, _ = transform_labels(y_val, mean, std)

    train_ds = EmpricalDataset(X_train, y_train, res_train, sr_train, center_crop)
    val_ds = EmpricalDataset(X_val, y_val, res_val, sr_val, center_crop)
    test_ds = EmpricalDataset(X_test, y_test, res_test, sr_test, center_crop)

    return train_ds, val_ds, test_ds, (mean, std)

def create_crossval_loaders(folds: int, batch_size: int, data_location: str, weibull=False, overwrite_location=None, center_crop=None):

    train_loaders, val_loaders, test_loaders = [], [], []
    test_stats = []

    for fold in range(folds):
        train_ds, val_ds, test_ds, test_stat = load_fold_data(fold, data_location, weibull, overwrite_location, center_crop)
        
        train_loaders.append(DataLoader(train_ds, batch_size=batch_size, shuffle=True))
        val_loaders.append(DataLoader(val_ds, batch_size=batch_size))
        test_loaders.append(DataLoader(test_ds, batch_size=batch_size))
        test_stats.append(test_stat)

    return train_loaders, val_loaders, test_loaders, test_stats