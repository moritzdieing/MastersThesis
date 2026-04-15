import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader

from DipsNet.data.datasets import HillDataset

def transform_labels(labels: np.ndarray, mean=None, std=None):
    labels = np.log(labels + 1.0)
    if mean is None:
        mean = labels.mean(axis=0)
        std = labels.std(axis=0)
    return (labels - mean) / std, mean, std

def transform_features(train, sr, sr_grid, feat_scaler=None, sr_scaler=None, sr_threshold=1.0):
    n, h, w, c = train.shape
    train = train.reshape(-1, c)
    if feat_scaler is None:
        feat_scaler = MinMaxScaler()
        sr_scaler = MinMaxScaler(feature_range=(0, sr_threshold))
        train = feat_scaler.fit_transform(train)
        if sr_grid:
            sr = sr_scaler.fit_transform(sr)
    else:
        train = feat_scaler.transform(train)
        if sr_grid:
            sr = sr_scaler.transform(sr)
    train = train.reshape(n, h, w, c)
    return train, sr, feat_scaler, sr_scaler
    
def load_h5(path: str):
    with h5py.File(path, "r") as f:
        return f["X"][:], f["Y"][:]
    
def generate_selectors(vary_resolution: bool, dataset_size: tuple):
    if vary_resolution:
        return np.random.randint(0, 13, dataset_size[0]), np.random.randint(0, 13, dataset_size[1])
    else:
        return np.full((dataset_size[0],), 12), np.full((dataset_size[1],), 12) # always pick last label (25x25 image)
    
def create_datasets(train_path: str, test_path: str, train_selectors: np.ndarray, test_selectors: np.ndarray, sr_grid: bool, sr_threshold: float):
    X_train, y_train = load_h5(train_path)
    X_test, y_test = load_h5(test_path)  
    
    X_train, X_val, y_train, y_val, sel_train, sel_val = train_test_split(X_train, y_train, train_selectors, test_size=1/6, random_state=42)
    
    y_train[:,:,:-1], mean, std = transform_labels(y_train[:,:,:-1])
    y_val[:,:,:-1], _, _ = transform_labels(y_val[:,:,:-1], mean, std)
    y_test[:,:,:-1], _, _ = transform_labels(y_test[:,:,:-1], mean, std)

    X_train, y_train[:,:,-1], feat_scaler, sr_scaler = transform_features(X_train, y_train[:,:,-1], sr_grid, sr_threshold=sr_threshold)
    X_val, y_val[:,:,-1], _, _ = transform_features(X_val, y_val[:,:,-1], sr_grid, feat_scaler, sr_scaler)
    X_test, y_test[:,:,-1], _, _ = transform_features(X_test, y_test[:,:,-1], sr_grid, feat_scaler, sr_scaler)

    train_ds = HillDataset(X_train, y_train, sel_train)
    val_ds = HillDataset(X_val, y_val, sel_val)
    test_ds = HillDataset(X_test, y_test, test_selectors)
    
    return train_ds, val_ds, test_ds, (mean, std)

def create_crossval_loaders(folds: int, batch_size: int, vary_resolution: bool, dataset_size: tuple, threshold_loading: bool, sr_threshold: float, full_observations: bool, sr_grid: bool, test_suffix=None, weibull=False):
    train_selectors, test_selectors = generate_selectors(vary_resolution, dataset_size)
    
    train_loaders, val_loaders, test_loaders = [], [], []
    test_stats = []
    
    obs_string = '_full_obs' if full_observations else ''
    grid_string = 'sr_' if sr_grid else ''
    thresh_string = f'_sr{sr_threshold}.h5' if (threshold_loading and sr_threshold != 1.0) else '.h5'
    for fold in range(folds):
        train_path = f'./data/final_data/cross_val/fold_{fold}/{grid_string}checker_training_data_rand_flat_hill_ts25' + obs_string + thresh_string
        if not test_suffix:
            test_suffix = f'{grid_string}checker_test_data_rand_flat_hill_ts25' + obs_string + thresh_string   
        test_path = f'./data/final_data/cross_val/fold_{fold}/' + test_suffix

        train_ds, val_ds, test_ds, test_stat = create_datasets(
            train_path,
            test_path,
            train_selectors,
            test_selectors,
            sr_grid and not weibull,
            sr_threshold
        )
        
        train_loaders.append(DataLoader(train_ds, batch_size=batch_size, shuffle=True))
        val_loaders.append(DataLoader(val_ds, batch_size=batch_size))
        test_loaders.append(DataLoader(test_ds, batch_size=batch_size))
        test_stats.append(test_stat)

    return train_loaders, val_loaders, test_loaders, test_stats
