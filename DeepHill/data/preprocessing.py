import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from DeepHill.data.datasets import HillDataset

def transform_labels(labels: np.ndarray, mean=None, std=None):
    """
    Log transform & normalize labels. Sampling rate is excluded.
    """
    labels = np.log(labels + 1.0)
    if mean is None: 
        mean = labels.mean(axis=0)
        std = labels.std(axis=0)
    return (labels - mean) / std, mean, std
    
def load_h5(path: str):
    with h5py.File(path, "r") as f:
        return f["X"][:], f["Y"][:]
    
def generate_selectors(vary_resolution: bool, dataset_size: tuple):
    if vary_resolution:
        return np.random.randint(0, 13, dataset_size[0]), np.random.randint(0, 13, dataset_size[1])
    else:
        return np.full((dataset_size[0],), 12), np.full((dataset_size[1],), 12) # always pick last label (25x25 image)
    
def create_datasets(train_path: str, test_path: str, train_selectors: np.ndarray, test_selectors: np.ndarray, threshold_loading: bool, sr_threshold: float):
    X_train, y_train = load_h5(train_path)
    X_test, y_test = load_h5(test_path)
    
    # since eval. should be done on full obs., maybe use later
    if threshold_loading:
        mask = y_train[:, -1, 3] <= sr_threshold
        X_train = X_train[mask]
        y_train = y_train[mask]
        train_selectors = train_selectors[mask]
        
    y_train[:,:,:-1], mean, std = transform_labels(y_train[:,:,:-1])
    y_test[:,:,:-1], _, _ = transform_labels(y_test[:,:,:-1], mean, std)
    
    X_train, X_val, y_train, y_val, sel_train, sel_val = train_test_split(X_train, y_train, train_selectors, test_size=1/6, random_state=42)
    
    train_ds = HillDataset(X_train, y_train, sel_train)
    val_ds = HillDataset(X_val, y_val, sel_val)
    test_ds = HillDataset(X_test, y_test, test_selectors)
    
    return train_ds, val_ds, test_ds, (mean, std)

def create_crossval_loaders(folds: int, batch_size: int, vary_resolution: bool, dataset_size: tuple, threshold_loading: bool, sr_threshold: float, full_observations: bool, fine_grid: bool):
    train_selectors, test_selectors = generate_selectors(vary_resolution, dataset_size)
    
    train_loaders, val_loaders, test_loaders = [], [], []
    test_stats = []
    
    path_suffix = '_full_obs.h5' if full_observations else '.h5'
    grid_string = 'fine_' if fine_grid else ''
    for fold in range(folds):
        train_path = f'./data/final_data/cross_val/fold_{fold}/{grid_string}checker_training_data_rand_flat_hill_ts25' + path_suffix
        test_path = f'./data/final_data/cross_val/fold_{fold}/{grid_string}checker_test_data_rand_flat_hill_ts25' + path_suffix   
        
        train_ds, val_ds, test_ds, test_stat = create_datasets(
            train_path,
            test_path,
            train_selectors,
            test_selectors,
            threshold_loading,
            sr_threshold
        )
        
        train_loaders.append(DataLoader(train_ds, batch_size=batch_size, shuffle=True))
        val_loaders.append(DataLoader(val_ds, batch_size=batch_size))
        test_loaders.append(DataLoader(test_ds, batch_size=batch_size))
        test_stats.append(test_stat)

    return train_loaders, val_loaders, test_loaders, test_stats
