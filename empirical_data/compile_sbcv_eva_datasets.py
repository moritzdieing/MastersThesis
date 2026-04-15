"""
Compiles training samples based on EVA and environmental feature data using Spatial Block Cross-Validation.

This script generates training data by:
1. Loading EVA species data.
2. Assigning spatial blocks (checkerboard) to each plot.
3. Splitting data into `n_splits` folds based on spatial blocks.
4. For each fold:
    - Generating random spatial units (polygons) for training (using training plots).
    - Generating random spatial units (polygons) for testing (using testing plots).
    - Computing species richness within each polygon.
    - Extracting environmental feature statistics.
    - Saving the datasets.
"""

import geopandas as gpd
from pathlib import Path
import numpy as np
import xarray as xr
import logging
import json
import random
import os
import multiprocessing as mp
from shapely.geometry import box
import h5py
import pandas as pd
import matplotlib.pyplot as plt

from data_processing.utils_eva import EVADataset
from data_processing.spatial_folds import assign_checkerboard_folds
from data_processing.utils_features import EnvironmentalFeatureDataset
from data_processing.SR_compilation_ckdtree import run_SR_compilation_ckdtree, run_SR_compilation_ckdtree_grid
from data_processing.env_feat_compilation import run_environmental_features_compilation_parallel
from data_processing.utils_canada import CANADADataset
# from utils import get_git_hash TODO: download later

# Initialize logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
numba_logger = logging.getLogger("numba")
numba_logger.setLevel(logging.WARNING)

_EVA_DF = None
_ENV_DS = None
_LC_DS = None
_OUTPUT_PATH = None
_GRID_CENTERS = None


CONFIG = {
    "output_file_path": 
        Path(f"data/empirical_data/czech15x15Abl3d")
    ,
    "env_vars": [
        "bio1",
        "pet_penman_mean",
        "sfcWind_mean",
        "bio4",
        "rsds_1981-2010_range_V.2.1",
        "bio12",
        "bio15",
    ],
    "unit_area_dl": 1e3,
    "random_state": 42,
    "verbose": True,
    "num_workers": 100,  # number of parallel workers for env feature compilation
    "n_splits": 6, # number of spatial folds, should be >=3
    "block_size": 1_000, # Block size in meters (e.g., 20km x 20km)
    "ratio_samples_plots": 1.0, # ratio of genrated train/val/test samples to raw plots, should be ~1
    "max_side_length": 15, # usually 25 (TODO)
    "gridded": False,
    "side_attach": 12,
    "country": "czech" # or ned, czech, suisse, canada
}

# for each country as [lat_max, lat_min, lon_max, lon_min]
BBOXES = {
    "canada": [45, 51.3, -72, -58.8],
    "ned": [50.5, 53.8,2.7, 7.3],
    "czech": [48.4, 51.0, 11.4, 19.4],
    "suisse": [45.5, 48.0,5.8, 10.6]
}

def generate_grid_centers_from_df(df, side_length):
    """
    Generate a global non-overlapping grid of centers covering all plots.
    """
    minx, miny, maxx, maxy = df.total_bounds

    # number of cells in each direction
    nx = int(np.ceil((maxx - minx) / side_length))
    ny = int(np.ceil((maxy - miny) / side_length))

    xs = minx + (np.arange(nx) + 0.5) * side_length
    ys = miny + (np.arange(ny) + 0.5) * side_length

    xv, yv = np.meshgrid(xs, ys)

    centers = np.column_stack([xv.ravel(), yv.ravel()])

    return centers

def run_sp_unit_compilation(
    df: gpd.GeoDataFrame,
    env_raster: xr.Dataset,
    lc_raster: xr.Dataset,
    n_sp_units: int,
    area_range: tuple,
    centers=None,
    verbose: bool = CONFIG["verbose"],
    env_var_names: list = CONFIG["env_vars"],
) -> gpd.GeoDataFrame:
    """
    Full pipeline: generate spatial units, compute SR, and extract environmental features.
    """
    # Step 1: Generate spatial units and compute SR
    if not CONFIG['gridded']:
        sp_unit_data = run_SR_compilation_ckdtree(
            df, n_sp_units, area_range, max_side_length=CONFIG["max_side_length"], verbose=verbose
        )
    else:
        # max side length only for ablation study, no need to plot
        sp_unit_data = run_SR_compilation_ckdtree_grid(
            df, area_range, centers,verbose=verbose, side_attach=CONFIG["side_attach"]
        ) 

    
    # Step 2: Validate SR
    if not CONFIG['gridded']:
        assert (sp_unit_data.sr > 0).all(), "Found spatial units with zero species richness"
    
    # Step 3: Extract environmental features
    sp_unit_data, input_feats = run_environmental_features_compilation_parallel(
        sp_unit_data, env_raster, lc_raster, env_var_names, max_side_length=CONFIG["max_side_length"],num_workers=CONFIG["num_workers"], verbose=verbose, test_grid=CONFIG['gridded'], side_attach=CONFIG["side_attach"]
    )
    
    return sp_unit_data, input_feats

def save_compiled_data(
    sp_unit_data: gpd.GeoDataFrame,
    input_feats,
    output_path: Path,
    filename: str,
) -> None:
    """
    Save compiled spatial unit data to GeoParquet format.
    """
    file_path = output_path / f"{filename}.parquet"
    logging.info(f"Saving compiled data to {file_path}")
    
    sp_unit_data.to_parquet(
        file_path,
        compression='zstd',
        index=False,
    )

    h5_path = output_path / f"{filename}_features.h5"
    logging.info(f"Saving input features to {h5_path} (shape: {input_feats.shape})")
    with h5py.File(h5_path, 'w') as f:
        f.create_dataset(
            'input_feats',
            data=input_feats,
            compression='gzip',
            compression_opts=4,  # Compression level 0-9
            chunks=True,  # Enable chunking for better I/O
        )
    
    # Also save a lightweight summary
    summary_path = output_path / f"{filename}_summary.json"
    summary = {
        "ratio_samples_plots": CONFIG["ratio_samples_plots"],
        "environmental_variables": CONFIG["env_vars"],
        "n_samples": len(sp_unit_data),
        "columns": list(sp_unit_data.columns),
        "sr_range": [int(sp_unit_data.sr.min()), int(sp_unit_data.sr.max())],
        "h1_range": [int(sp_unit_data.h1.min()), int(sp_unit_data.h1.max())],
        "h2_range": [int(sp_unit_data.h2.min()), int(sp_unit_data.h2.max())],
        "res_range": [float(sp_unit_data.resolution.min()), float(sp_unit_data.resolution.max())],
    }
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

def configure_worker_logging(fold_id: int) -> None:
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        f"%(asctime)s - %(levelname)s - Fold {fold_id} - %(message)s"
    )
    handler.setFormatter(formatter)
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)

    numba_logger = logging.getLogger("numba")
    numba_logger.setLevel(logging.WARNING)


def process_fold(fold_id: int) -> int:
    configure_worker_logging(fold_id)
    logger = logging.getLogger(__name__)
    logger.info(f"Processing Fold {fold_id + 1}/{CONFIG['n_splits']}...")

    df = _EVA_DF
    env_ds = _ENV_DS
    lc_ds = _LC_DS
    output_path = _OUTPUT_PATH

    test_fold_id = fold_id
    val_fold_id = (fold_id + 1) % CONFIG["n_splits"]

    test_df = df[df["spatial_split"] == test_fold_id]
    val_df = df[df["spatial_split"] == val_fold_id]
    train_df = df[(df["spatial_split"] != test_fold_id) & (df["spatial_split"] != val_fold_id)]

    logger.info(
        f"Fold {fold_id}: Train plots: {len(train_df):,}, "
        f"Val plots: {len(val_df):,}, Test plots: {len(test_df):,}"
    )
    print(train_df.dtypes) 

    if not CONFIG['gridded']:
        logger.info(f"Generating training samples for Fold {fold_id}...")
        train_data, train_feats = run_sp_unit_compilation(
            train_df,
            env_ds,
            lc_ds,
            n_sp_units=int(CONFIG["ratio_samples_plots"] * len(train_df)),
            area_range=CONFIG["unit_area_dl"],
            env_var_names=CONFIG["env_vars"],
        )
        save_compiled_data(train_data, train_feats, output_path, f"fold_{fold_id}_train")

    logger.info(f"Generating validation samples for Fold {fold_id}...")
    if not CONFIG['gridded']:
        val_data, val_feats = run_sp_unit_compilation(
            val_df,
            env_ds,
            lc_ds,
            n_sp_units=int(CONFIG["ratio_samples_plots"] * len(val_df)),
            area_range=CONFIG["unit_area_dl"],
            env_var_names=CONFIG["env_vars"],
        )
        save_compiled_data(val_data, val_feats, output_path, f"fold_{fold_id}_val")

    logger.info(f"Generating test samples for Fold {fold_id}...")
    test_data, test_feats = run_sp_unit_compilation(
        test_df,
        env_ds,
        lc_ds,
        centers=_GRID_CENTERS,
        n_sp_units=int(CONFIG["ratio_samples_plots"] * len(test_df)),
        area_range=CONFIG["unit_area_dl"],
        env_var_names=CONFIG["env_vars"],
    )
    save_compiled_data(test_data, test_feats, output_path, f"fold_{fold_id}_test")

    logger.info(f"Completed Fold {fold_id}.")
    return fold_id

if __name__ == "__main__":
    # Set up random seeds for reproducibility
    random.seed(CONFIG["random_state"])
    np.random.seed(CONFIG["random_state"])

    if CONFIG['country'] == 'canada':
        bbox, _bbox = None, None
        if CONFIG['gridded']:
            lat_min, lat_max, lon_min, lon_max = BBOXES[CONFIG['country']]
            bbox = box(lon_min, lat_min, lon_max, lat_max)
            _bbox = box(lon_min-2, lat_min-2, lon_max+2, lat_max+2)
        print('USING CANADA')
        output_file_path = Path(f"data/empirical_data/canada")
        output_file_path.mkdir(parents=True, exist_ok=True)
        df = CANADADataset().read_species_data(bbox=bbox)
        logging.info(f"Loaded {len(df):,} plots")

        # Load environmental rasters
        logging.info("Loading environmental rasters...")
        env_features = EnvironmentalFeatureDataset(canada=True)
        chelsa_dem_ds, lc_ds = env_features.load(use_cache=True, bbox=_bbox, epsg="EPSG:32198")
    else:
        # Set up output directory with git hash
        # sha = get_git_hash()
        output_file_path = CONFIG["output_file_path"] #sha
        output_file_path.mkdir(parents=True, exist_ok=True)

        lat_min, lat_max, lon_min, lon_max = BBOXES[CONFIG['country']]
        
        # Load EVA data (species matrix format)
        logging.info("Loading EVA data...")
        df = EVADataset().load_species_matrix(bbox=box(lon_min, lat_min, lon_max, lat_max))
        logging.info(f"Loaded {len(df):,} plots")

        # Load environmental rasters
        logging.info("Loading environmental rasters...")
        env_features = EnvironmentalFeatureDataset()
        chelsa_dem_ds, lc_ds = env_features.load(use_cache=True, bbox=box(lon_min-2, lat_min-2, lon_max+2, lat_max+2))

    # these are the files used for the country heatmap
    if CONFIG['gridded']:
        output_file_path = Path(f"data/empirical_data/test_grid/{CONFIG['country']}_{CONFIG['side_attach']*2+1}")
        output_file_path.mkdir(parents=True, exist_ok=True)

    # Assign spatial folds
    logging.info("Assigning spatial folds...")
    df = assign_checkerboard_folds(
        df, 
        n_splits=CONFIG["n_splits"], 
        block_size=CONFIG["block_size"]
    )

    logging.info("Generating global prediction grid...")

    side = 2 * CONFIG["unit_area_dl"] * CONFIG["side_attach"] + CONFIG["unit_area_dl"]
    GRID_CENTERS = generate_grid_centers_from_df(df, side_length=side)

    _GRID_CENTERS = GRID_CENTERS
    _EVA_DF = df
    _ENV_DS = chelsa_dem_ds
    _LC_DS = lc_ds
    _OUTPUT_PATH = output_file_path
    
    ctx = mp.get_context("fork")
    n_workers = min(CONFIG["n_splits"], os.cpu_count() or 1)
    logging.info(f"Processing folds in parallel with {n_workers} workers...")
    with ctx.Pool(processes=n_workers) as pool:
        for _ in pool.imap_unordered(process_fold, range(CONFIG["n_splits"])):
            pass

    with open(output_file_path / "config_used.json", 'w') as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in CONFIG.items()}, f, indent=2)
    logging.info("\nDone!")
