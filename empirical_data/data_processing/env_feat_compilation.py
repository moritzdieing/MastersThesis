"""
Environmental Feature Compilation Module

This module provides functions to compute environmental feature statistics (mean, std)
and landcover fractions for spatial units (polygons) using xarray rasters.
"""

import numpy as np
import xarray as xr
import geopandas as gpd
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from shapely.geometry import box

# Initialize logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

def compute_unit_bounds(polygon, side_length):
    bounds = polygon.bounds
    
    center_x = (bounds[0] + bounds[2]) / 2
    center_y = (bounds[1] + bounds[3]) / 2
    
    x_min = center_x - side_length / 2
    x_max = center_x + side_length / 2
    y_min = center_y - side_length / 2
    y_max = center_y + side_length / 2
    
    return box(x_min, y_min, x_max, y_max)

def compute_polygon_env_feature_stats(
    bounds: tuple,
    env_raster: xr.Dataset,
    env_var_names: list,
) -> np.ndarray:
    """
    Compute mean and std of environmental variables for a single polygon.
    
    Args:
        bounds: Tuple (minx, miny, maxx, maxy)
        env_raster: xarray Dataset with environmental variables
        env_var_names: List of variable names to extract
        
    Returns:
        Array of [mean_var1, ..., mean_varN, std_var1, ..., std_varN]
    """
    minx, miny, maxx, maxy = bounds
    
    # Handle y-coordinate ordering (may be descending in rasters)
    y_ascending = env_raster.y.values[0] < env_raster.y.values[-1]
    if y_ascending:
        y_slice = slice(miny, maxy)
    else:
        y_slice = slice(maxy, miny)
    
    # TODO: only use variables [bio15, bio12, sfcWind, bio1, rsds_1981, bio4, pet_]
    
    # Select spatial subset
    subset = env_raster.sel(x=slice(minx, maxx), y=y_slice)
    return np.asarray(subset[env_var_names].to_dataarray().transpose("x", "y", "variable").data)
    # Compute statistics for each variable
    """means = []
    stds = []
    for var in env_var_names:
        if var in subset.data_vars:
            data = subset[var].values
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                means.append(np.nanmean(data))
                stds.append(np.nanstd(data))
        else:
            means.append(np.nan)
            stds.append(np.nan)
    
    return np.array(means + stds, dtype=np.float32)"""


def compute_polygon_landcover_stats(
    bounds: tuple,
    lc_raster: xr.Dataset,
    num_lc_classes: int,
) -> np.ndarray:
    """
    Compute one-hot encoded landcover statistics for a single polygon.
    
    Uses memory-efficient incremental counting instead of full one-hot matrix.
    
    Args:
        bounds: Tuple (minx, miny, maxx, maxy)
        lc_raster: xarray Dataset with 'landcover' variable (int16)
        num_lc_classes: Number of landcover classes
        
    Returns:
        Array of [frac_class0, ..., frac_classN] (proportions of each class)
    """
    minx, miny, maxx, maxy = bounds

    # Handle y-coordinate ordering
    y_ascending = lc_raster.y.values[0] < lc_raster.y.values[-1]
    if y_ascending:
        y_slice = slice(miny, maxy)
    else:
        y_slice = slice(maxy, miny)
    
    # Select spatial subset
    subset = lc_raster.sel(x=slice(minx, maxx), y=y_slice)
    lc_values = subset['landcover'].values.flatten()
    
    # Remove invalid values (-9999 or negative)
    valid_mask = lc_values >= 0
    lc_values = lc_values[valid_mask]
    
    if len(lc_values) == 0:
        return np.full(num_lc_classes, np.nan, dtype=np.float32)
    
    # Count occurrences efficiently using bincount
    counts = np.bincount(lc_values.astype(np.int32), minlength=num_lc_classes)
    fractions = counts[:num_lc_classes] / len(lc_values)
    
    return fractions.astype(np.float32)


def run_environmental_features_compilation_parallel(
    sp_unit_data: gpd.GeoDataFrame,
    env_raster: xr.Dataset,
    lc_raster: xr.Dataset,
    env_var_names: list,
    num_workers: int = 4,
    verbose: bool = True,
    test_grid: bool = False,
    max_side_length: int = 25,
    side_attach: int = 12
) -> gpd.GeoDataFrame:
    """
    Compute environmental feature statistics for each spatial unit using parallel processing.
    
    Leverages Dask for chunked raster access and ThreadPoolExecutor for I/O-bound parallelism.
    
    Args:
        sp_unit_data: GeoDataFrame with polygon geometries
        env_raster: xarray Dataset with environmental feature variables
        lc_raster: xarray Dataset with landcover data
        env_var_names: List of environmental feature variable names. If "landcover" is present, landcover fractions are computed.
        num_workers: Number of parallel workers
        verbose: Whether to show progress
        
    Returns:
        GeoDataFrame with added environmental feature and landcover columns
    """
    logging.info("Compiling environmental features in parallel...")
    
    compute_landcover = "landcover" in env_var_names
    # Filter out "landcover" from env_var_names for env_raster processing
    raster_env_vars = [v for v in env_var_names if v != "landcover"]
    
    # Get landcover class info
    num_lc_classes = 0
    lc_cols = []
    if compute_landcover:
        lc_attrs = lc_raster['landcover'].attrs
        if 'original_classes' in lc_attrs:
            lc_classes = eval(lc_attrs['original_classes'])
            num_lc_classes = len(lc_classes)
        lc_cols = [f"lc_frac_{i}" for i in range(num_lc_classes)]
    
    # Generate column names
    side_length_km = max_side_length
    env_feature_cols = raster_env_vars #+ [f"std_{v}" for v in raster_env_vars]
    
    # Pre-allocate arrays for results
    n_units = len(sp_unit_data)
    env_feature_results = np.zeros((n_units, side_length_km, side_length_km, len(env_feature_cols)), dtype=np.float32)
    if compute_landcover:
        lc_results = np.zeros((n_units, num_lc_classes), dtype=np.float32)
    
    # Extract bounds for all polygons, before scale bounds to full 25x25km tile
    sp_unit_data['geometry_full'] = sp_unit_data['geometry'].apply(lambda geom: compute_unit_bounds(geom, side_length_km * 1000))
    bounds_list = [geom.bounds for geom in sp_unit_data.geometry_full]
    
    def process_polygon(args):
        idx, bounds = args
        env_feature_stats = compute_polygon_env_feature_stats(bounds, env_raster, raster_env_vars)
        
        # Drop tile if shape is wrong
        if env_feature_stats.shape[:2] != (max_side_length, max_side_length):
            return idx, None, None

        lc_stats = None
        if compute_landcover:
            lc_stats = compute_polygon_landcover_stats(bounds, lc_raster, num_lc_classes)
        return idx, env_feature_stats, lc_stats
    
    # Process in parallel
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        tasks = [(i, b) for i, b in enumerate(bounds_list)]
        results = list(tqdm(
            executor.map(process_polygon, tasks),
            total=n_units,
            desc="Extracting environmental features",
            disable=not verbose,
            miniters=max(n_units // 100, 1),
        ))
    
    valid_indices = []
    # Collect results
    for idx, env_feature_stats, lc_stats in results:
        if env_feature_stats is None:
            continue

        env_feature_results[idx] = env_feature_stats
        valid_indices.append(idx)
        if compute_landcover:
            lc_results[idx] = lc_stats


    sp_unit_data = sp_unit_data.iloc[valid_indices].reset_index(drop=True)
    env_feature_results = env_feature_results[valid_indices]

    # for test grid: impute for better plots, drop if center is too much ocean
    if test_grid:
        center_size = min(2 * side_attach + 3, 25)  
        half = center_size // 2
        center = env_feature_results[:, 12-half:12+half+1, 12-half:12+half+1, :]
        channel_all_nan = np.isnan(center).all(axis=(1, 2))  # (N, 7)
        center_mask = ~channel_all_nan.any(axis=1)

        sp_unit_data = sp_unit_data.iloc[center_mask].reset_index(drop=True)
        env_feature_results = env_feature_results[center_mask]

        # just now for generating plots --> might change such that only if center in not full water 
        valid_mask = ~sp_unit_data['sr'].isna().values
        for i in range(env_feature_results.shape[3]):  # channels
            mean_val = np.nanmean(env_feature_results[..., i])
            env_feature_results[..., i] = np.nan_to_num(
                env_feature_results[..., i],
                nan=mean_val
            )
    else:
        valid_mask = ~np.isnan(env_feature_results).any(axis=(1, 2, 3)) & ~sp_unit_data['sr'].isna().values
        env_feature_results = env_feature_results[valid_mask]
        sp_unit_data = sp_unit_data.iloc[valid_mask].reset_index(drop=True)    
    
    return sp_unit_data, env_feature_results


if __name__ == "__main__":    
    from utils_eva import EVADataset
    from utils_features import EnvironmentalFeatureDataset
    from SR_compilation_ckdtree import run_SR_compilation_ckdtree
    from utils_canada import CANADADataset

    lat_min, lat_max = 45.5, 48.0
    lon_min, lon_max = 5.8, 10.6

    bbox = (lat_min, lat_max, lon_min, lon_max)
    
    logging.info("Running tests for env_feat_compilation module...")
    eva_dataset = EVADataset()
    df = eva_dataset.load_species_matrix(bbox=box(lon_min, lat_min, lon_max, lat_max))
    #df = CANADADataset().read_species_data()
    env_var_names = [
        "bio1",
        "pet_penman_mean",
        "sfcWind_mean",
        "bio4",
        "rsds_1981-2010_range_V.2.1",
        "bio12",
        "bio15"
    ]

    n_test_sp_units = 2000
    unit_area = 1e3
    
    test_gdf = run_SR_compilation_ckdtree(
        df=df,
        n_sp_units=len(df),
        unit_area=unit_area,
        verbose=True,
        random_state=42,
    )
    
    print(test_gdf.dtypes)
    print(test_gdf[['sp_unit_area']][:10])
    print(test_gdf[['geometry']][:10])
    
    env_features = EnvironmentalFeatureDataset(canada=False)
    env_ds, lc_ds = env_features.load(use_cache=True, bbox=box(lon_min-1, lat_min-1, lon_max+1, lat_max+1))
    print(list(env_var_names))
    print(env_ds)

    # Test single polygon stats
    bounds = test_gdf.geometry.iloc[10].bounds
    print(bounds)
    env_stats = compute_polygon_env_feature_stats(bounds, env_ds, list(env_var_names))
    print(list(env_ds.data_vars))
    print(env_stats.shape)
    
    num_classes = len(eval(lc_ds["landcover"].attrs["class_mapping"]))
    lc_stats = compute_polygon_landcover_stats(bounds, lc_ds, num_classes)
    
    # Test parallel compilation
    env_features = list(env_var_names) #+ ["landcover"]
    logging.info("Testing parallel compilation...")
    result_gdf, input_feats = run_environmental_features_compilation_parallel(
        test_gdf, env_ds, lc_ds, env_features, num_workers=100
    )

    print(f"X shape: {input_feats.shape}")  # (n, 25, 25, 7)

    # Pro Feature-Channel checken:
    for i in range(input_feats.shape[-1]):
        nan_count = np.isnan(input_feats[:, :, :, i]).sum()
        print(f"Feature {i}: {nan_count} NaN values")
    
    print(result_gdf.dtypes)
    print(result_gdf[['resolution']][:10])
    print(result_gdf[['zoom_area']][:10])
    print(result_gdf[['observed_area']][:100])
    print(np.isnan(result_gdf[['sr']]).sum())
    print(input_feats[:10].shape)