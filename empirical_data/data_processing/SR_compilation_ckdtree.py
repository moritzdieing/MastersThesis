"""
Memory-efficient species richness computation using cKDTree.

Spatial queries optimized for large-scale biodiversity datasets.
"""

import pandas as pd
import geopandas as gpd
from pathlib import Path
import numpy as np
import logging
from tqdm import tqdm
from shapely.geometry import box
from scipy.spatial import cKDTree

# from utils_eva import EVADataset
from data_processing.utils_eva import EVADataset


def np_power_zero0(base, exp):
    """Power function that returns 0 where base is 0 (mirrors jnp_power_zero0)."""
    return np.where(base != 0, np.power(base, exp, where=(base != 0)), 0)

def compute_hill_diversity_np(species_present_counts, alpha):
    """
    Compute Hill diversity index for a given alpha using NumPy.
    
    species_present_counts: 1D array of species abundances (counts across selected plots)
    alpha: Hill number order (0=richness, 1=Shannon, 2=Simpson)
    """
    normalizer = np.sum(species_present_counts)
    if normalizer == 0:
        return 0.0
    
    relative_counts = species_present_counts / normalizer

    if alpha == 1:
        # Shannon: exp(-sum(p * log(p)))
        log_rel = np.where(relative_counts > 0, np.log(relative_counts), 0)
        temp_sum = np.sum(relative_counts * log_rel)
        block_sum = np.sum(np_power_zero0(relative_counts, 0))  # D_0 guard
        return float(np.exp(-temp_sum)) if block_sum > 0 else 0.0
    else:
        compute_alpha = alpha  # alpha != 1 here
        block_scaled = np_power_zero0(relative_counts, compute_alpha)
        block_sum = np.sum(block_scaled)
        return float(np.power(block_sum, 1.0 / (1 - alpha))) if block_sum > 0 else 0.0


def generate_grid_centers(bounds, side_length):
    minx, miny, maxx, maxy = bounds
    
    xs = np.arange(minx+side_length-1e3 + side_length/2, maxx-side_length+1e3, side_length)
    ys = np.arange(miny+side_length-1e3 + side_length/2, maxy-side_length+1e3, side_length)
    
    xv, yv = np.meshgrid(xs, ys)
    
    centers = np.column_stack([xv.ravel(), yv.ravel()])
    return centers

def compute_single_square_stats_ckdtree(
    center_coords: np.ndarray,
    half_length: float,
    kdtree: cKDTree,
    coords: np.ndarray,
    obs_areas: np.ndarray,
    species_matrix: np.ndarray,
    rng: np.random.Generator,
) -> tuple:
    """
    Compute SR, observed_area, sp_unit_area for a single square using cKDTree.
    
    Memory-efficient implementation using spatial indexing.
    
    Args:
        center_coords: Center coordinates [x, y].
        half_length: Half side length of the square.
        kdtree: Pre-built cKDTree for spatial queries.
        coords: All plot coordinates (N, 2), used for box filtering.
        obs_areas: Observed areas for all plots (N,).
        species_matrix: Presence-absence matrix (N, M), boolean.
        rng: NumPy random generator for subsampling.
        
    Returns:
        tuple[float, float, int, shapely.geometry.Polygon]:
            (observed_area, sp_unit_area, sr, geometry)
    """
    cx, cy = center_coords
    
    # Define square bounds
    minx, miny = cx - half_length, cy - half_length
    maxx, maxy = cx + half_length, cy + half_length
    
    # Find all plots within the square using cKDTree
    # To strictly comply with "query_ball_point retrieves points within a ball",
    # we query a circumscribed ball (radius = half_length * sqrt(2)) and filter.
    # This guarantees we get all points in the square, then we remove those outside.
    radius = half_length * np.sqrt(2)
    indices_in_ball = kdtree.query_ball_point(center_coords, radius)
    
    if not indices_in_ball:
        geom = box(minx, miny, maxx, maxy)
        return 0.0, (2 * half_length) ** 2, 0, 0, 0, geom
        
    # Filter points to be within the square box
    indices_in_ball = np.array(indices_in_ball)
    points_in_ball = coords[indices_in_ball]
    
    mask = (
        (points_in_ball[:, 0] >= minx) &
        (points_in_ball[:, 0] <= maxx) &
        (points_in_ball[:, 1] >= miny) &
        (points_in_ball[:, 1] <= maxy)
    )
    
    indices_in_box = indices_in_ball[mask]
    num_plots_in_box = len(indices_in_box)
    
    if num_plots_in_box == 0:
        # No plots found - return zero values
        geom = box(minx, miny, maxx, maxy)
        return 0.0, (2 * half_length) ** 2, 0, 0, 0, geom
    
    # Subsample: sample log-uniform number of plots from those in box
    # Sample between 1 and num_plots_in_box (log-uniform)
    if num_plots_in_box == 1:
        n_sample = 1
    else:
        log_n = np.log(num_plots_in_box)
        u = rng.uniform(0, log_n)
        n_sample = max(1, int(np.floor(np.exp(u))))
    
    # Random subset selection
    if n_sample >= num_plots_in_box:
        selected_indices = indices_in_box
    else:
        selected_indices = rng.choice(indices_in_box, size=n_sample, replace=False)
    
    # Compute species richness: union of species across selected plots
    # More memory efficient: iterate if matrix is large
    if species_matrix.shape[0] > 10000:
        species_counts = np.zeros(species_matrix.shape[1], dtype=np.int64)
        for idx in selected_indices:
            species_counts += species_matrix[idx]
    else:
        species_counts = np.sum(species_matrix[selected_indices], axis=0)

    # Species richness (Hill α=0): count of species with at least one occurrence
    sr = int(np.sum(species_counts > 0))

    # Hill α=1 (Shannon) and α=2 (Simpson) — only over present species
    present_mask = species_counts > 0
    present_counts = species_counts[present_mask].astype(float)

    h1 = compute_hill_diversity_np(present_counts, alpha=1)
    h2 = compute_hill_diversity_np(present_counts, alpha=2)

    # Compute observed area (sum of areas of selected plots)
    observed_area = np.sum(obs_areas[selected_indices])

    # Compute sp_unit_area (square area)
    sp_unit_area = (2.0 * half_length) ** 2
    sp_unit_area = max(sp_unit_area, observed_area)

    # Create geometry
    geom = box(minx, miny, maxx, maxy)

    return observed_area, sp_unit_area, sr, h1, h2, geom


def run_SR_compilation_ckdtree_grid(
    df: gpd.GeoDataFrame,
    unit_area: int,
    centers,
    verbose: bool = True,
    side_attach: int = 2, # gen 5x5km samples
    random_state: int = 42,
) -> gpd.GeoDataFrame:
    # Only for plotting. Uses prev. generated centers
    minx, miny, maxx, maxy = df.total_bounds
    coords = np.column_stack((df.geometry.x, df.geometry.y))
    obs_areas = df['area_m2'].values
    species_list = df.attrs['species_list']
    species_matrix = df[species_list].values

    logging.info("Building cKDTree for spatial queries...")
    kdtree = cKDTree(coords)
    
    # Initialize random generator
    rng = np.random.default_rng(random_state)
    
    half_length = side_attach * unit_area + unit_area / 2
    side_length = 2 * half_length
    n_sp_units = len(centers)
    
    # Pre-allocate result arrays
    observed_areas = np.empty(n_sp_units, dtype=np.float64)
    sp_unit_areas = np.empty(n_sp_units, dtype=np.float64)
    zoom_areas = np.empty(n_sp_units, dtype=np.float64)
    resolutions = np.empty(n_sp_units, dtype=np.float64)
    srs = np.empty(n_sp_units, dtype=np.int32)
    h1s = np.empty(n_sp_units, dtype=np.int32)
    h2s = np.empty(n_sp_units, dtype=np.int32)
    geometries = []
    
    logging.info(f"Generating {n_sp_units} spatial units...")
    for i, center_coords in enumerate(tqdm(centers)):

        obs_area, zoom_area, sr, h1, h2, geom = compute_single_square_stats_ckdtree(
            center_coords,
            half_length,
            kdtree,
            coords,
            obs_areas,
            species_matrix,
            rng,
        )

        observed_areas[i] = obs_area
        sp_unit_areas[i] = 25000**2
        zoom_areas[i] = zoom_area
        resolutions[i] = np.sqrt(zoom_area) / (25 * unit_area) #zoom_area / 25000**2
        srs[i] = sr
        h1s[i] = h1
        h2s[i] = h2
        geometries.append(geom)
    
        # Create GeoDataFrame
    gdf = gpd.GeoDataFrame(
        {
            "observed_area": sp_unit_areas, # this is done to have sampling rate == 1 for the heatmap
            "sp_unit_area": sp_unit_areas,
            "zoom_area": zoom_areas,
            "resolution": resolutions,
            "sr": srs,
            "h1": h1s,
            "h2": h2s
        },
        geometry=geometries,
    )

    initial_count = len(gdf)

    # Squares with sr == 0
    filtered_squares = gdf[gdf.sr == 0]
    filtered_count = len(filtered_squares)

    if filtered_count > 0:
        logging.info(f"Filtered out {filtered_count} spatial units with SR=0")
        # Inspect the actual values
        print("Filtered squares (SR=0):")
        print(filtered_squares[["sr", "geometry"]].head(20))  # show up to 20 for quick look

    # Keep only squares with SR > 0, TODO: allow all squares for heatmap generation
    logging.info(f"Generated {len(gdf)} spatial units with SR > 0")
    return gdf

def run_SR_compilation_ckdtree(
    df: gpd.GeoDataFrame,
    n_sp_units: int,
    unit_area: int,
    max_side_length: int,
    verbose: bool = True,
    random_state: int = 42,
) -> gpd.GeoDataFrame:
    """
    Compute species richness for random spatial units using cKDTree.
    
    Memory-efficient implementation that processes data in a streaming fashion
    without accumulating large intermediate arrays.
    
    Args:
        df: GeoDataFrame containing plot data (geometry, area_m2, species columns).
        n_sp_units: Number of spatial units to generate.
        area_range: Tuple of (min_area, max_area) for random squares.
        verbose: Whether to show a progress bar.
        random_state: Random seed.
        
    Returns:
        gpd.GeoDataFrame: Spatial units with columns observed_area, sp_unit_area,
            sr, and geometry.
    """
    # Extract arrays from DataFrame
    coords = np.column_stack((df.geometry.x, df.geometry.y))
    obs_areas = df['area_m2'].values
    species_list = df.attrs['species_list']
    species_matrix = df[species_list].values

    logging.info("Building cKDTree for spatial queries...")
    kdtree = cKDTree(coords)
    
    # Initialize random generator
    rng = np.random.default_rng(random_state)
    
    n_plots = len(coords)
    
    # Pre-allocate result arrays
    observed_areas = np.empty(n_sp_units, dtype=np.float64)
    sp_unit_areas = np.empty(n_sp_units, dtype=np.float64)
    zoom_areas = np.empty(n_sp_units, dtype=np.float64)
    resolutions = np.empty(n_sp_units, dtype=np.float64)
    srs = np.empty(n_sp_units, dtype=np.int32)
    h1s = np.empty(n_sp_units, dtype=np.int32)
    h2s = np.empty(n_sp_units, dtype=np.int32)
    geometries = []
    
    logging.info(f"Generating {n_sp_units} spatial units...")
    
    # Process each spatial unit one at a time (streaming approach)
    for i in tqdm(
        range(n_sp_units),
        desc="Compiling SR (cKDTree)",
        disable=not verbose,
        miniters=max(n_sp_units // 100, 1),
    ):
        # Sample center plot index (uniform over all plots)
        center_idx = rng.integers(0, n_plots)
        center_coords = coords[center_idx]
        
        side_attach = rng.integers(max_side_length / 2 + 1) # 0 to twelve, side lengths added to middle square
        # side_attach = 2 # for 5x5
        half_length = side_attach * unit_area + unit_area / 2
        
        # Compute stats for this spatial unit
        obs_area, zoom_area, sr, h1, h2, geom = compute_single_square_stats_ckdtree(
            center_coords,
            half_length,
            kdtree,
            coords,
            obs_areas,
            species_matrix,
            rng,
        )
        
        # Store results
        observed_areas[i] = obs_area # basically sampling rate/effort
        sp_unit_areas[i] = (max_side_length * unit_area)**2 # complete area/full zoom for all the features
        zoom_areas[i] = zoom_area # the zoomed in area
        resolutions[i] = np.sqrt(zoom_area) / (max_side_length * unit_area) # the resolution parameter for the model
        srs[i] = sr # the species richness for the given input
        h1s[i] = h1
        h2s[i] = h2
        geometries.append(geom)
    
    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame(
        {
            "observed_area": observed_areas,
            "sp_unit_area": sp_unit_areas,
            "zoom_area": zoom_areas,
            "resolution": resolutions,
            "sr": srs,
            "h1": h1s,
            "h2": h2s
        },
        geometry=geometries,
    )
    
    # Filter out any squares with sr=0
    initial_count = len(gdf)
    gdf = gdf[gdf.sr > 0].reset_index(drop=True)
    filtered_count = initial_count - len(gdf)
    
    if filtered_count > 0:
        logging.info(f"Filtered out {filtered_count} spatial units with SR=0")
    
    logging.info(f"Generated {len(gdf)} spatial units with SR > 0")
    return gdf



if __name__ == "__main__":
    eva_dataset = EVADataset()
    df = eva_dataset.load_species_matrix()
    coords = np.column_stack((df.geometry.x, df.geometry.y))
    obs_areas = df['area_m2'].values
    species_list = df.attrs['species_list']
    species_matrix = df[species_list].values

    rng = np.random.default_rng(42)
    kdtree = cKDTree(coords)
    
    test_center_idx = 0
    test_half_length = 5000.0  # 5km half-length -> 10km x 10km square
    
    # Test 1: Single square computation
    obs_area, sp_unit_area, sr, geom = compute_single_square_stats_ckdtree(
        coords[test_center_idx],
        test_half_length,
        kdtree,
        coords,
        obs_areas,
        species_matrix,
        rng,
    )
    
    # Test 2: Small-scale compilation (streaming approach)    
    n_test_sp_units = 50
    area_range = (1e4, 1e8)  # Smaller range for quick test
    unit_area = 1e3
    
    test_gdf = run_SR_compilation_ckdtree_grid(
        df=df,
        unit_area=unit_area,
        verbose=False,
        side_attach=2,
        random_state=42,
    )
    
    print(test_gdf.dtypes)
    print(test_gdf[['sp_unit_area']][:10])
    print(test_gdf[['zoom_area']][:10])