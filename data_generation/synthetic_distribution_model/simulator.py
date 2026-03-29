"""Synthetic vegetation plot simulator built on radial niche models."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt

PATH_ENV_COVARIATES = "../../data/CHELSA/CHELSA_EU.nc"


def load_environmental_covariates(path=PATH_ENV_COVARIATES) -> xr.Dataset:
    """Load the environmental covariates shipped with the repository."""

    lat_min, lat_max = 45.5, 48.0
    lon_min, lon_max = 5.8, 10.6

    with xr.open_dataset(path) as ds:
        env_covariates = ds.load()
    # Switzerland bounding box (with a small buffer)
    env_covariates = env_covariates.where(
        (env_covariates["y"] >= lat_min)
        & (env_covariates["y"] <= lat_max)
        & (env_covariates["x"] >= lon_min)
        & (env_covariates["x"] <= lon_max),
        drop=True,
    )
    return env_covariates


def _ensure_prng_key(key: Optional[jax.Array]) -> jax.Array:
    """Create a PRNG key when the caller does not provide one."""

    if key is not None:
        return key
    seed = np.random.SeedSequence().entropy % (2**31)
    return jax.random.PRNGKey(int(seed))


def compute_species_suitability(
    num_species: int,
    env_covariates: xr.Dataset,
    *,
    abundance_concentration: float = 1.0,
    env_response_scale: float = 0.5,
    niche_width_mean: float = 1.0,
    niche_width_sd: float = 0.5,
    key: Optional[jax.Array] = None,
) -> xr.DataArray:
    """Create species-level suitability fields parameterised by tail shape.

    Args:
        num_species: Number of synthetic species to simulate.
        env_covariates: Environmental rasters as an xarray dataset.
        abundance_concentration: Shape parameter for the gamma-distributed
            species baselines. Values <1.0 produce heavier-tailed species
            abundance distributions, values >1.0 flatten the tail.
        env_response_scale: Scales the magnitude of the environmental responses.
        niche_width_mean: Mean (in standardised environmental units) of the
            log-normal distribution controlling niche breadth.
        niche_width_sd: Standard deviation of the log-normal niche breadth
            distribution. ``0.0`` yields identical widths, larger values induce
            more heterogeneity across species.
        key: Optional JAX PRNG key for reproducibility.

    Returns:
        An ``xarray.DataArray`` of suitability values with dimensions
        ``("species", *spatial_dims)`` from the covariates dataset.
    """

    if num_species <= 0:
        raise ValueError("'num_species' must be strictly positive.")
    if abundance_concentration <= 0:
        raise ValueError("'abundance_concentration' must be > 0.")
    if env_response_scale <= 0:
        raise ValueError("'env_response_scale' must be > 0.")
    if niche_width_mean <= 0:
        raise ValueError("'niche_width_mean' must be > 0.")
    if niche_width_sd < 0:
        raise ValueError("'niche_width_sd' must be >= 0.")

    covariates = env_covariates.fillna(0).to_array().astype(np.float32)
    spatial_dims = covariates.dims[1:]
    if not spatial_dims:
        raise ValueError("The covariate dataset needs at least one spatial dimension.")

    stacked = covariates.stack(pixel=spatial_dims).transpose("pixel", "variable")
    features = np.asarray(stacked.data, dtype=np.float32)

    feature_mean = features.mean(axis=0, keepdims=True)
    feature_std = features.std(axis=0, keepdims=True) + 1e-6
    features = (features - feature_mean) / feature_std

    key = _ensure_prng_key(key)
    key, baseline_key, center_key, width_key = jax.random.split(key, 4)

    feature_matrix = jnp.asarray(features)
    center_indices = jax.random.choice(
        center_key,
        feature_matrix.shape[0],
        shape=(num_species,),
        replace=True,
    )
    centers = feature_matrix[center_indices]

    log_width_mean = np.log(niche_width_mean)
    widths = jnp.exp(
        jax.random.normal(width_key, (num_species,)) * niche_width_sd + log_width_mean
    )

    baselines = jax.random.gamma(baseline_key, abundance_concentration, (num_species,))
    baselines = baselines / (jnp.mean(baselines) + 1e-6)
    intercepts = jnp.log(baselines + 1e-6)

    diff = feature_matrix[None, :, :] - centers[:, None, :]
    distance_sq = jnp.sum(diff * diff, axis=-1)

    niche_response = -0.5 * distance_sq / (widths[:, None] ** 2 + 1e-6)

    logits = intercepts[:, None] + env_response_scale * niche_response
    suitability = jax.nn.sigmoid(logits)

    suitability_array = np.asarray(suitability, dtype=np.float32)
    suitability_da = xr.DataArray(
        suitability_array,
        dims=("species", "pixel"),
        coords={"species": np.arange(num_species), "pixel": stacked["pixel"]},
        name="suitability",
    )

    return suitability_da.unstack("pixel")


def sample_individual_counts(
    suitability: xr.DataArray,
    *,
    intensity_scale: float = 25.0,
    key: Optional[jax.Array] = None,
) -> xr.DataArray:
    """Generate Poisson-distributed individual counts from suitability maps."""

    if intensity_scale <= 0:
        raise ValueError("'intensity_scale' must be > 0.")
    if "species" not in suitability.dims:
        raise ValueError("Suitability array must have a 'species' dimension.")

    spatial_dims = [d for d in suitability.dims if d != "species"]
    if not spatial_dims:
        raise ValueError("Suitability array must include at least one spatial dimension.")

    stacked = suitability.stack(pixel=spatial_dims)
    rates = np.asarray(stacked.data, dtype=np.float32)
    rates = np.clip(rates, 0.0, 1.0)
    lam = jnp.asarray(rates) * float(intensity_scale)

    key = _ensure_prng_key(key)
    key, poisson_key = jax.random.split(key)
    counts = jax.random.poisson(poisson_key, lam=lam)

    counts_array = np.asarray(counts, dtype=np.int32)
    count_da = xr.DataArray(
        counts_array,
        dims=stacked.dims,
        coords=stacked.coords,
        name="count",
    )

    return count_da.unstack("pixel")


def generate_vegetation_plots(
    counts: xr.DataArray,
    sample_size: int,
    *,
    bias_strength: float = 3.0,
    bias_center: Optional[Dict[str, float]] = None,
    plot_size: int = 100,
    key: Optional[jax.Array] = None,
) -> Tuple[pd.DataFrame, List[np.ndarray]]:
    """Create spatially biased vegetation plots from count rasters.

    Args:
        counts: Discrete individual counts per species across space.
        sample_size: Number of spatial locations to sample (with replacement).
        bias_strength: Larger values concentrate samples around ``bias_center``;
            a value close to 0 approaches uniform sampling.
        bias_center: Optional mapping from spatial dimension to preferred value.
            Defaults to the mid-point of each dimension when omitted.
        plot_size: Target number of individuals sampled per plot. When the true
            abundance at a location is lower, all individuals are recorded.
        key: Optional JAX PRNG key for reproducibility.

    Returns:
        metadata: DataFrame with columns ``observation_id``, ``longitude`` and
            ``latitude`` describing the sampled pixels.
        species_at_location: List where the ``i``-th element contains a NumPy
            array of species identifiers observed in the ``i``-th plot from
            ``metadata``.
    """

    if sample_size <= 0:
        raise ValueError("'sample_size' must be strictly positive.")
    if plot_size <= 0:
        raise ValueError("'plot_size' must be strictly positive.")
    if "species" not in counts.dims:
        raise ValueError("Counts array must have a 'species' dimension.")

    spatial_dims = [d for d in counts.dims if d != "species"]
    if not spatial_dims:
        raise ValueError("Counts array must have spatial dimensions.")

    stacked = counts.stack(pixel=spatial_dims)
    num_pixels = stacked.sizes["pixel"]

    coord_arrays = []
    centers = []
    scales = []
    for dim in spatial_dims:
        if dim in counts.coords:
            values = np.asarray(counts.coords[dim].values, dtype=np.float32)
        else:
            values = np.arange(counts.sizes[dim], dtype=np.float32)
        coord_arrays.append(values)
        center = bias_center.get(dim) if bias_center else None
        centers.append(float(center) if center is not None else float(values.mean()))
        range_ = float(values.max() - values.min())
        scales.append(range_ if range_ > 0 else 1.0)

    grids = np.meshgrid(*coord_arrays, indexing="ij")
    distance_sq = np.zeros_like(grids[0], dtype=np.float32)
    for grid, center, scale in zip(grids, centers, scales):
        distance_sq += ((grid - center) / scale) ** 2

    bias_weights = np.exp(-bias_strength * distance_sq.reshape(-1))
    bias_weights = bias_weights / bias_weights.sum()

    key = _ensure_prng_key(key)
    key, pixel_key, plot_key = jax.random.split(key, 3)
    pixel_idx = jax.random.choice(
        pixel_key,
        num_pixels,
        shape=(sample_size,),
        p=jnp.asarray(bias_weights, dtype=jnp.float32),
        replace=True,
    )
    pixel_idx = np.asarray(pixel_idx, dtype=np.int64)

    selection = stacked.isel(pixel=xr.DataArray(pixel_idx, dims="observation"))
    count_values = np.asarray(selection.values, dtype=np.int32)
    pixel_index = stacked["pixel"].to_index()
    selected_index = pixel_index[pixel_idx]
    coord_frame = selected_index.to_frame(index=False).reset_index(drop=True)
    longitudes = coord_frame["x"].astype(np.float32).to_numpy()
    latitudes = coord_frame["y"].astype(np.float32).to_numpy()

    observation_ids = np.arange(sample_size, dtype=np.int32)
    metadata = pd.DataFrame(
        {
            "observation_id": observation_ids,
            "longitude": longitudes,
            "latitude": latitudes,
        }
    )

    species_labels = np.asarray(selection.coords["species"].values)
    observation_keys = jax.random.split(plot_key, sample_size)

    counts_obs = jnp.asarray(count_values.T, dtype=jnp.float32)
    totals = counts_obs.sum(axis=1)
    safe_totals = jnp.maximum(totals, 1)
    probs = counts_obs.astype(jnp.float32) / safe_totals[:, None].astype(jnp.float32)
    probs = jnp.where(totals[:, None] > 0, probs, 0.0)
    needs_sampling = totals >= plot_size

    def _sample(
        key: jax.Array,
        prob: jnp.ndarray,
        counts_row: jnp.ndarray,
        do_sample: jnp.ndarray,
    ) -> jnp.ndarray:
        return jax.lax.cond(
            do_sample,
            lambda args: jax.random.multinomial(args[0], n=plot_size, p=args[1]),
            lambda args: args[2],
            operand=(key, prob, counts_row),
        )

    sampled = jax.vmap(_sample, in_axes=(0, 0, 0, 0))(
        observation_keys, probs, counts_obs, needs_sampling
    )
    sampled_np = np.asarray(sampled, dtype=np.int32)

    species_at_location = [species_labels[row > 0] for row in sampled_np]

    return metadata, species_at_location