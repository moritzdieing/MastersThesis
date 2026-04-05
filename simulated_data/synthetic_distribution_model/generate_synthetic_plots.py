import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from simulator import *

import matplotlib.pyplot as plt

key = jax.random.PRNGKey(4321)
env_covariates = load_environmental_covariates()

num_species = 1000
key, suitability_key, count_key, plot_key = jax.random.split(key, 4)

suitability = compute_species_suitability(
    num_species,
    env_covariates,
    abundance_concentration=4.1,
    env_response_scale=4.0,
    niche_width_mean=0.2,
    niche_width_sd=1.0,
    key=suitability_key,
)

species_id = 9
species_suitability = suitability.sel(species=species_id)
x = species_suitability.coords["x"].values
y = species_suitability.coords["y"].values

fig, ax = plt.subplots()
im = ax.pcolormesh(x, y, np.asarray(species_suitability), shading="auto", cmap="viridis")
ax.set_title(f"Species {species_id} suitability")
ax.set_xlabel("longitude")
ax.set_ylabel("latitude")
fig.colorbar(im, ax=ax, label="suitability")
plt.tight_layout()

counts = sample_individual_counts(
    suitability,
    intensity_scale=35.0,
    key=count_key,
)

metadata, plot_species = generate_vegetation_plots(
    counts,
    sample_size=5000,
    bias_strength=10.0,
    plot_size=10,
    key=plot_key,
)

richness = (counts > 0).sum(dim="species")
true_abundance = counts.sum(dim="species")
observed_richness = np.array([np.asarray(s).size for s in plot_species], dtype=np.int32)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
# Left: true richness raster with observation locations
ax = axes[0]
richness.plot(ax=ax, cmap="viridis")
ax.scatter(
    metadata["longitude"].to_numpy(),
    metadata["latitude"].to_numpy(),
    s=10,
    c="red",
    alpha=0.5,
    edgecolors="none",
    label="observations",
)
ax.set_title("True local species richness with observation locations")
ax.set_xlabel("longitude")
ax.set_ylabel("latitude")
ax.legend()

# Right: observed species richness at sampled plots (scatter colored by richness)
ax2 = axes[1]
sc = ax2.scatter(
    metadata["longitude"].to_numpy(),
    metadata["latitude"].to_numpy(),
    c=observed_richness,
    cmap="plasma",
    s=20,
    alpha=0.8,
    edgecolors="none",
)
fig.colorbar(sc, ax=ax2, label="observed species richness")
ax2.set_title("Observed species richness (per plot)")
ax2.set_xlabel("longitude")
ax2.set_ylabel("latitude")

plt.tight_layout()

plt.show()