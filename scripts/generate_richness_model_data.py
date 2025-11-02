
import jax
import jax.numpy as jnp
import xarray as xr
import numpy as np

from synthetic_distribution_model.simulator import load_environmental_covariates, sample_individual_counts, compute_species_suitability

PATH_ENV_COVARIATES = "../data/CHELSA/CHELSA_EU.nc"

def generate_training_data(num_species=1000, key=None, path=PATH_ENV_COVARIATES, load=False):
    if load:
        with xr.open_dataset("../data/intermediate_data/CHELSA_Switzerland.nc") as ds:
            env_covariates = ds.load()
        species_counts = xr.open_dataarray("../data/intermediate_data/species_counts.nc")
    else:
        env_covariates = load_environmental_covariates(path)
        if not key:
            key = jax.random.PRNGKey(4321)

        species_counts = simulate_species_richness(
            num_species=num_species, 
            env_covariates=env_covariates, 
            key=key
        )

    # Activate to print first elements of datasets
    # print_dataset(env_covariates, species_counts)

    tile_pairs = extract_tiles(env_covariates, species_counts, 16, 4)
    print(len(tile_pairs))

    print(tile_pairs[0][1].shape)
    print(count_unique_species(tile_pairs[0][1]))
    print(reduce_to_species_count(tile_pairs[0][1], 8))
    print(reduce_to_species_count(tile_pairs[0][1], 4))
    print(reduce_to_species_count(tile_pairs[0][1], 2))




def extract_tiles(env_covariates, species_counts, tile_size, stride):
    tiles = []
    x_len = len(env_covariates.x.values)
    y_len = len(env_covariates.y.values)

    assert x_len == len(species_counts.x.values) and y_len == len(species_counts.y.values)
    for i in range(0, x_len - tile_size + 1, stride):
        for j in range(0, y_len - tile_size + 1, stride):
            tile_feat = env_covariates.isel(
                x=slice(i, i + tile_size),
                y=slice(j, j + tile_size)
            ).to_dataarray().values.transpose(1,2,0)
            tile_target = species_counts.isel(
                x=slice(i, i + tile_size),
                y=slice(j, j + tile_size)
            )
            tiles.append((tile_feat, tile_target))
    return tiles


def reduce_to_species_count(tile: xr.DataArray, split_side: int):
    if len(tile.x.values) % split_side != 0:
        raise Exception("Tile side not divisible by split.")

    x_len = len(tile.x.values)
    y_len = len(tile.y.values)

    new_length = int(x_len / split_side)
    species_grid = np.zeros((new_length, new_length))

    for i in range(0, x_len - split_side + 1, split_side):
        for j in range(0, y_len - split_side + 1, split_side):
            i_new = int(i / split_side)
            j_new = int(j / split_side)
            species = count_unique_species(
                tile.isel(
                    x=slice(i, i+split_side),
                    y=slice(j, j+split_side)
                )
            )
            species_grid[i_new, j_new] = species
    return species_grid

def count_unique_species(num_species_slice: xr.DataArray) -> int:
    
    # first check which species is present, then reduce coords, then sum up all presents ones
    return (num_species_slice > 0).any(dim=("x", "y")).sum().item()


def simulate_species_richness(num_species, env_covariates, key) -> xr.DataArray:
    key, suitability_key, count_key = jax.random.split(key, 3)

    suitability = compute_species_suitability(
        num_species,
        env_covariates,
        abundance_concentration=4.1,
        env_response_scale=4.0,
        niche_width_mean=0.2,
        niche_width_sd=1.0,
        key=suitability_key,
    )

    counts = sample_individual_counts(
        suitability,
        intensity_scale=35.0,
        key=count_key,
    )

    return counts


def print_dataset(env_covariates, species_counts):
    print("Variables in dataset:", list(env_covariates.data_vars)[:3])
    print(env_covariates.to_dataframe().head(3))

    print("Counts dimensions:", species_counts.dims)
    print("Counts shape:", species_counts.shape)
    print(species_counts.isel(species=slice(0, 3), y=slice(0, 3), x=slice(0, 3)))


if __name__ == "__main__":
    generate_training_data(load=True)