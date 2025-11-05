
import jax
import jax.numpy as jnp
import xarray as xr
import numpy as np
import math
import h5py

from synthetic_distribution_model.simulator import load_environmental_covariates, sample_individual_counts, compute_species_suitability

PATH_ENV_COVARIATES = "../data/CHELSA/CHELSA_EU.nc"
PATH_FINAL_DATA = "../data/final_data/"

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
    print_dataset(env_covariates, species_counts)

    env_array = env_covariates.to_dataarray().values.transpose(2, 1, 0)  # (x, y, vars)
    species_array = species_counts.values.transpose(2,1,0)  # (x, y, species)

    tile_size = 32 # currently use 2**x for tile size
    stride = 8
    tiles_feat = extract_tiles(env_array, tile_size, stride)
    tiles_target = extract_tiles(species_array, tile_size, stride)
    target_steps = [2**x for x in range(0, int(math.log2(tile_size))+1)]

    print(tiles_feat.shape)
    tiles_feat = tiles_feat.transpose(0, 3, 1, 2)
    print(tiles_feat.shape)

    with h5py.File(PATH_FINAL_DATA + 'training_data.h5', "w") as f:
        f.create_dataset("X", data=tiles_feat, compression="gzip")
        print("Dataset X created.")
        for idx, step in enumerate(target_steps):
            print(f"Dataset Y_{idx} creation started. (step: {step})")
            tiles_target_stacked = np.stack([reduce_to_species_count(tile_target, step) for tile_target in tiles_target])
            f.create_dataset(f"Y_{idx}", data=tiles_target_stacked, compression="gzip")
            print(f"Dataset Y_{idx} created.")
            
def load_training_data(path):
    # mostly here for testing purposes if storing the arrays worked
    with h5py.File(path, "r") as f:
        X = f["X"][:]
        Y_list = [f[key][:] for key in sorted(f.keys()) if key.startswith("Y_")]
    return X, Y_list

def extract_tiles(input_array, tile_size, stride):

    tiles = []
    x_len, y_len, _ = input_array.shape
    print(input_array.shape)

    for i in range(0, x_len - tile_size + 1, stride):
        for j in range(0, y_len - tile_size + 1, stride):
            tile = input_array[i:i+tile_size,j:j+tile_size,:]
            tiles.append(tile)

    return np.stack(tiles)


def reduce_to_species_count(tile: np.array, split_side: int):
    x_len, y_len, _ = tile.shape
    if x_len % split_side != 0 or y_len % split_side != 0:
        raise ValueError("Tile side not divisible by split.")

    reshaped = tile.reshape(
        x_len // split_side, split_side,
        y_len // split_side, split_side,
        tile.shape[-1]
    )
    block_presence = (reshaped > 0).any(axis=(1, 3))
    species_grid = block_presence.sum(axis=-1).astype(int) # collapse the smaller blocks into a single int
    return species_grid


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
    print("Number of variables in dataset:", len(list(env_covariates.data_vars)))
    print(env_covariates.to_dataframe().head(3))

    print("Counts dimensions:", species_counts.dims)
    print("Counts shape:", species_counts.shape)
    print(species_counts.isel(species=slice(0, 3), y=slice(0, 3), x=slice(0, 3)))


if __name__ == "__main__":
    generate_training_data(load=True)
    X, Y_list = load_training_data(PATH_FINAL_DATA + 'training_data.h5')
    print(X.shape)
    print(Y_list[0].shape)
    for entry in Y_list:
        print(entry[0])