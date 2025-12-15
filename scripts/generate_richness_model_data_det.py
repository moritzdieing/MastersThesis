
import jax
import jax.numpy as jnp
import xarray as xr
import numpy as np
import math
import h5py
from joblib import Parallel, delayed


from synthetic_distribution_model.simulator import load_environmental_covariates, sample_individual_counts, compute_species_suitability

PATH_ENV_COVARIATES = "../data/CHELSA/CHELSA_EU.nc"
PATH_FINAL_DATA = "../data/final_data/"

def initialize_generation(num_species=1000, key=None, path=PATH_ENV_COVARIATES, load=False):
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

    env_array = env_covariates.to_dataarray().values.transpose(2, 1, 0)  # (x, y, vars)
    species_array = species_counts.values.transpose(2,1,0)  # (x, y, species)

    return species_array, env_array

def generate_training_data_flat(num_species=1000, key=None, path=PATH_ENV_COVARIATES, load=False, sampling_rate=1):
    species_array, env_array = initialize_generation(num_species, key, path, load)

    split_value = 144 # leads to just a few points lost (as it does not perfectly divide sides) but nec. to not run into RAM issues
    split_env_array = extract_tiles(env_array, split_value, split_value)
    split_species_array = extract_tiles(species_array, split_value, split_value)

    num_hill_values = 3
    tile_size = 32 # try 32 instead of 64. Maybe this will improve overall performance
    stride = 3
    target_granularity = 1

    # TODO: maybe here in separate folder
    full_final_path = PATH_FINAL_DATA + f'training_data_flat_hill_x{tile_size}_y{int(tile_size/target_granularity)}_sr{sampling_rate:.1f}.h5'

    create_initial_dataset(full_final_path, tile_size, [target_granularity], num_hill_values)
    augmentation = 6 if sampling_rate != 1 else 1

    for idx_out, (env_split, species_split) in enumerate(zip(split_env_array, split_species_array)):
        tiles_feat = extract_tiles(env_split, tile_size, stride)
        tiles_feat = tiles_feat.transpose(0, 3, 1, 2) # TODO: this currently makes sure that the size fits the colab model
        tiles_target = extract_tiles(species_split, tile_size, stride)
        print(tiles_target.shape)
        for aug_step in range(augmentation):
            print(f"Run ({idx_out+1}/{len(split_env_array)}); Aug. step ({aug_step+1}/{augmentation})")
            with h5py.File(full_final_path, "a") as f:
                Xdset = f['X']
                append_to_dataset(Xdset, tiles_feat)
                print(f"Appended to dataset X.")
                if sampling_rate != 1:
                    tiles_target = np.stack(
                        Parallel(n_jobs=-1, backend="threading")(
                            delayed(process_tile_sampling)(tile_target, sampling_rate)
                            for tile_target in tiles_target
                        )
                    )
                tiles_target_stacked = np.stack(Parallel(n_jobs=-1, backend="threading")(
                    delayed(process_tile_reductions)(tile_target, num_hill_values, target_granularity)
                    for tile_target in tiles_target
                ))
                print(tiles_target_stacked.shape)
                Ydset = f[f'Y_0']
                append_to_dataset(Ydset, tiles_target_stacked)
                print(f"Appended to dataset Y.")

# Wrapper for parallel call (defined for consistency, actually not needed)                
def process_tile_sampling(tile_target, sampling_rate):
    return create_partial_observation(tile_target, sampling_rate)

# Wrapper for parallel call
def process_tile_reductions(tile_target, num_hill_values, target_granularity):
    return np.stack([
        reduce_to_species_count(tile_target, target_granularity, i)
        for i in range(num_hill_values)
    ])

def generate_training_data_hierarchical(num_species=1000, key=None, path=PATH_ENV_COVARIATES, load=False):
    species_array, env_array = initialize_generation(num_species, key, path, load)

    # this extra splitting step to have less RAM usage
    split_value = 144 # leads to just a few points lost (as it does not perfectly divide sides)
    split_env_array = extract_tiles(env_array, split_value, split_value)
    split_species_array = extract_tiles(species_array, split_value, split_value)

    num_hill_values = 3
    tile_size = 64 # currently use 2**x for tile size
    stride = 3
    target_steps = [2**x for x in range(0, int(math.log2(tile_size))+1)]
    full_final_path = PATH_FINAL_DATA + 'training_data_hill_64_new.h5' # add _new just not to overwrite current one

    # creates the dataset which we now can append to
    create_initial_dataset(full_final_path, tile_size, target_steps, num_hill_values)

    for idx_out, (env_split, species_split) in enumerate(zip(split_env_array, split_species_array)):
        tiles_feat = extract_tiles(env_split, tile_size, stride)
        tiles_feat = tiles_feat.transpose(0, 3, 1, 2) # TODO: this currently makes sure that the size fits the colab model

        tiles_target = extract_tiles(species_split, tile_size, stride)

        with h5py.File(full_final_path, "a") as f:
            Xdset = f['X']
            append_to_dataset(Xdset, tiles_feat)
            print(f"Appended to dataset X (run {idx_out}).")
            for idx_in, step in enumerate(target_steps):
                print(f"Dataset Y_{idx_in} append started. (step: {step}, run: {idx_out})")
                tiles_target_stacked = np.stack([np.stack([reduce_to_species_count(tile_target, step, i) for i in range(0,num_hill_values)]) for tile_target in tiles_target])
                Ydset = f[f'Y_{idx_in}']
                append_to_dataset(Ydset, tiles_target_stacked)
                print(f"Appended to dataset Y_{idx_in} (run {idx_out}).")

def create_initial_dataset(path, tile_size, target_steps, num_hill_values):
    with h5py.File(path, 'w') as f:
        f.create_dataset(
            "X",
            shape=(0, 7, tile_size, tile_size), 
            maxshape=(None, 7, tile_size, tile_size),
            chunks=True,
            compression="gzip")
        for idx, step in enumerate(target_steps):
            f.create_dataset(
                f"Y_{idx}",
                shape=(0, num_hill_values, tile_size // step, tile_size // step),
                maxshape=(None, num_hill_values, tile_size // step, tile_size // step),
                chunks=True,
                compression="gzip")

def append_to_dataset(dataset, new_data):
    old_size = dataset.shape[0]
    new_size = old_size + new_data.shape[0]
    dataset.resize((new_size, *dataset.shape[1:]))
    dataset[old_size:new_size, :] = new_data

            
def load_training_data(path):
    # mostly here for testing purposes if storing the arrays worked
    with h5py.File(path, "r") as f:
        X = f["X"][:]
        Y_list = [f[key][:] for key in sorted(f.keys()) if key.startswith("Y_")]
    return X, Y_list

def extract_tiles(input_array, tile_size, stride):
    tiles = []
    x_len, y_len, _ = input_array.shape

    for i in range(0, x_len - tile_size + 1, stride):
        for j in range(0, y_len - tile_size + 1, stride):
            tile = input_array[i:i+tile_size,j:j+tile_size,:]
            tiles.append(tile)

    return np.stack(tiles)


def reduce_to_species_count(tile: np.array, split_side: int, hill_alpha=0):
    x_len, y_len, _ = tile.shape
    if x_len % split_side != 0 or y_len % split_side != 0:
        raise ValueError("Tile side not divisible by split.")

    reshaped = tile.reshape(
        x_len // split_side, split_side,
        y_len // split_side, split_side,
        tile.shape[-1]
    )

    return compute_hill_diversity(reshaped, hill_alpha)

def create_partial_observation(tile_target, sampling_rate):
    # safeguard but currently shouldn't even be called with sr=1
    if sampling_rate == 1:
        return tile_target
    
    x_length,y_length, _ = tile_target.shape

    totals = tile_target.sum(axis=-1)   # shape (x, y)

    # number of samples to draw per location
    n_samples = np.round(totals * sampling_rate).astype(int) # shape (x, y)

    with np.errstate(divide='ignore', invalid='ignore'):
        p = np.where(totals[..., None] > 0, tile_target / totals[..., None], 0)

    out = np.zeros_like(tile_target)

    for i in range(x_length):
        for j in range(y_length):
            if totals[i, j] > 0:
                out[i, j] = np.random.multinomial(n_samples[i, j], p[i, j])

    return out


def compute_hill_diversity(reshaped_tile, alpha):
    block_count = reshaped_tile.sum(axis=(1,3))
    normalizer = np.sum(block_count, axis=-1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_block_count = np.where(normalizer != 0, block_count / normalizer, 0)

    if np.all(relative_block_count == 0):
        return np.zeros(relative_block_count.shape[:2], dtype=float) # this create a (tile_size x tile_size) array as the relative counts also has an per species entry

    # compute block sum here to ensure consistency D_0 == 0 --> D_i == 0
    compute_alpha = alpha if alpha != 1 else 0 
    block_scaled_count = np_power_zero0(relative_block_count, compute_alpha)
    block_sum = block_scaled_count.sum(axis=-1)

    if alpha == 1:
        with np.errstate(divide='ignore', invalid='ignore'):
            log_rel_block_count = np.where(relative_block_count > 0, np.log(relative_block_count), 0)
            temp_sum = np.sum(relative_block_count * log_rel_block_count, axis=-1)
        D = np.where(block_sum > 0, np.exp(-temp_sum), 0)
    else:
        D = np.where(block_sum > 0, np.power(block_sum, (1/(1-alpha))), 0)

    return D.astype(float)

def np_power_zero0(base, exp):
    base = np.asarray(base)
    exp = np.asarray(exp)
    return np.where((base == 0) & (exp == 0), 0, np.power(base, exp))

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
    sampling_rates = [0.3,0.5,0.7,0.9]
    for sr in sampling_rates:
        generate_training_data_flat(load=True, sampling_rate=sr)
    X, Y_list = load_training_data(PATH_FINAL_DATA + 'training_data_flat_hill_x64_y32_sr0.3.h5')
    print(X.shape)
    print(Y_list[0][567,:,0,0])