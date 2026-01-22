<<<<<<< HEAD:scripts/generate_richness_model_data.py

import jax
import jax.numpy as jnp
import xarray as xr
import h5py
import numpy as np
import itertools
import matplotlib.pyplot as plt

from synthetic_distribution_model.simulator import load_environmental_covariates, sample_individual_counts, compute_species_suitability

PATH_ENV_COVARIATES = "../data/CHELSA/CHELSA_EU.nc"
PATH_FINAL_DATA = "../data/final_data/"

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

    env_array = jnp.asarray(env_covariates.to_dataarray().transpose("x", "y", "variable").data)
    species_array = jnp.asarray(species_counts.transpose("x", "y", "species").data)

    return species_array, env_array

def create_initial_dataset(path, tile_size, target_sizes, max_points, flush_limit, num_hill_values=3):
    with h5py.File(path, 'w') as f:
        f.create_dataset(
            "X",
            shape=(max_points, tile_size, tile_size, 7), 
            chunks=(flush_limit, tile_size, tile_size, 7),
            compression="gzip")
        # hill values +1 as we store sampling rate for generation with target. 4th values per sample is sampling rate
        f.create_dataset(
            f"Y",
            shape=(max_points, len(target_sizes), num_hill_values+1),
            chunks=(flush_limit, len(target_sizes), num_hill_values+1),
            compression="gzip")
            
def append_to_file(path, input_tiles, target_tiles, flush_limit, write_pos):
    with h5py.File(path, "a") as f:
        Xdset = f['X']
        append_to_dataset(Xdset, input_tiles, flush_limit, write_pos)
        Ydset = f['Y']
        return append_to_dataset(Ydset, target_tiles, flush_limit, write_pos)

def append_to_dataset(dataset, new_data, flush_limit, write_pos):
    dataset[write_pos:write_pos + flush_limit] = new_data
    write_pos += flush_limit
    return write_pos

def extract_tile(input_array, point, tile_size):
    tile = jax.lax.dynamic_slice(
        input_array,
        start_indices=(point[0],point[1],0),
        slice_sizes=(tile_size, tile_size, input_array.shape[2])
    )
    return tile

def create_partial_observation_wrapper(target_tile, sampling_rate, sampling_key):
    def full_tile(_):
        return target_tile.astype(jnp.float32)

    def sampled_tile(_):
        # replace with your actual sampling function
        return create_partial_observation(target_tile, sampling_rate, sampling_key)

    # Only the relevant branch executes
    return jax.lax.cond(sampling_rate > 0.999, full_tile, sampled_tile, operand=None)

def create_partial_observation(target_tile, sampling_rate, sampling_key):
    x_length, y_length, k = target_tile.shape
    totals = jnp.sum(target_tile, axis=-1, keepdims=True)   # shape (x, y, 1)

    # number of samples to draw per location
    n_samples = jnp.round(totals * sampling_rate).astype(jnp.int32) # shape (x, y, 1)
    n_samples_flat = jnp.reshape(n_samples, -1) # shape (x*y)
    p = jnp.where(totals > 0, target_tile / totals, 0.0)
    p_flat = p.reshape(x_length*y_length, k)

    per_cell_keys = jax.random.split(sampling_key, x_length * y_length)

    # replace the double loop with vmap. Also flatten to have single instead of two vmaps.
    samples_flat = jax.vmap(jax.random.multinomial, in_axes=(0,0,0)) (per_cell_keys, n_samples_flat, p_flat)
    samples = samples_flat.reshape(x_length, y_length, k)

    return jnp.where(totals > 0, samples, 0)

def reduce_to_div_index(tile: jnp.array, target_size: int, hill_alpha=0):
    start = (tile.shape[0] - target_size) // 2

    tile = jax.lax.dynamic_slice(
        tile,
        start_indices=(start, start, 0),
        slice_sizes=(target_size, target_size, tile.shape[2]),
    )
    return compute_hill_diversity(tile, hill_alpha) 

def compute_hill_diversity(reshaped_tile, alpha):
    block_count = jnp.sum(reshaped_tile, axis=(0,1))
    normalizer = jnp.sum(block_count, axis=-1, keepdims=True)
    relative_block_count = jnp.where(normalizer != 0, block_count / normalizer, 0)

    # compute block sum here to ensure consistency D_0 == 0 --> D_i == 0
    compute_alpha = jnp.where(alpha != 1, alpha, 0)
    block_scaled_count = jnp_power_zero0(relative_block_count, compute_alpha)
    block_sum = jnp.sum(block_scaled_count, axis=-1)

    # inner def. of functions as we need to use jax.lax.cond bc. alpha is element from jax array
    def alpha_eq_one():
        log_rel_block_count = jnp.where(relative_block_count > 0, jnp.log(relative_block_count), 0)
        temp_sum = jnp.sum(relative_block_count * log_rel_block_count, axis=-1)
        return jnp.where(block_sum > 0, jnp.exp(-temp_sum), 0)
    
    def alpha_ne_one():
        return jnp.where(block_sum > 0, jnp.power(block_sum, (1/(1-alpha))), 0)

    return jax.lax.cond(alpha == 1, lambda _: alpha_eq_one(), lambda _: alpha_ne_one(), operand=None)

def jnp_power_zero0(base, exp):
    base = jnp.asarray(base)
    exp = jnp.asarray(exp)
    return jnp.where((base == 0) & (exp == 0), 0, jnp.power(base, exp))

"""
Block is [block_start,block_end), and the whole input is [0,max_val) along this axis.
"""
def sample_outblock_locations(key, shape, max_val, block_start, block_end, tile_size):
    # Have indices here to make sure that there is no overlap with the block
    forbidden_size = block_end - (block_start - tile_size) - 1
    new_max = max_val - forbidden_size - tile_size + 1

    r = jax.random.randint(key, shape=shape, minval=0, maxval=new_max)
    return jnp.where(r > block_start - tile_size, r + forbidden_size, r)

def sample_inblock_locations(key, shape, max_val, block_start, block_end, tile_size):
    return jax.random.randint(key, shape=shape, minval=block_start, maxval=block_end-tile_size)

def process_target_tile(species_array, point, tile_size,sampling_rate, sampling_key):
    target_tile = extract_tile(species_array, point, tile_size)
    target_tile = create_partial_observation_wrapper(target_tile, sampling_rate, sampling_key)
    return target_tile

def generate_training_data_rand(iteration_key, species_array, env_array, final_path, location_indices, tile_size=32, target_sizes=[32], points_per_sr=100, max_points=50000, flush_limit=1000, full_obs=False):
    hill_indices=jnp.asarray([0,1,2])

    buffer_input_tiles = []
    buffer_target_tiles = []

    # jax optimized function call
    batched_process_target = jax.vmap(
        process_target_tile,
        in_axes=(None, 0, None, None, None)
    )
    batched_process_target_jit = jax.jit(
        batched_process_target,
        static_argnames=("tile_size")
    )

    # jit for different sizes: compute div index
    batch_div_index_jit = jax.jit(jax.vmap(
        jax.vmap(reduce_to_div_index, in_axes=(None, None, 0)),
        in_axes=(0, None, None)
    ), static_argnames=("target_size"))

    # jit call for input tile
    batch_process_input_jit = jax.jit(jax.vmap(
        extract_tile,
        (None, 0, None)
    ), static_argnames=('tile_size'))

    generated_points = 0
    buffer_length = 0
    write_pos = 0
    while generated_points < max_points:
        sr_key, location_key, sampling_key, iteration_key = jax.random.split(iteration_key, 4)
        sr = jnp.array(1.0) if full_obs else jnp.round(jax.random.uniform(sr_key), 2) # round to 2 digits after decimal
        points = location_indices[jax.random.randint(location_key, (points_per_sr,), 0, len(location_indices))]

        input_tiles = batch_process_input_jit(env_array, points, tile_size)
        target_tiles = batched_process_target_jit(species_array, points, tile_size, sr, sampling_key)
        target_tile_dimension = [
            batch_div_index_jit(target_tiles, target_size, hill_indices)
            for target_size in target_sizes
        ]

        # stack along different zoom, then transpose s.t. (batch, zoom, div_indices)
        div_index_target_tiles = jnp.stack(target_tile_dimension).squeeze().transpose(1,0,2)

        # add sampling rate to input
        extra = jnp.full((*div_index_target_tiles.shape[:-1], 1), sr, dtype=float)
        div_index_target_tiles = jnp.concatenate([div_index_target_tiles, extra], axis=-1)

        generated_points += points_per_sr
        buffer_length += points_per_sr
        buffer_input_tiles.append(input_tiles)
        buffer_target_tiles.append(div_index_target_tiles)

        print(generated_points)
        if buffer_length >= flush_limit:
            flush_input_tiles = np.concatenate(buffer_input_tiles, axis=0)
            flush_target_tiles = np.concatenate(buffer_target_tiles, axis=0)

            write_pos = append_to_file(final_path, flush_input_tiles, flush_target_tiles, write_pos=write_pos, flush_limit=flush_limit)
            buffer_input_tiles.clear()
            buffer_target_tiles.clear()
            print(f'Appended chuck to dataset file. (Current size: {generated_points})')
            buffer_length = 0

def assign_checkerboard_folds_array(shape, folds=5, block_size=(3, 3)):
    n_rows, n_cols = shape
    bh, bw = block_size

    rows, cols = np.meshgrid(np.arange(n_rows),np.arange(n_cols),indexing="ij")

    grid_y = rows // bh
    grid_x = cols // bw

    fold_map = (grid_x + grid_y) % folds
    return fold_map

def compute_mask(test_mask, window_size):
    forbidden_test = np.zeros_like(test_mask, dtype=bool)
    w = window_size - 1

    test_indices = np.column_stack(np.where(test_mask))
    for r, c in test_indices:
        r0 = max(0, r-w)
        c0 = max(0, c-w)
        forbidden_test[r0:r+1, c0:c+1] = True

    x, y = test_mask.shape
    forbidden_edge = np.ones_like(test_mask, dtype=bool)
    forbidden_edge[x-w:, :] = False
    forbidden_edge[:, y-w:] = False

    return np.where(forbidden_edge, ~forbidden_test, forbidden_edge)

if __name__ == "__main__":
    key = jax.random.PRNGKey(4321)

    #### INPUT PARAMETERS ####
    tile_size = 25
    target_sizes = list(range(1,tile_size,2)) + [tile_size]
    num_species=1000
    full_obs = False

    path=PATH_ENV_COVARIATES
    load = True
    flush_limit = 2500
    #### ---------------- ####

    gen_key, iteration_key = jax.random.split(key, 2)
    species_array, env_array = initialize_generation(num_species, gen_key, path, load)
    x_sample_max = species_array.shape[0]
    y_sample_max = species_array.shape[1]

    cross_val = True
    if cross_val:
        n_folds = 6
        checkerboard = assign_checkerboard_folds_array((x_sample_max, y_sample_max), n_folds, block_size=(x_sample_max / 6, y_sample_max / 4))
        training_points = 30000
        test_points = 5000
        for i in range(n_folds):
            base_path = PATH_FINAL_DATA + f'/cross_val/fold_{i}/'
            masked_checker = checkerboard == i
            # training
            path = base_path + f'checker_training_data_rand_flat_hill_ts{tile_size}'
            path = path + '.h5' if not full_obs else path + '_full_obs.h5'
            train_mask = compute_mask(masked_checker, window_size=tile_size)
            train_indices = np.column_stack(np.where(train_mask))
            create_initial_dataset(path, tile_size, target_sizes, training_points, flush_limit)
            generate_training_data_rand(iteration_key,
                                species_array, env_array,
                                final_path=path, 
                                location_indices=train_indices,
                                tile_size=tile_size, target_sizes=target_sizes, max_points=training_points, flush_limit=flush_limit, full_obs=full_obs)
            # testing
            path = base_path + f'checker_test_data_rand_flat_hill_ts{tile_size}'
            path = path + '.h5' if not full_obs else path + '_full_obs.h5'
            test_mask = compute_mask(~masked_checker, window_size=tile_size)
            test_indices = np.column_stack(np.where(test_mask))
            create_initial_dataset(path, tile_size, target_sizes, test_points, flush_limit)
            generate_training_data_rand(iteration_key,
                                species_array, env_array,
                                final_path=path, 
                                location_indices=test_indices,
                                tile_size=tile_size, target_sizes=target_sizes, max_points=test_points, flush_limit=flush_limit, full_obs=full_obs)
    else:
        max_points = 50000
        final_path = PATH_FINAL_DATA + f'TEST_training_data_rand_flat_hill_ts{tile_size}'
        final_path = final_path + '.h5' if not full_obs else final_path + '_full_obs.h5'
        create_initial_dataset(final_path, tile_size, target_sizes, max_points, flush_limit)
        generate_training_data_rand(iteration_key,
                                    species_array, env_array,
                                    final_path=final_path, 
                                    sampling_function=sample_inblock_locations, block_x=(0,x_sample_max), block_y=(0,y_sample_max), x_sample_max=x_sample_max, y_sample_max=y_sample_max,
                                    tile_size=tile_size, target_sizes=target_sizes, max_points=max_points, flush_limit=flush_limit, full_obs=full_obs)
=======

import jax
import jax.numpy as jnp
import xarray as xr
import h5py
import numpy as np
import itertools
import matplotlib.pyplot as plt

from synthetic_distribution_model.simulator import load_environmental_covariates, sample_individual_counts, compute_species_suitability

PATH_ENV_COVARIATES = "../data/CHELSA/CHELSA_EU.nc"
PATH_FINAL_DATA = "../data/final_data/"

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

def initialize_generation(num_species=1000, key=None, path=PATH_ENV_COVARIATES, load=False):
    if load:
        with xr.open_dataset("../data/intermediate_data/CHELSA_Switzerland.nc", engine="h5netcdf") as ds:
            env_covariates = ds.load()
        species_counts = xr.open_dataarray("../data/intermediate_data/species_counts.nc", engine="h5netcdf")
    else:
        env_covariates = load_environmental_covariates(path)
        if not key:
            key = jax.random.PRNGKey(4321)

        species_counts = simulate_species_richness(
            num_species=num_species, 
            env_covariates=env_covariates, 
            key=key
        )

    env_array = jnp.asarray(env_covariates.to_dataarray().transpose("x", "y", "variable").data)
    species_array = jnp.asarray(species_counts.transpose("x", "y", "species").data)

    return species_array, env_array

def create_initial_dataset(path, tile_size, target_sizes, max_points, flush_limit, num_hill_values=3):
    with h5py.File(path, 'w') as f:
        f.create_dataset(
            "X",
            shape=(max_points, tile_size, tile_size, 7), 
            chunks=(flush_limit, tile_size, tile_size, 7),
            compression="gzip")
        # hill values +1 as we store sampling rate for generation with target. 4th values per sample is sampling rate
        f.create_dataset(
            f"Y",
            shape=(max_points, len(target_sizes), num_hill_values+1),
            chunks=(flush_limit, len(target_sizes), num_hill_values+1),
            compression="gzip")
            
def append_to_file(path, input_tiles, target_tiles, flush_limit, write_pos):
    with h5py.File(path, "a") as f:
        Xdset = f['X']
        append_to_dataset(Xdset, input_tiles, flush_limit, write_pos)
        Ydset = f['Y']
        return append_to_dataset(Ydset, target_tiles, flush_limit, write_pos)

def append_to_dataset(dataset, new_data, flush_limit, write_pos):
    dataset[write_pos:write_pos + flush_limit] = new_data
    write_pos += flush_limit
    return write_pos

def extract_tile(input_array, point, tile_size):
    tile = jax.lax.dynamic_slice(
        input_array,
        start_indices=(point[0],point[1],0),
        slice_sizes=(tile_size, tile_size, input_array.shape[2])
    )
    return tile

def create_partial_observation_wrapper(target_tile, sampling_rate, sampling_key):
    def full_tile(_):
        return target_tile.astype(jnp.float32)

    def sampled_tile(_):
        # replace with your actual sampling function
        return create_partial_observation(target_tile, sampling_rate, sampling_key)

    # Only the relevant branch executes
    return jax.lax.cond(sampling_rate > 0.999, full_tile, sampled_tile, operand=None)

def create_partial_observation(target_tile, sampling_rate, sampling_key):
    x_length, y_length, k = target_tile.shape
    totals = jnp.sum(target_tile, axis=-1, keepdims=True)   # shape (x, y, 1)

    # number of samples to draw per location
    n_samples = jnp.round(totals * sampling_rate).astype(jnp.int32) # shape (x, y, 1)
    n_samples_flat = jnp.reshape(n_samples, -1) # shape (x*y)
    p = jnp.where(totals > 0, target_tile / totals, 0.0)
    p_flat = p.reshape(x_length*y_length, k)

    per_cell_keys = jax.random.split(sampling_key, x_length * y_length)

    # replace the double loop with vmap. Also flatten to have single instead of two vmaps.
    samples_flat = jax.vmap(jax.random.multinomial, in_axes=(0,0,0)) (per_cell_keys, n_samples_flat, p_flat)
    samples = samples_flat.reshape(x_length, y_length, k)

    return jnp.where(totals > 0, samples, 0)

def reduce_to_div_index(tile: jnp.array, target_size: int, hill_alpha=0):
    start = (tile.shape[0] - target_size) // 2

    tile = jax.lax.dynamic_slice(
        tile,
        start_indices=(start, start, 0),
        slice_sizes=(target_size, target_size, tile.shape[2]),
    )
    return compute_hill_diversity(tile, hill_alpha) 

def compute_hill_diversity(reshaped_tile, alpha):
    block_count = jnp.sum(reshaped_tile, axis=(0,1))
    normalizer = jnp.sum(block_count, axis=-1, keepdims=True)
    relative_block_count = jnp.where(normalizer != 0, block_count / normalizer, 0)

    # compute block sum here to ensure consistency D_0 == 0 --> D_i == 0
    compute_alpha = jnp.where(alpha != 1, alpha, 0)
    block_scaled_count = jnp_power_zero0(relative_block_count, compute_alpha)
    block_sum = jnp.sum(block_scaled_count, axis=-1)

    # inner def. of functions as we need to use jax.lax.cond bc. alpha is element from jax array
    def alpha_eq_one():
        log_rel_block_count = jnp.where(relative_block_count > 0, jnp.log(relative_block_count), 0)
        temp_sum = jnp.sum(relative_block_count * log_rel_block_count, axis=-1)
        return jnp.where(block_sum > 0, jnp.exp(-temp_sum), 0)
    
    def alpha_ne_one():
        return jnp.where(block_sum > 0, jnp.power(block_sum, (1/(1-alpha))), 0)

    return jax.lax.cond(alpha == 1, lambda _: alpha_eq_one(), lambda _: alpha_ne_one(), operand=None)

def jnp_power_zero0(base, exp):
    base = jnp.asarray(base)
    exp = jnp.asarray(exp)
    return jnp.where((base == 0) & (exp == 0), 0, jnp.power(base, exp))

"""
Block is [block_start,block_end), and the whole input is [0,max_val) along this axis.
"""
def sample_outblock_locations(key, shape, max_val, block_start, block_end, tile_size):
    # Have indices here to make sure that there is no overlap with the block
    forbidden_size = block_end - (block_start - tile_size) - 1
    new_max = max_val - forbidden_size - tile_size + 1

    r = jax.random.randint(key, shape=shape, minval=0, maxval=new_max)
    return jnp.where(r > block_start - tile_size, r + forbidden_size, r)

def sample_inblock_locations(key, shape, max_val, block_start, block_end, tile_size):
    return jax.random.randint(key, shape=shape, minval=block_start, maxval=block_end-tile_size)

def process_target_tile(species_array, point, tile_size,sampling_rate, sampling_key):
    target_tile = extract_tile(species_array, point, tile_size)
    target_tile = create_partial_observation_wrapper(target_tile, sampling_rate, sampling_key)
    return target_tile

def generate_training_data_rand(iteration_key, species_array, env_array, final_path, location_indices, tile_size=32, target_sizes=[32], points_per_sr=100, max_points=50000, flush_limit=1000, full_obs=False):
    hill_indices=jnp.asarray([0,1,2])

    buffer_input_tiles = []
    buffer_target_tiles = []

    # jax optimized function call
    batched_process_target = jax.vmap(
        process_target_tile,
        in_axes=(None, 0, None, None, None)
    )
    batched_process_target_jit = jax.jit(
        batched_process_target,
        static_argnames=("tile_size")
    )

    # jit for different sizes: compute div index
    batch_div_index_jit = jax.jit(jax.vmap(
        jax.vmap(reduce_to_div_index, in_axes=(None, None, 0)),
        in_axes=(0, None, None)
    ), static_argnames=("target_size"))

    # jit call for input tile
    batch_process_input_jit = jax.jit(jax.vmap(
        extract_tile,
        (None, 0, None)
    ), static_argnames=('tile_size'))

    generated_points = 0
    buffer_length = 0
    write_pos = 0
    while generated_points < max_points:
        sr_key, location_key, sampling_key, iteration_key = jax.random.split(iteration_key, 4)
        sr = jnp.array(1.0) if full_obs else jnp.round(jax.random.uniform(sr_key), 2) # round to 2 digits after decimal
        points = location_indices[jax.random.randint(location_key, (points_per_sr,), 0, len(location_indices))]

        input_tiles = batch_process_input_jit(env_array, points, tile_size)
        target_tiles = batched_process_target_jit(species_array, points, tile_size, sr, sampling_key)
        target_tile_dimension = [
            batch_div_index_jit(target_tiles, target_size, hill_indices)
            for target_size in target_sizes
        ]

        # stack along different zoom, then transpose s.t. (batch, zoom, div_indices)
        div_index_target_tiles = jnp.stack(target_tile_dimension).squeeze().transpose(1,0,2)

        # add sampling rate to input
        extra = jnp.full((*div_index_target_tiles.shape[:-1], 1), sr, dtype=float)
        div_index_target_tiles = jnp.concatenate([div_index_target_tiles, extra], axis=-1)

        generated_points += points_per_sr
        buffer_length += points_per_sr
        buffer_input_tiles.append(input_tiles)
        buffer_target_tiles.append(div_index_target_tiles)

        print(generated_points)
        if buffer_length >= flush_limit:
            flush_input_tiles = np.concatenate(buffer_input_tiles, axis=0)
            flush_target_tiles = np.concatenate(buffer_target_tiles, axis=0)

            write_pos = append_to_file(final_path, flush_input_tiles, flush_target_tiles, write_pos=write_pos, flush_limit=flush_limit)
            buffer_input_tiles.clear()
            buffer_target_tiles.clear()
            print(f'Appended chuck to dataset file. (Current size: {generated_points})')
            buffer_length = 0

def assign_checkerboard_folds_array(shape, folds=5, block_size=(3, 3)):
    n_rows, n_cols = shape
    bh, bw = block_size

    rows, cols = np.meshgrid(np.arange(n_rows),np.arange(n_cols),indexing="ij")

    grid_y = rows // bh
    grid_x = cols // bw

    fold_map = (grid_x + grid_y) % folds
    return fold_map

def compute_mask(test_mask, window_size):
    forbidden_test = np.zeros_like(test_mask, dtype=bool)
    w = window_size - 1

    test_indices = np.column_stack(np.where(test_mask))
    for r, c in test_indices:
        r0 = max(0, r-w)
        c0 = max(0, c-w)
        forbidden_test[r0:r+1, c0:c+1] = True

    x, y = test_mask.shape
    forbidden_edge = np.ones_like(test_mask, dtype=bool)
    forbidden_edge[x-w:, :] = False
    forbidden_edge[:, y-w:] = False

    return np.where(forbidden_edge, ~forbidden_test, forbidden_edge)

if __name__ == "__main__":
    key = jax.random.PRNGKey(4321)

    #### INPUT PARAMETERS ####
    tile_size = 25
    target_sizes = list(range(1,tile_size,2)) + [tile_size]
    num_species=1000
    full_obs = False

    path=PATH_ENV_COVARIATES
    load = True
    flush_limit = 2500
    #### ---------------- ####

    gen_key, iteration_key = jax.random.split(key, 2)
    species_array, env_array = initialize_generation(num_species, gen_key, path, load)
    x_sample_max = species_array.shape[0]
    y_sample_max = species_array.shape[1]

    cross_val = True
    if cross_val:
        n_folds = 6
        checkerboard = assign_checkerboard_folds_array((x_sample_max, y_sample_max), n_folds, block_size=(x_sample_max / 6, y_sample_max / 4))
        training_points = 30000
        test_points = 5000
        for i in range(n_folds):
            base_path = PATH_FINAL_DATA + f'/cross_val/fold_{i}/'
            masked_checker = checkerboard == i
            # training
            path = base_path + f'checker_training_data_rand_flat_hill_ts{tile_size}'
            path = path + '.h5' if not full_obs else path + '_full_obs.h5'
            train_mask = compute_mask(masked_checker, window_size=tile_size)
            train_indices = np.column_stack(np.where(train_mask))
            create_initial_dataset(path, tile_size, target_sizes, training_points, flush_limit)
            generate_training_data_rand(iteration_key,
                                species_array, env_array,
                                final_path=path, 
                                location_indices=train_indices,
                                tile_size=tile_size, target_sizes=target_sizes, max_points=training_points, flush_limit=flush_limit, full_obs=full_obs)
            # testing
            path = base_path + f'checker_test_data_rand_flat_hill_ts{tile_size}'
            path = path + '.h5' if not full_obs else path + '_full_obs.h5'
            test_mask = compute_mask(~masked_checker, window_size=tile_size)
            test_indices = np.column_stack(np.where(test_mask))
            create_initial_dataset(path, tile_size, target_sizes, test_points, flush_limit)
            generate_training_data_rand(iteration_key,
                                species_array, env_array,
                                final_path=path, 
                                location_indices=test_indices,
                                tile_size=tile_size, target_sizes=target_sizes, max_points=test_points, flush_limit=flush_limit, full_obs=full_obs)
    else:
        max_points = 50000
        final_path = PATH_FINAL_DATA + f'TEST_training_data_rand_flat_hill_ts{tile_size}'
        final_path = final_path + '.h5' if not full_obs else final_path + '_full_obs.h5'
        create_initial_dataset(final_path, tile_size, target_sizes, max_points, flush_limit)
        generate_training_data_rand(iteration_key,
                                    species_array, env_array,
                                    final_path=final_path, 
                                    sampling_function=sample_inblock_locations, block_x=(0,x_sample_max), block_y=(0,y_sample_max), x_sample_max=x_sample_max, y_sample_max=y_sample_max,
                                    tile_size=tile_size, target_sizes=target_sizes, max_points=max_points, flush_limit=flush_limit, full_obs=full_obs)
>>>>>>> 5d18abd (Sync):scripts/generate_richness_model_data_rand.py
