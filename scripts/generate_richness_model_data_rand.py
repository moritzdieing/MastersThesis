
import jax
import jax.numpy as jnp
import xarray as xr
import h5py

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

def create_initial_dataset(path, tile_size, target_steps, max_points, flush_limit, num_hill_values=3, full_obs=False):
    num_feats = 7 if full_obs else 8 # if sampling rate added as feat. or not
    with h5py.File(path, 'w') as f:
        f.create_dataset(
            "X",
            shape=(max_points, tile_size, tile_size, num_feats), 
            chunks=(flush_limit, tile_size, tile_size, num_feats),
            compression="gzip")
        for idx, step in enumerate(target_steps):
            f.create_dataset(
                f"Y_{idx}",
                shape=(max_points, tile_size // step, tile_size // step, num_hill_values),
                chunks=(flush_limit, tile_size // step, tile_size // step, num_hill_values),
                compression="gzip")
            
def append_to_file(path, input_tiles, target_tiles, target_idx, flush_limit, write_pos):
    with h5py.File(path, "a") as f:
        Xdset = f['X']
        append_to_dataset(Xdset, input_tiles, flush_limit, write_pos)
        Ydset = f[f'Y_{target_idx}']
        return append_to_dataset(Ydset, target_tiles, flush_limit, write_pos)

def append_to_dataset(dataset, new_data, flush_limit, write_pos):
    dataset[write_pos:write_pos + flush_limit] = new_data
    write_pos += flush_limit
    return write_pos

def extract_tile(env_array, species_array, x, y, tile_size):
    input_tile = jax.lax.dynamic_slice(
        env_array,
        start_indices=(x,y,0),
        slice_sizes=(tile_size, tile_size, env_array.shape[2])
    )
    target_tile = jax.lax.dynamic_slice(
        species_array,
        start_indices=(x,y,0),
        slice_sizes=(tile_size, tile_size, species_array.shape[2])
    )
    return input_tile, target_tile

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

def reduce_to_div_index(tile: jnp.array, split_side: int, hill_alpha=0):
    x_len, y_len, _ = tile.shape
    if x_len % split_side != 0 or y_len % split_side != 0:
        raise ValueError("Tile side not divisible by split.")

    reshaped = tile.reshape(
        x_len // split_side, split_side,
        y_len // split_side, split_side,
        tile.shape[-1]
    )

    return compute_hill_diversity(reshaped, hill_alpha) 

def compute_hill_diversity(reshaped_tile, alpha):
    block_count = jnp.sum(reshaped_tile, axis=(1,3))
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

def process_single_tile(env_array, species_array, x, y, tile_size,sampling_rate, sampling_key,split_side, hill_indices):
    input_tile, target_tile = extract_tile(env_array, species_array, x, y, tile_size)
    target_tile = create_partial_observation_wrapper(target_tile, sampling_rate, sampling_key)
    div_index_target_tile = jax.vmap(reduce_to_div_index, in_axes=(None, None, 0))(target_tile, split_side, hill_indices)
    return input_tile, div_index_target_tile
                 
def generate_training_data_rand(num_species=1000, key=None, path=PATH_ENV_COVARIATES, load=False, tile_size=32, split_side=1, points_per_sr=50, max_points=1000, flush_limit=500, full_obs=False):
    hill_indices=jnp.asarray([0,1,2])
    gen_key, iteration_key = jax.random.split(key, 2)
    species_array, env_array = initialize_generation(num_species, gen_key, path, load)

    final_path = PATH_FINAL_DATA + f'training_data_rand_hill_ts{tile_size}.h5'
    create_initial_dataset(final_path, tile_size, [split_side], max_points, flush_limit, full_obs=full_obs)
    x_sample_max = species_array.shape[0] - tile_size
    y_sample_max = species_array.shape[1] - tile_size

    buffer_input_tiles = []
    buffer_target_tiles = []

    # jax optimized function call
    batched_process = jax.vmap(
        process_single_tile,
        in_axes=(None, None, 0, 0, None, None, None, None, None)
    )
    batched_process_jit = jax.jit(
        batched_process,
        static_argnames=("tile_size", "split_side")
    )

    generated_points = 0
    buffer_length = 0
    write_pos = 0
    while generated_points < max_points:
        sr_key, x_location_key, y_location_key, sampling_key, iteration_key = jax.random.split(iteration_key, 5)
        sr = jnp.array(1.0) if full_obs else jnp.round(jax.random.uniform(sr_key), 2) # round to 2 digits after decimal

        x_sample = jax.random.randint(x_location_key, shape=(points_per_sr,), minval=0, maxval=x_sample_max)
        y_sample = jax.random.randint(y_location_key, shape=(points_per_sr,), minval=0, maxval=y_sample_max)

        input_tiles, div_index_target_tiles = batched_process_jit(env_array, species_array, x_sample, y_sample, tile_size,sr, sampling_key, split_side, hill_indices)
        extra = jnp.full((*input_tiles.shape[:-1], 1), sr, dtype=float)
        input_tiles = jnp.concatenate([input_tiles, extra], axis=-1)
        div_index_target_tiles = div_index_target_tiles
        print(input_tiles.shape, div_index_target_tiles.shape)

        generated_points += points_per_sr
        buffer_length += points_per_sr
        buffer_input_tiles.append(input_tiles)
        buffer_target_tiles.append(div_index_target_tiles)

        print(generated_points)
        if buffer_length >= flush_limit:
            flush_input_tiles = jax.device_get(jnp.concatenate(buffer_input_tiles, axis=0))
            flush_target_tiles = jnp.concatenate(buffer_target_tiles, axis=0)
            flush_target_tiles = jax.device_get(jnp.transpose(flush_target_tiles, (0, 2, 3, 1)))

            write_pos = append_to_file(final_path, flush_input_tiles, flush_target_tiles, target_idx=0, write_pos=write_pos, flush_limit=flush_limit)
            buffer_input_tiles.clear()
            buffer_target_tiles.clear()
            print(f'Appended chuck to dataset file. (Current size: {generated_points})')
            buffer_length = 0

if __name__ == "__main__":
    key = jax.random.PRNGKey(4321)
    generate_training_data_rand(key=key, load=True)
