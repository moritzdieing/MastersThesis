
def get_folder_path(data_cfg, benchmark: bool):
    res_str = 'var' if data_cfg.vary_resolution else 'fix'
    obs_str = 'full' if data_cfg.full_observations else 'partial'
    return f'{obs_str}_obs_{res_str}_res'
