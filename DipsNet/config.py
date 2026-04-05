from dataclasses import dataclass

@dataclass
class ModelConfig:
    in_channels: int = 7
    enc_hidden_dim: int = 128
    dec_hidden_dim: int = 64
    dec_blocks: int = 2
    outputs: int = 3

@dataclass
class DataConfig:
    empirical_data: bool = False
    sr_grid: bool = True
    folds: int = 6
    batch_size: int = 128
    vary_resolution: bool = True
    full_observations: bool = False 
    dataset_size: tuple = (30000, 5000)
    threshold_loading: bool = False
    sr_threshold: float = 1.0
    data_location: str = 'czech5x5'
    
@dataclass
class TrainingConfig:
    lr: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 5
    epochs: int = 75
    seed: int = 42
    benchmark: bool = False
    weibull: bool = True