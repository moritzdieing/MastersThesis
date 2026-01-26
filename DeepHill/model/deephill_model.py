import torch
import torch.nn as nn

from DeepHill.model.hill_decoder import HillDecoder
from DeepHill.model.multibranch_encoder import MultipleBranchEncoder

class CalibratedHead(nn.Module):
    def __init__(self, hidden_dim, n_labels):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n_labels))
        self.bias = nn.Parameter(torch.zeros(n_labels))

    def forward(self, x):
        return x * self.scale + self.bias
    
class FiLM(nn.Module):
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, feat_dim * 2),
            nn.GELU(),
            nn.Linear(feat_dim * 2, feat_dim * 2)
        )

    def forward(self, cond):
        gamma, beta = self.net(cond).chunk(2, dim=-1)
        return gamma, beta
    
class DeepHillModel(nn.Module):
    
    NUM_LABELS = 3

    def __init__(self, in_channels=7, enc_hidden_dim=128, dec_hidden_dim=64, full_obs=False, blocks=2, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.full_obs = full_obs
        self.sampling_embed = FiLM(2, enc_hidden_dim)
        self.encoder = MultipleBranchEncoder(hidden_dim=enc_hidden_dim, num_branches=10)
        self.decoder = HillDecoder(in_features=enc_hidden_dim, hidden_dim=dec_hidden_dim, num_blocks=blocks, dropout=0.15, amplify=2)
        self.calibration = nn.ModuleList([CalibratedHead(dec_hidden_dim, 1) for _ in range(self.NUM_LABELS)])

    def forward(self, x, sampling_rate, resolution):
        x = self.encoder(x, resolution)
        # Integrate scalars
        if not self.full_obs:
            sampling_rate = sampling_rate.unsqueeze(1)
            resolution = resolution.unsqueeze(1)
            input_film = torch.cat([sampling_rate, resolution], dim=1)
            gamma, beta = self.sampling_embed(input_film) # FiLM method
            x = gamma * x + beta
        x = self.decoder(x)

        outs = [self.calibration[i](x[:, i:i+1]) for i in range(self.NUM_LABELS)]
        y = torch.cat(outs, dim=1)
        return y