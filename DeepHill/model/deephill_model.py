import torch
import torch.nn as nn

from DeepHill.model.hill_decoder import HillDecoder
from DeepHill.model.multibranch_encoder import MultipleBranchEncoder
from DeepHill.model.performance_tuner import FiLM, CalibratedHead
    
class DeepHillModel(nn.Module):
    
    def __init__(self, in_channels=7, enc_hidden_dim=128, dec_hidden_dim=64, blocks=2, outputs=3, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_labels = outputs
        self.sampling_embed = FiLM(2, enc_hidden_dim)
        self.encoder = MultipleBranchEncoder(hidden_dim=enc_hidden_dim, num_branches=10)
        self.decoder = HillDecoder(in_features=enc_hidden_dim, hidden_dim=dec_hidden_dim, num_blocks=blocks, dropout=0.15, amplify=2)
        self.calibration = nn.ModuleList([CalibratedHead(dec_hidden_dim, 1) for _ in range(self.num_labels)])

    def forward(self, x, sampling_rate, resolution):
        x = self.encoder(x, resolution)
        # Integrate scalars
        sampling_rate = sampling_rate.unsqueeze(1)
        resolution = resolution.unsqueeze(1)
        input_film = torch.cat([sampling_rate, resolution], dim=1)
        gamma, beta = self.sampling_embed(input_film) # FiLM method
        x = gamma * x + beta
        x = self.decoder(x)

        outs = [self.calibration[i](x[:, i:i+1]) for i in range(self.num_labels)]
        y = torch.cat(outs, dim=1)
        return y