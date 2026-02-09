import torch
import torch.nn as nn
import torch.nn.functional as F

from DeepHill.model.hill_decoder import HillDecoder
from DeepHill.model.multibranch_encoder import MultipleBranchEncoder
from DeepHill.model.performance_tuner import FiLM, CalibratedHead

class DeepHillWeibullModel(nn.Module):

    def __init__(self, in_channels=7, enc_hidden_dim=128, dec_hidden_dim=64, blocks=2, outputs=3, evaluate=False, shift_scale=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_labels = outputs
        self.evaluate = evaluate
        self.shift_scale = shift_scale
        self.sampling_embed = FiLM(1, enc_hidden_dim)
        self.encoder = MultipleBranchEncoder(hidden_dim=enc_hidden_dim, num_branches=10)
        self.decoder = HillDecoder(in_features=enc_hidden_dim, hidden_dim=dec_hidden_dim, num_blocks=blocks, dropout=0.15, amplify=2)
        self.calibration = nn.ModuleList([CalibratedHead(dec_hidden_dim, 4) for _ in range(self.num_labels)])

    def forward(self, x, sampling_rate, resolution):
        x = self.encoder(x, resolution)
        # Integrate scalars
        resolution = resolution.unsqueeze(1)
        gamma, beta = self.sampling_embed(resolution) # FiLM method
        x = gamma * x + beta
        x = self.decoder(x)

        if self.shift_scale:
            eps = 1e-6
            sampling_rate = -torch.log1p(-sampling_rate + eps)
        outs = []
        for idx in range(self.num_labels):
            b, c, d, e = self._extract_b_c_d_e(self.calibration[idx](x[:, idx:idx+1]))
            if self.evaluate:
                outs.append(c) # asymptotic performance (sr towards inf)
            else:
                x = self._weibull_4p(sampling_rate.unsqueeze(1), b, c, d, e)
                outs.append(x)
        y = torch.cat(outs, dim=1)
        return y
    
    def _weibull_4p(self, x, b, c, d, e):
        """
        4-parameter Weibull function: f(x) = c + (d - c) * exp(-exp(b * (ln(x) - ln(e))))
        """
        log_x = torch.log(torch.clamp(x, min=1e-8))
        log_e = torch.log(torch.clamp(e, min=1e-8))
        # Clamp the inner exponential to prevent overflow
        inner_exp = torch.clamp(b * (log_x - log_e), min=-50, max=50)
        outer_exp = torch.clamp(-torch.exp(inner_exp), min=-50, max=0)
        return c + (d - c) * torch.exp(outer_exp)
    
    def _extract_b_c_d_e(self, x):
        # Extract and constrain parameters
        b = x[:, 0:1]
        c = x[:, 1:2]
        d = c - F.softplus(x[:, 2:3])  # Ensure d < c
        e = F.softplus(x[:, 3:4])      # Ensure e > 0
        return b, c, d, e