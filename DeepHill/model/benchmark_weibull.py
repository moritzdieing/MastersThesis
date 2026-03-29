
import torch
import torch.nn as nn
import torch.nn.functional as F

class BenchmarkWeibull(nn.Module):
    
    def __init__(self, input_dim=15, hidden_dim=64, outputs=3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, outputs*4)
        )
        
    def forward(self, x, sr, res):
        x_mean = torch.mean(x, dim=(2,3))
        x_std = torch.std(x, dim=(2,3))
        sr = sr.unsqueeze(1)
        res = res.unsqueeze(1)
        x = torch.cat([x_mean, x_std, res], dim=1)
        x = self.mlp(x)
        outs = []
        for i in range(3):
            x_i = x[:, i*4:(i+1)*4]
            b, c, d, e = self._extract_b_c_d_e(x_i)
            y_hat = self._weibull_4p(sr, b, c, d, e)
            outs.append(y_hat)
        y = torch.cat(outs, dim=1)
        return y

    def _weibull_4p(self, x, b, c, d, e):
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