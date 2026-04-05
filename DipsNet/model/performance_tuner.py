import torch
import torch.nn as nn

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