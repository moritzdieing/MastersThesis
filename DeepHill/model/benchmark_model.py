
import torch
import torch.nn as nn

class BenchmarkMLP(nn.Module):
    
    def __init__(self, input_dim=16, hidden_dim=64, outputs=3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, outputs)
        )
        
    def forward(self, x, sr, res):
        x_mean = torch.mean(x, dim=(2,3))
        x_std = torch.std(x, dim=(2,3))
        sr = sr.unsqueeze(1)
        res = res.unsqueeze(1)
        x = torch.cat([x_mean, x_std, sr, res], dim=1)
        return self.mlp(x)