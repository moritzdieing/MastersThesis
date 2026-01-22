import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """A residual fully-connected block with LayerNorm + GELU."""

    def __init__(self, dim, dropout=0.1, amplify=2):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim*amplify)
        self.fc2 = nn.Linear(dim*amplify, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # pre norm style
        residual = x
        out = self.norm(x)
        out = F.gelu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return out + residual

class HillDecoder(nn.Module):

  def __init__(self, in_features=64, hidden_dim=128, num_blocks=2, amplify=2, dropout=0.1, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.hidden_dim = hidden_dim
    self.input_layer = nn.Linear(in_features, self.hidden_dim)
    self.input_norm = nn.LayerNorm(self.hidden_dim)

    self.blocks = nn.Sequential(*[
        ResidualBlock(self.hidden_dim, dropout=dropout, amplify=amplify)
        for _ in range(num_blocks)
    ])

    # predict all three hill numbers at the same time
    self.output_layer = nn.Linear(self.hidden_dim, 3)

  def forward(self, x):
    x = self.input_norm(self.input_layer(x))
    x = F.gelu(x)
    x = self.blocks(x)

    x = self.output_layer(x)
    return x
