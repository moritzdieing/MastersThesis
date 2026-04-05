import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class BranchWeightComputer(nn.Module):

    def __init__(self, embed_dim, num_branches):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, num_branches),
        )
        self.temperature = nn.Parameter(torch.tensor(0.7))

    def forward(self, x):
        return (self.mlp(x) / self.temperature.clamp(min=1e-3)).softmax(dim=-1).unsqueeze(-1)

class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv(x)
        return x

class EncoderBranch(nn.Module):
    def __init__(self, in_channels=7, base_channels=16, input_size=25):
        super().__init__()

        self.encoders = nn.ModuleList()

        size = input_size
        channels = in_channels
        out_channels = base_channels

        while size > 3:
            self.encoders.append(EncoderBlock(channels, out_channels))
            channels = out_channels
            out_channels = out_channels*2
            size = math.ceil(size / 2)

        self.bottleneck = nn.Conv2d(channels, channels, kernel_size=size)

    def forward(self, x):
        for enc in self.encoders:
            x = enc(x)

        x = self.bottleneck(x)
        return x.squeeze(-1).squeeze(-1)

    class MultipleBranchEncoder(nn.Module):

    def __init__(self, hidden_dim, num_branches, input_size=25, base_channels=None):
        super().__init__()
        if base_channels is None:
            base_channels = int(hidden_dim/8)
        self.encoder_branches = nn.ModuleList(
            [EncoderBranch(base_channels=base_channels, input_size=input_size) for _ in range(num_branches)]
        )
        embed_dim = 16
        self.scale_emb = nn.Linear(1, embed_dim) # simple scale encoding
        self.weight_comp = BranchWeightComputer(embed_dim=embed_dim, num_branches=num_branches)

    def forward(self, x, resolution):
        branches = []
        for branch in self.encoder_branches:
            encoding = branch(x)
            branches.append(encoding)

        stacked = torch.stack(branches, dim=1) # (batch, branches, c)

        stacked = F.layer_norm(stacked, stacked.shape[-1:])
        scale_embedding = self.scale_emb(resolution.unsqueeze(-1))
        weights = self.weight_comp(scale_embedding)
        return (stacked * weights).sum(dim=1)