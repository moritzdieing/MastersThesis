import torch
import torch.nn as nn

"""
Scale Encoding. Code for RAMEN-Repository.
"""

class ScaleEncoding(nn.Module):
    def __init__(self, embed_dim: int):
        """
        Args:
            embed_dim: Dimension of the positional encoding.
        """
        super().__init__()
        assert embed_dim % 2 == 0, "Embedding dimension must be even"
        self.embed_dim = embed_dim
    
    def forward(self, scales):
        """
        Args:
            wavelengths: Tensor of spectral positions [C].
                        e.g., scales of each input channel.
        Returns:
            pos_emb: [C, embed_dim]
        """

        scales = torch.log(scales)
        pos_emb = self.get_1d_sincos_pos_embed_from_grid_torch(self.embed_dim, scales)

        return pos_emb
    
    @staticmethod
    def get_1d_sincos_pos_embed_from_grid_torch(embed_dim, pos):
        """
        embed_dim: output dimension for each position
        pos: a list of positions to be encoded: size (M,)
        out: (M, D)
        """
        assert embed_dim % 2 == 0
        omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=pos.device)
        omega /= embed_dim / 2.0
        omega = 1.0 / 10000**omega  # (D/2,)

        pos = pos.reshape(-1)  # (M,)
        out = torch.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

        emb_sin = torch.sin(out)  # (M, D/2)
        emb_cos = torch.cos(out)  # (M, D/2)

        emb = torch.cat([emb_sin, emb_cos], dim=1)  # (M, D)
        return emb