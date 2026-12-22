"""Scaled dot-product attention used by the Roformer models (inference only)."""
import torch.nn.functional as F
from torch import nn


class Attend(nn.Module):
    def __init__(self, dropout=0.0, flash=True, scale=None):
        super().__init__()
        self.scale = scale

    def forward(self, q, k, v):
        if self.scale is not None:
            q = q * (self.scale * q.shape[-1] ** 0.5)
        return F.scaled_dot_product_attention(q, k, v)
