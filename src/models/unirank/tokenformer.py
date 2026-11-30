"""TokenFormer BFTS attention and gated interaction, following UniRank (see LICENSE)."""

import torch
import torch.nn.functional as F
from torch import nn

from .layers import SwiGLU


class TokenFormerLayer(nn.Module):
    def __init__(self, dim, heads, user_fields, window, expand, dropout):
        super().__init__()
        self.heads = heads
        self.user_fields = user_fields
        self.window = window
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, expand, dropout)

    def forward(self, s, ns, mask):
        # Pack SEP2 and target immediately after each sample's real history.
        # All padding then follows the prediction position in causal attention.
        prefix = ns[:, :-2]  # user/context fields and SEP1
        x = torch.cat((prefix, s, ns[:, -2:]), dim=1)
        batch, length, dim = x.shape
        end = prefix.size(1) + mask.sum(1).long()
        rows = torch.arange(batch, device=x.device)
        x[rows, end] = ns[:, -2]
        x[rows, end + 1] = ns[:, -1]
        h = self.norm(x)

        def heads(projection):
            return projection(h).reshape(batch, length, self.heads, -1).transpose(1, 2)

        allowed = None
        if self.window is not None:
            pos = torch.arange(length, device=x.device)
            distance = pos[:, None] - pos
            allowed = (distance >= 0) & (distance < self.window)
            allowed &= (pos[:, None] < self.user_fields) | (pos >= self.user_fields)
        a = F.scaled_dot_product_attention(heads(self.q), heads(self.k), heads(self.v),
                                           attn_mask=allowed, is_causal=allowed is None)
        x = x + a.transpose(1, 2).reshape_as(x) * self.gate(h).sigmoid()
        x = x + self.ffn(self.ffn_norm(x))
        non_history = torch.cat((x[:, :prefix.size(1)], x[rows, end, None],
                                 x[rows, end + 1, None]), dim=1)
        history = x[:, prefix.size(1):prefix.size(1) + s.size(1)] * mask.unsqueeze(-1)
        return history, non_history
