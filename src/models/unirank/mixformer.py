# =========================================================================
# Copyright (C) 2026. UniRank Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

# Adapted for xOneTrans from UniRank 90bb99a: local inputs and padding masks.
import torch
from torch import nn
import torch.nn.functional as F
from .layers import MultiHeadTokenMixing, PerTokenSwiGLU, SwiGLU


class MixFormerBlock(nn.Module):
    def __init__(self, dim, ns_count, expand, dropout):
        super().__init__()
        self.query_mixer = QueryMixer(dim, ns_count, expand, dropout)
        self.cross_attention = CrossAttention(dim, ns_count, expand, dropout)
        self.output_fusion = OutputFusion(dim, ns_count, expand, dropout)

    def forward(self, s, ns, mask):
        s, ns = self.cross_attention(s, self.query_mixer(ns), mask)
        return s, self.output_fusion(ns)


class QueryMixer(nn.Module):
    """
    Implements the paper's Query Mixer:
    P = HeadMixing(Norm(X)) + X
    q_i = PerHeadFFN(Norm(p_i)) + p_i
    """
    def __init__(self, input_dim, num_ns_token, expand=4, net_dropout=0.0):
        super(QueryMixer, self).__init__()
        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        self.head_mixing = MultiHeadTokenMixing(input_dim=input_dim, num_token=num_ns_token)
        self.per_head_ffn = PerTokenSwiGLU(input_dim=input_dim,
                                                num_token=num_ns_token,
                                                expand=expand,
                                                net_dropout=net_dropout)

    def forward(self, x):
        x = self.head_mixing(self.norm1(x)) + x
        x = self.per_head_ffn(self.norm2(x)) + x
        return x

class CrossAttention(nn.Module):
    """
    Implements the paper's Cross Attention:
    - First do per-layer FFN refinement on the sequence
    - Then each NS head performs cross attention on the sequence

    """
    def __init__(self, input_dim, num_ns_token, expand=4, net_dropout=0.0):
        super(CrossAttention, self).__init__()
        self.input_dim = input_dim
        self.num_ns_token = num_ns_token

        self.seq_norm = nn.LayerNorm(input_dim)

        self.seq_ffn = SwiGLU(
            input_dim=input_dim,
            expand=expand,
            net_dropout=net_dropout
        )

        # A set of K/V projections for each query head
        self.k_proj = nn.Linear(input_dim, input_dim * num_ns_token)
        self.v_proj = nn.Linear(input_dim, input_dim * num_ns_token)

    def forward(self, s_tokens, ns_tokens, mask=None):
        """
        s_tokens: B x T x D
        ns_tokens: B x N x D
        mask: B x T (1/True indicates valid position)
        """
        # per-layer sequence refinement
        s_tokens = self.seq_ffn(self.seq_norm(s_tokens)) + s_tokens  # B x T x D

        if mask is not None:
            s_tokens = s_tokens * mask.unsqueeze(-1).float()

        keys = self.k_proj(s_tokens).chunk(self.num_ns_token, dim=-1)
        values = self.v_proj(s_tokens).chunk(self.num_ns_token, dim=-1)
        k = torch.stack(keys, dim=1) # K/V: B x N x T x D
        v = torch.stack(values, dim=1)  # K/V: B x N x T x D
        q = ns_tokens.unsqueeze(2) # B × N x 1 x D

        # B x N x D
        attention_output = F.scaled_dot_product_attention(q, k, v,
            attn_mask=mask[:, None, None, :].bool() if mask is not None else None)
        ns_tokens = attention_output.squeeze(2) + ns_tokens
        return s_tokens, ns_tokens

class OutputFusion(nn.Module):
    """
    Implements the paper's Output Fusion:
    o_i = PerHeadFFN(Norm(z_i)) + z_i
    """
    def __init__(self, input_dim, num_ns_token, expand=4, net_dropout=0.0):
        super(OutputFusion, self).__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.per_head_ffn = PerTokenSwiGLU(input_dim=input_dim,
                                           num_token=num_ns_token,
                                           expand=expand,
                                           net_dropout=net_dropout)

    def forward(self, ns_tokens):
        ns_tokens = self.per_head_ffn(self.norm(ns_tokens)) + ns_tokens
        return ns_tokens
