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
from src.models.onetrans_diagnostic import get_activation
from .layers import MultiHeadTokenMixing, PerTokenFeedForward


class HyFormerBlock(nn.Module):
    def __init__(self, dim, heads, ns_count, global_count, activation):
        super().__init__()
        self.global_count = global_count
        self.sequence = SequenceRepresentationLayer(dim, heads, activation)
        self.decode = QueryDecodingLayer(dim, heads)
        self.boost = QueryBoostingLayer(dim, global_count, ns_count)

    def forward(self, s, ns, mask):
        s = self.sequence(s, mask)
        queries = self.decode(ns[:, :self.global_count], s, mask)
        return s, self.boost(torch.cat((queries, ns[:, self.global_count:]), dim=1))


class SequenceRepresentationLayer(nn.Module):
    """
    Corresponds to Sequence Representation Encoding in the paper.
    - Only the Full Transformer Encoding of fine-grained interactions is reproduced here, that is, standard self-attention + FFN

    """
    def __init__(self, input_dim, num_heads, dnn_activations="ReLU", sequence_encoder_type="transformer"):
        super(SequenceRepresentationLayer, self).__init__()
        self.sequence_encoder_type = sequence_encoder_type
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads
        assert input_dim % num_heads == 0, "input_dim must be divisible by num_heads"

        self.norm = nn.LayerNorm(input_dim)

        if sequence_encoder_type == "transformer":
            self.q_proj = nn.Linear(input_dim, input_dim)
            self.k_proj = nn.Linear(input_dim, input_dim)
            self.v_proj = nn.Linear(input_dim, input_dim)
            self.out_proj = nn.Linear(input_dim, input_dim)
        else:
            raise ValueError("sequence_encoder_type not implemented")

        self.ffn = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            get_activation(dnn_activations),
            nn.Linear(input_dim * 2, input_dim)
        )

    def forward(self, s_tokens, mask=None):

        if mask is not None:
            s_tokens = s_tokens * mask.unsqueeze(-1).float()
        x = s_tokens

        norm_x = self.norm(x)
        B, L, D = norm_x.shape

        # Q, K, V projections -> (B, num_heads, L, head_dim)
        q = self.q_proj(norm_x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(norm_x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(norm_x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v,
            attn_mask=mask[:, None, None, :].bool() if mask is not None else None)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        attn_out = self.out_proj(attn_out)

        x = attn_out + x
        if mask is not None:
            x = x * mask.unsqueeze(-1).float()

        x = self.ffn(x) + x
        if mask is not None:
            x = x * mask.unsqueeze(-1).float()
        return x


class QueryDecodingLayer(nn.Module):
    """
    Q^(l) = CrossAttn(Q^(l-1), K^(l), V^(l))
    Pre-normalization and residual connections improve training stability.

    """
    def __init__(self, input_dim, num_heads):
        super(QueryDecodingLayer, self).__init__()
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads
        assert input_dim % num_heads == 0, "input_dim must be divisible by num_heads"

        self.norm = nn.LayerNorm(input_dim)

        self.q_proj = nn.Linear(input_dim, input_dim)
        self.k_proj = nn.Linear(input_dim, input_dim)
        self.v_proj = nn.Linear(input_dim, input_dim)
        self.out_proj = nn.Linear(input_dim, input_dim)

    def forward(self, global_tokens, s_tokens, mask=None):
        if mask is not None:
            s_tokens = s_tokens * mask.unsqueeze(-1).float()

        norm_q = self.norm(global_tokens)
        norm_kv = self.norm(s_tokens)

        B, Lq, D = norm_q.shape
        Lk = norm_kv.shape[1]

        # Q from global tokens, K/V from sequence tokens
        q = self.q_proj(norm_q).view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(norm_kv).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(norm_kv).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v,
            attn_mask=mask[:, None, None, :].bool() if mask is not None else None)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, Lq, D)
        attn_out = self.out_proj(attn_out)

        return attn_out + global_tokens


class QueryBoostingLayer(nn.Module):
    """
    Query Boosting in the paper is actually RankMixer. You can also try to use MLP-Mixer instead of MultiHeadTokenMixing.
    """
    def __init__(self, input_dim, num_global_token, num_ns_token):
        super(QueryBoostingLayer, self).__init__()
        self.num_tokens = num_global_token + num_ns_token
        self.input_dim = input_dim
        self.mixer_norm = nn.LayerNorm(input_dim)
        self.pffn_norm = nn.LayerNorm(input_dim)
        self.token_mixer = MultiHeadTokenMixing(input_dim=input_dim, num_token=num_ns_token + num_global_token)
        self.pffn = PerTokenFeedForward(input_dim=input_dim, num_token=num_ns_token + num_global_token)

    def forward(self, x: torch.Tensor):
        x = self.token_mixer(self.mixer_norm(x)) + x
        x = self.pffn(self.pffn_norm(x)) + x
        return x
