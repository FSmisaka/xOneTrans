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


class ESTBlock(nn.Module):
    def __init__(self, dim, heads, ns_count, activation, expand):
        super().__init__()
        self.attention_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.attention = LightweightCrossAttention(dim, heads, ns_count)
        self.ffn = MixedFFN(dim, ns_count, activation, expand)

    def forward(self, s, ns, mask):
        ns = ns + self.attention(self.attention_norm(s), self.attention_norm(ns), mask)
        ds, dns = self.ffn(self.ffn_norm(s), self.ffn_norm(ns), mask)
        return (s + ds) * mask.unsqueeze(-1), ns + dns


class LightweightCrossAttention(nn.Module):
    def __init__(self, input_dim, num_heads, num_ns_token):
        super(LightweightCrossAttention, self).__init__()
        assert input_dim % num_heads == 0, \
            "attention_dim={} is not divisible by num_heads={}".format(input_dim, num_heads)
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.num_ns_token = num_ns_token
        self.head_dim = input_dim // num_heads

        # shared projections for S-tokens
        self.W_k_s = nn.Linear(input_dim, input_dim, bias=False)
        self.W_v_s = nn.Linear(input_dim, input_dim, bias=False)

        # token-specific projections for NS-tokens
        # shape: [num_ns_token, input_dim, input_dim]
        self.W_q_ns = nn.Parameter(torch.empty(num_ns_token, input_dim, input_dim))
        self.W_o = nn.Parameter(torch.empty(num_ns_token, input_dim, input_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_q_ns)
        nn.init.xavier_uniform_(self.W_o)

    def forward(self, s_tokens, ns_tokens, mask=None):
        """
        s_tokens:  B x Ls x D
        ns_tokens: B x Lns x D
        mask:      B x Ls, 1 for valid positions
        """
        B, Ls, D = s_tokens.shape
        _, Lns, _ = ns_tokens.shape

        if mask is not None:
            s_tokens = s_tokens * mask.unsqueeze(-1).float()

        # shared KV for S-tokens
        k_s = self.W_k_s(s_tokens)  # B x Ls x D
        v_s = self.W_v_s(s_tokens)  # B x Ls x D

        # token-specific QKV for NS-tokens using einsum
        # ns_tokens: B x Lns x D
        # output:    B x Lns x D
        q_ns = torch.einsum("bld,ldh->blh", ns_tokens, self.W_q_ns)

        # split heads
        q = q_ns.view(B, Lns, self.num_heads, self.head_dim).transpose(1, 2)  # B x H x Lns x h
        k = k_s.view(B, Ls, self.num_heads, self.head_dim).transpose(1, 2) # B x H x Ls x h
        v = v_s.view(B, Ls, self.num_heads, self.head_dim).transpose(1, 2) # B x H x Ls x h

        # unified causal attention
        output = F.scaled_dot_product_attention(q, k, v,
            attn_mask=mask[:, None, None, :].bool() if mask is not None else None)  # B x H x Lns x h

        # concat heads
        output = output.transpose(1, 2).contiguous().view(B, Lns, D)
        output = torch.einsum("bld,ldh->blh", output, self.W_o)

        return output


class MixedFFN(nn.Module):
    def __init__(self, input_dim, num_ns_token, dnn_activations, expansion_factor=4):
        super(MixedFFN, self).__init__()
        hidden_dim = input_dim * expansion_factor
        self.num_ns_token = num_ns_token
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.activation = get_activation(dnn_activations)

        # shared FFN for S-tokens
        self.ffn_s = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            get_activation(dnn_activations),
            nn.Linear(hidden_dim, input_dim)
        )

        # token-specific FFN for NS-tokens using einsum-style parameters
        self.W1_ns = nn.Parameter(torch.empty(num_ns_token, input_dim, hidden_dim))
        self.b1_ns = nn.Parameter(torch.zeros(num_ns_token, hidden_dim))
        self.W2_ns = nn.Parameter(torch.empty(num_ns_token, hidden_dim, input_dim))
        self.b2_ns = nn.Parameter(torch.zeros(num_ns_token, input_dim))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W1_ns)
        nn.init.xavier_uniform_(self.W2_ns)
        nn.init.zeros_(self.b1_ns)
        nn.init.zeros_(self.b2_ns)

    def forward(self, s_tokens, ns_tokens, mask=None):
        """
        s_tokens:  B x Ls x D
        ns_tokens: B x Lns x D
        """
        # shared FFN for S-tokens
        s_out = self.ffn_s(s_tokens)

        # token-specific FFN for NS-tokens
        ns_hidden = torch.einsum("bld,ldh->blh", ns_tokens, self.W1_ns) + self.b1_ns.unsqueeze(0)
        ns_hidden = self.activation(ns_hidden)
        ns_out = torch.einsum("blh,lhd->bld", ns_hidden, self.W2_ns) + self.b2_ns.unsqueeze(0)

        if mask is not None:
            s_out = s_out * mask.unsqueeze(-1).float()

        return s_out, ns_out
