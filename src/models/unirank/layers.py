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
import math
import torch
from torch import nn
import torch.nn.functional as F
from src.models.onetrans_diagnostic import MLPBlock

class MultiHeadTokenMixing(nn.Module):
    def __init__(self, input_dim, num_token):
        super(MultiHeadTokenMixing, self).__init__()
        self.num_token = num_token # = num_heads
        self.input_dim = input_dim
        self.pad_dim = (-input_dim) % num_token
        self.padded_input_dim = input_dim + self.pad_dim
        self.head_dim = self.padded_input_dim // num_token
        valid_mask = torch.arange(self.padded_input_dim) < input_dim
        valid_mask = valid_mask.expand(num_token, -1)
        valid_mask = valid_mask.reshape(
            num_token, num_token, self.head_dim
        ).transpose(0, 1).reshape(-1)
        self.register_buffer(
            "valid_index",
            valid_mask.nonzero(as_tuple=False).flatten(),
            persistent=False,
        )

    def forward(self, x):  # x: [B, T, D]
        if self.pad_dim:
            x = F.pad(x, (0, self.pad_dim))
        heads = torch.tensor_split(x, self.num_token, dim=-1)
        mixed = torch.stack(heads, dim=1).flatten(start_dim=2)
        mixed = mixed.flatten(start_dim=1).index_select(1, self.valid_index)
        return mixed.reshape(x.size(0), self.num_token, self.input_dim)

class PerTokenFeedForward(nn.Module):
    def __init__(self,
                 input_dim,
                 num_token,
                 expand=2,
                 net_dropout=0.0):
        super(PerTokenFeedForward, self).__init__()
        self.input_dim = input_dim
        self.num_token = num_token
        self.hidden_dim = expand * input_dim
        self.W1 = nn.Parameter(torch.empty(self.num_token, self.input_dim, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(self.num_token, self.hidden_dim))
        self.W2 = nn.Parameter(torch.empty(self.num_token, self.hidden_dim, self.input_dim))
        self.b2 = nn.Parameter(torch.zeros(self.num_token, self.input_dim))
        self.act = nn.GELU()
        self.dropout = nn.Dropout(net_dropout) if net_dropout and net_dropout > 0 else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)

    def forward(self, x: torch.Tensor):  # x: [B, T, D]
        h = torch.einsum("btd,tdk->btk", x, self.W1) + self.b1
        h = self.act(h)
        h = self.dropout(h)
        y = torch.einsum("btk,tkd->btd", h, self.W2) + self.b2
        return y

class PerTokenSwiGLU(nn.Module):
    def __init__(self,
                 input_dim,
                 num_token,
                 expand=2,
                 net_dropout=0.0):
        super(PerTokenSwiGLU, self).__init__()
        self.input_dim = input_dim
        self.num_token = num_token
        self.hidden_dim = expand * input_dim
        self.W1 = nn.Parameter(torch.empty(self.num_token, self.input_dim, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(self.num_token, self.hidden_dim))
        self.W2 = nn.Parameter(torch.empty(self.num_token, self.input_dim, self.hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(self.num_token, self.hidden_dim))
        self.W3 = nn.Parameter(torch.empty(self.num_token, self.hidden_dim, self.input_dim))
        self.act = nn.GELU()
        self.dropout = nn.Dropout(net_dropout) if net_dropout and net_dropout > 0 else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)
        nn.init.xavier_uniform_(self.W3)
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)

    def forward(self, x: torch.Tensor):  # x: [B, T, D]
        h1 = torch.einsum("btd,tdk->btk", x, self.W1) + self.b1
        h1 = self.act(h1)
        h1 = self.dropout(h1)
        h2 = torch.einsum("btd,tdk->btk", x, self.W2) + self.b2
        y = torch.einsum("btk,tkd->btd", h1 * h2, self.W3)
        return y

class SwiGLU(nn.Module):
    def __init__(self, input_dim, expand=4, net_dropout=0.0):
        super(SwiGLU, self).__init__()
        hidden_dim = int(input_dim * expand)
        self.W1 = nn.Linear(input_dim, hidden_dim)
        self.W2 = nn.Linear(input_dim, hidden_dim)
        self.W3 = nn.Linear(hidden_dim, input_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(net_dropout) if net_dropout and net_dropout > 0 else nn.Identity()

    def forward(self, x): # x: [B, T, D]
        y = self.act(self.W1(x)) * self.W2(x)
        y = self.dropout(y)
        y = self.W3(y)
        return y


class FieldWiseTokenizer(nn.Module):
    def __init__(self, input_dim, token_dim, num_tokens, activation="SiLU",
                 layer_norm=True):
        super(FieldWiseTokenizer, self).__init__()
        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive.")
        self.input_dim = input_dim
        self.num_tokens = num_tokens
        self.token_mlps = nn.ModuleList([
            MLPBlock(
                input_dim=input_dim,
                hidden_units=[token_dim],
                hidden_activations=activation,
                layer_norm=layer_norm,
            )
            for _ in range(num_tokens)
        ])

    def forward(self, token_inputs):
        if token_inputs.dim() != 3:
            raise ValueError(
                "FieldWiseTokenizer expects a 3D tensor, got shape {}.".format(
                    tuple(token_inputs.shape)
                )
            )
        if token_inputs.size(1) != self.num_tokens or token_inputs.size(2) != self.input_dim:
            raise ValueError(
                "FieldWiseTokenizer expects shape [B, {}, {}], got {}.".format(
                    self.num_tokens, self.input_dim, tuple(token_inputs.shape)
                )
            )
        return torch.stack([
            mlp(token_inputs[:, i, :])
            for i, mlp in enumerate(self.token_mlps)
        ], dim=1)

class ChunkTokenizer(nn.Module):
    def __init__(self, input_dim, token_dim, num_tokens, activation="SiLU",
                 layer_norm=True):
        super(ChunkTokenizer, self).__init__()
        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive.")
        self.input_dim = input_dim
        self.num_tokens = num_tokens
        self.chunk_dim = int(math.ceil(float(input_dim) / float(num_tokens)))
        self.padded_input_dim = self.chunk_dim * num_tokens
        self.pad_dim = self.padded_input_dim - input_dim
        self.token_mlps = nn.ModuleList([
            MLPBlock(
                input_dim=self.chunk_dim,
                hidden_units=[token_dim],
                hidden_activations=activation,
                layer_norm=layer_norm,
            )
            for _ in range(num_tokens)
        ])

    def forward(self, feature_embeddings):
        if feature_embeddings.dim() > 2:
            feature_embeddings = torch.flatten(feature_embeddings, start_dim=1)
        if feature_embeddings.size(-1) != self.input_dim:
            raise ValueError(
                "ChunkTokenizer expects input_dim={}, got {}.".format(
                    self.input_dim, feature_embeddings.size(-1)
                )
            )
        if self.pad_dim > 0:
            feature_embeddings = F.pad(feature_embeddings, (0, self.pad_dim))
        chunks = feature_embeddings.view(-1, self.num_tokens, self.chunk_dim)
        return torch.stack([
            mlp(chunks[:, i, :])
            for i, mlp in enumerate(self.token_mlps)
        ], dim=1)
