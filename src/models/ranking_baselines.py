"""Single-task KuaiRand adapters for UniRank backbones with a spectral intervention point."""

import torch
from torch import nn

from config.dataset import CONFIG as DATA
from src.models.onetrans_diagnostic import AutoSplitTokenizer, MLPBlock
from src.models.unirank.est import ESTBlock
from src.models.unirank.hyformer import HyFormerBlock
from src.models.unirank.layers import ChunkTokenizer, FieldWiseTokenizer
from src.models.unirank.mixformer import MixFormerBlock
from src.models.unirank.tokenformer import TokenFormerLayer


MODELS = ("hyformer", "mixformer", "est", "tokenformer")


def masked_mean(s, mask):
    return (s * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


class RankingBaseline(nn.Module):
    def __init__(self, name, vocab, cfg):
        super().__init__()
        self.name = name
        emb, dim = cfg["embedding_dim"], cfg["token_dim"]
        n, depth = cfg["num_ns_token"], cfg["num_layers"]
        heads, expand = cfg["num_heads"], cfg["expansion_factor"]
        activation, dropout = cfg["dnn_activations"], cfg["net_dropout"]
        self.item = nn.Embedding(vocab["item_id"], emb, padding_idx=0)
        self.action = nn.Embedding(vocab["action"], emb, padding_idx=0)
        self.fields = nn.ModuleDict({f: nn.Embedding(size, emb, padding_idx=0)
                                     for f, size in vocab["variable_fields"].items()})
        self.target_fields = [f for f in self.fields if f in DATA["target_item_fields"]]
        self.user_fields = [f for f in self.fields if f not in self.target_fields]
        field_count = len(self.fields) + 1
        self.sequence_proj = (nn.Linear(2 * emb, dim) if 2 * emb != dim else nn.Identity())
        readout_dim = dim
        if name == "hyformer":
            self.global_count = n
            self.tokenizer = ChunkTokenizer(field_count * emb, dim, n)
            self.queries = AutoSplitTokenizer(field_count * emb + dim, dim, self.global_count)
            self.context_tokens = n + self.global_count
            blocks = [HyFormerBlock(dim, heads, n, self.global_count, activation)
                      for _ in range(depth)]
        elif name == "mixformer":
            self.tokenizer = ChunkTokenizer(field_count * emb, dim, n)
            self.context_tokens = n
            blocks = [MixFormerBlock(dim, n, expand, dropout) for _ in range(depth)]
        elif name == "est":
            self.tokenizer = FieldWiseTokenizer(emb, dim, field_count)
            self.context_tokens = field_count
            blocks = [ESTBlock(dim, heads, field_count, activation, expand) for _ in range(depth)]
            readout_dim = (field_count + 1) * dim
        elif name == "tokenformer":
            self.context_tokens = len(self.user_fields) + 3
            self.tokenizer = FieldWiseTokenizer(emb, dim, len(self.user_fields))
            self.sequence_proj = MLPBlock(2 * emb, [dim], "SiLU", layer_norm=True)
            self.target_proj = MLPBlock((1 + len(self.target_fields)) * emb, [dim],
                                        "SiLU", layer_norm=True)
            self.separators = nn.Parameter(torch.empty(2, dim))
            nn.init.xavier_uniform_(self.separators)
            windows = ([None] * max(1, depth - 2) + [32, 16])[:depth]
            blocks = [TokenFormerLayer(dim, heads, len(self.user_fields), w, expand, dropout)
                      for w in windows]
        else:
            raise ValueError(f"unknown baseline {name}")
        self.blocks = nn.ModuleList(blocks)
        self.tower = MLPBlock(readout_dim, cfg["tower_hidden_units"], activation,
                              output_dim=1, dropout_rates=dropout)

    def spectral_trainable_modules(self):
        return self.blocks[-1], self.tower

    def param_groups(self, dense_lr, sparse_lr):
        embeddings = list(self.fields.parameters()) + list(self.item.parameters()) + list(self.action.parameters())
        ids = {id(p) for p in embeddings}
        return [{"params": embeddings, "lr": sparse_lr},
                {"params": [p for p in self.parameters() if id(p) not in ids], "lr": dense_lr}]

    def encode_prefix(self, batch, field_mask=None):
        mask = batch["hist_mask"].float()
        s = self.sequence_proj(torch.cat((self.item(batch["hist_item"]),
                                          self.action(batch["hist_action"])), dim=-1))
        s = s * mask.unsqueeze(-1)
        fields = {f: table(batch[f]) for f, table in self.fields.items()}
        target = self.item(batch["item_id"])
        if field_mask is not None:
            fields = {f: v * field_mask[i] for i, (f, v) in enumerate(fields.items())}
            target = target * field_mask[-1]
        if self.name == "tokenformer":
            user = self.tokenizer(torch.stack([fields[f] for f in self.user_fields], 1))
            target = self.target_proj(torch.cat([target] + [fields[f] for f in self.target_fields], -1))
            sep = self.separators.expand(s.size(0), -1, -1)
            ns = torch.cat((user, sep, target.unsqueeze(1)), dim=1)
        else:
            features = torch.stack([*fields.values(), target], dim=1)
            ns = self.tokenizer(features)
            if self.name == "hyformer":
                g = self.queries(torch.cat((features.flatten(1), masked_mean(s, mask)), dim=1))
                ns = torch.cat((g, ns), dim=1)
        for block in self.blocks[:-1]:
            s, ns = block(s, ns, mask)
        return s, ns, mask

    def final_layer(self, s, ns, mask, layer_idx=None):
        s, ns = self.blocks[-1](s, ns, mask)
        if self.name == "est":
            readout = torch.cat((ns.flatten(1), masked_mean(s, mask)), dim=1)
        elif self.name == "tokenformer":
            readout = ns[:, -1]
        elif self.name == "hyformer":
            readout = ns[:, :self.global_count].mean(1)
        else:
            readout = ns.mean(1)
        logit = self.tower(readout).squeeze(-1)
        return {"logit": logit, "pred": logit.sigmoid(), "hist_mask": mask, "s_final": s}

    def forward(self, batch, gate_override=None):
        return self.final_layer(*self.encode_prefix(batch))
