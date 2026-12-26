"""Decoder-only Transformer. Input and output embeddings are independent."""

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Config:
    vocab: int
    context: int = 96
    width: int = 64
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1


GPT_124M = Config(vocab=50257, context=1024, width=768, heads=12, layers=12)


class CausalAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.width % cfg.heads:
            raise ValueError("width must be divisible by heads")
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.projection = nn.Linear(cfg.width, cfg.width)
        self.dropout = nn.Dropout(cfg.dropout)
        future = torch.ones(cfg.context, cfg.context, dtype=torch.bool).triu(1)
        self.register_buffer("future", future, persistent=False)

    def forward(self, x):
        batch, length, width = x.shape
        depth = width // self.heads
        packed = self.qkv(x).reshape(batch, length, 3, self.heads, depth)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(depth)
        scores = scores.masked_fill(self.future[:length, :length], -torch.inf)
        weights = self.dropout(scores.softmax(dim=-1))
        merged = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        return self.projection(merged)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.attention = nn.Sequential(
            nn.LayerNorm(d), CausalAttention(cfg), nn.Dropout(cfg.dropout)
        )
        self.mlp = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4 * d),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * d, d),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        x = x + self.attention(x)
        return x + self.mlp(x)


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tokens = nn.Embedding(cfg.vocab, cfg.width)
        self.positions = nn.Embedding(cfg.context, cfg.width)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*(Block(cfg) for _ in range(cfg.layers)))
        self.norm = nn.LayerNorm(cfg.width)
        self.readout = nn.Linear(cfg.width, cfg.vocab, bias=False)

    def forward(self, ids):
        length = ids.size(1)
        if not 1 <= length <= self.cfg.context:
            raise ValueError(f"Expected 1 to {self.cfg.context} tokens")
        positions = torch.arange(length, device=ids.device)
        x = self.dropout(self.tokens(ids) + self.positions(positions))
        return self.readout(self.norm(self.blocks(x)))

    @torch.inference_mode()
    def generate(self, ids, count, temperature=0.7, top_k=10):
        if temperature < 0 or top_k < 1 or count < 0:
            raise ValueError("Invalid generation settings")
        self.eval()
        for _ in range(count):
            logits = self(ids[:, -self.cfg.context:])[:, -1]
            if temperature == 0:
                token = logits.argmax(dim=-1, keepdim=True)
            else:
                values, indices = logits.topk(min(top_k, self.cfg.vocab))
                probs = (values / temperature).softmax(dim=-1)
                token = indices.gather(1, torch.multinomial(probs, 1))
            ids = torch.cat((ids, token), dim=1)
        return ids
