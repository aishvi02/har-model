"""
CrossHAR model architecture, ported from the official repo
(https://github.com/kingdomrush2/CrossHAR) and adapted for this project:
  - feature_num fixed at 6 (3-axis accel + 3-axis gyro)
  - seq_len fixed at 120 (6 seconds @ 20 Hz, matching the paper's window)
  - a single end-to-end ClassifierHead replaces the original's separate
    embedding.py -> classifier.py disk round-trip (same encoder representation,
    just fine-tuned directly instead of via a cached embedding file).

Kept faithful to the original: BERT-style factorized-embedding transformer
encoder, masked-reconstruction pretraining head, and the NT-Xent contrastive
head (Seq_Transformer) used for the "TC" (time-contrastive) pretraining signal.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


@dataclass
class ModelConfig:
    feature_num: int = 6
    hidden: int = 72
    hidden_ff: int = 144
    n_layers: int = 4
    n_heads: int = 4
    seq_len: int = 120
    emb_norm: bool = True


def split_last(x, shape):
    shape = list(shape)
    assert shape.count(-1) <= 1
    if -1 in shape:
        shape[shape.index(-1)] = x.size(-1) // -np.prod(shape)
    return x.view(*x.size()[:-1], *shape)


def merge_last(x, n_dims):
    s = x.size()
    assert 1 < n_dims < len(s)
    return x.view(*s[:-n_dims], -1)


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class LayerNorm(nn.Module):
    def __init__(self, cfg, variance_epsilon=1e-12):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(cfg.hidden))
        self.beta = nn.Parameter(torch.zeros(cfg.hidden))
        self.variance_epsilon = variance_epsilon

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.gamma * x + self.beta


class Embeddings(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.lin = nn.Linear(cfg.feature_num, cfg.hidden)
        self.pos_embed = nn.Embedding(cfg.seq_len, cfg.hidden)
        self.norm = LayerNorm(cfg)
        self.emb_norm = cfg.emb_norm

    def forward(self, x):
        seq_len = x.size(1)
        pos = torch.arange(seq_len, dtype=torch.long, device=x.device)
        pos = pos.unsqueeze(0).expand(x.size(0), seq_len)
        e = self.lin(x)
        if self.emb_norm:
            e = self.norm(e)
        e = e + self.pos_embed(pos)
        return self.norm(e)


class MultiHeadedSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.proj_q = nn.Linear(cfg.hidden, cfg.hidden)
        self.proj_k = nn.Linear(cfg.hidden, cfg.hidden)
        self.proj_v = nn.Linear(cfg.hidden, cfg.hidden)
        self.n_heads = cfg.n_heads

    def forward(self, x):
        q, k, v = self.proj_q(x), self.proj_k(x), self.proj_v(x)
        q, k, v = (split_last(t, (self.n_heads, -1)).transpose(1, 2) for t in [q, k, v])
        scores = q @ k.transpose(-2, -1) / np.sqrt(k.size(-1))
        scores = F.softmax(scores, dim=-1)
        h = (scores @ v).transpose(1, 2).contiguous()
        return merge_last(h, 2)


class PositionWiseFeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden, cfg.hidden_ff)
        self.fc2 = nn.Linear(cfg.hidden_ff, cfg.hidden)

    def forward(self, x):
        return self.fc2(gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = MultiHeadedSelfAttention(cfg)
        self.proj = nn.Linear(cfg.hidden, cfg.hidden)
        self.norm1 = LayerNorm(cfg)
        self.pwff = PositionWiseFeedForward(cfg)
        self.norm2 = LayerNorm(cfg)

    def forward(self, h):
        h = self.norm1(h + self.proj(self.attn(h)))
        h = self.norm2(h + self.pwff(h))
        return h


class Transformer(nn.Module):
    """Encoder. Unlike the original repo (which shares one block's weights
    across all n_layers iterations), each layer here has its own parameters
    -- more capacity for the larger, more diverse 6-dataset corpus."""
    def __init__(self, cfg):
        super().__init__()
        self.embed = Embeddings(cfg)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])

    def forward(self, x):
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        return h


class MaskedModel4Pretrain(nn.Module):
    def __init__(self, cfg, output_embed=False):
        super().__init__()
        self.transformer = Transformer(cfg)
        self.linear = nn.Linear(cfg.hidden, cfg.hidden)
        self.activ = gelu
        self.norm = LayerNorm(cfg)
        self.decoder = nn.Linear(cfg.hidden, cfg.feature_num)
        self.output_embed = output_embed

    def forward(self, input_seqs, masked_pos=None):
        h = self.transformer(input_seqs)
        representation = h
        if self.output_embed:
            return h
        if masked_pos is not None:
            masked_pos = masked_pos[:, :, None].expand(-1, -1, h.size(-1))
            h = torch.gather(h, 1, masked_pos)
        h = self.activ(self.linear(h))
        h = self.norm(h)
        logits_lm = self.decoder(h)
        return representation, logits_lm


# ---- Time-contrastive head (NT-Xent), ported from Contrastive.py ----------
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.):
        super().__init__()
        self.heads = heads
        self.scale = dim ** -0.5
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        attn = dots.softmax(dim=-1)
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class SeqTransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_dim, dropout):
        super().__init__()
        self.attn = Residual(PreNorm(dim, Attention(dim, heads=heads, dropout=dropout)))
        self.ff = Residual(PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)))

    def forward(self, x):
        return self.ff(self.attn(x))


class SeqTransformer(nn.Module):
    def __init__(self, *, patch_size, dim, depth, heads, mlp_dim, dropout=0.1):
        super().__init__()
        self.patch_to_embedding = nn.Linear(patch_size, dim)
        self.c_token = nn.Parameter(torch.randn(1, 1, dim))
        self.layers = nn.ModuleList([SeqTransformerBlock(dim, heads, mlp_dim, dropout) for _ in range(depth)])

    def forward(self, forward_seq):
        x = self.patch_to_embedding(forward_seq)
        b = x.shape[0]
        c_tokens = repeat(self.c_token, '() n d -> b n d', b=b)
        x = torch.cat((c_tokens, x), dim=1)
        for layer in self.layers:
            x = layer(x)
        return x[:, 0]


class Contrastive(nn.Module):
    """Projects the masked-model's per-timestep representation to a single
    contrastive embedding used for the NT-Xent time-contrastive loss."""
    def __init__(self, hidden=72, seq_hidden=100):
        super().__init__()
        self.projection_head = nn.Sequential(
            nn.Linear(seq_hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, hidden // 4),
        )
        self.seq_transformer = SeqTransformer(patch_size=hidden, dim=seq_hidden, depth=1, heads=4, mlp_dim=64)

    def forward(self, representation):
        c_t = self.seq_transformer(representation)
        return self.projection_head(c_t)


# ---- Fine-tuning classifier head -------------------------------------------
class ClassifierHead(nn.Module):
    """Mean-pools the encoder's per-timestep representation and classifies.
    Trained end-to-end on top of (optionally frozen) MaskedModel4Pretrain."""
    def __init__(self, hidden, num_classes, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, representation):
        pooled = representation.mean(dim=1)
        return self.fc(self.dropout(pooled))


class CrossHARClassifier(nn.Module):
    def __init__(self, model_cfg, num_classes, freeze_encoder=False):
        super().__init__()
        self.encoder = MaskedModel4Pretrain(model_cfg, output_embed=True)
        self.head = ClassifierHead(model_cfg.hidden, num_classes)
        self.freeze_encoder = freeze_encoder

    def forward(self, x):
        if self.freeze_encoder:
            with torch.no_grad():
                rep = self.encoder(x)
        else:
            rep = self.encoder(x)
        return self.head(rep)
