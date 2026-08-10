"""
BioPMClassifier: BioPM's pretrained acc-stream encoder (movement-element
transformer) topped with a fresh classification head for wrist_har_dataset's
7 activity classes.

Two pooling modes turn the encoder's (B, L, 64) per-ME tokens into a
fixed-length window feature:

  * ``pooling="meanstd"``    the paper's protocol: per-axis mean+std,
                              i.e. a bag-of-movement-elements. Fast and
                              simple, but discards the order MEs occurred
                              in -- everything about step-to-step *timing*
                              (cadence) is thrown away, which is exactly
                              what separates walking / running / stairs.

  * ``pooling="sequential"`` (default) a small bidirectional GRU run over
                              the MEs in true chronological order (sorted
                              by ``pos_info`` across all 3 axes, not just
                              within one axis), masked-mean-pooled over
                              its outputs. This lets the head see
                              inter-ME timing instead of only amplitude
                              statistics.

Unlike the original repo's downstream protocol (frozen features ->
logistic regression), this wraps everything in one ``nn.Module`` so the
pretrained transformer weights can be finetuned end-to-end with backprop.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from biopm.model import BioPM
from biopm.features import (
    fuse_window_feature, expected_feature_dim, default_gravity_len_per_ch,
    interpolate_gravity,
)


class SequentialAccPool(nn.Module):
    """BiGRU over ME tokens in chronological order, then masked mean-pool.

    Tokens come out of the encoder in extraction order (all X-axis MEs,
    then all Y-axis MEs, then all Z-axis MEs -- see
    ``biopm.preprocessing.detect_zero_crossings``), which is NOT temporal
    order across axes. ``pos_info`` (each ME's fractional position in the
    window, the same tensor fed to the encoder as ``patch_indices``) is
    used to re-sort tokens into real chronological order before the GRU
    sees them, so the recurrence can pick up on cross-axis gait rhythm.
    """

    def __init__(self, d_model: int = 64, hidden: int = 96, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(d_model, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = 2 * hidden

    def forward(self, tokens: torch.Tensor, pos_info: torch.Tensor,
                valid_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = tokens.shape
        sort_key = torch.where(valid_mask, pos_info, torch.full_like(pos_info, float("inf")))
        order = torch.argsort(sort_key, dim=1)
        tokens_sorted = torch.gather(tokens, 1, order.unsqueeze(-1).expand(-1, -1, D))
        mask_sorted = torch.gather(valid_mask, 1, order)
        lengths = mask_sorted.sum(dim=1).clamp(min=1).to("cpu")

        packed = nn.utils.rnn.pack_padded_sequence(
            tokens_sorted, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=L)

        m = mask_sorted.unsqueeze(-1).float()
        pooled = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.dropout(pooled)


class GradientReversal(torch.autograd.Function):
    """Identity on the forward pass; negates (and scales by ``lambd``) the
    gradient on the way back. This is the whole DANN mechanism: the domain
    classifier trains normally, but every gradient it sends into the shared
    trunk (encoder + pooling) is flipped, so trunk parameters get pushed
    AWAY from anything that helps predict source dataset."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return GradientReversal.apply(x, lambd)


class DomainAdversarialHead(nn.Module):
    """Predicts which of the ``n_domains`` source datasets a window came
    from, from the same pooled feature the activity head sees. Trained
    jointly, but through a gradient-reversal layer -- so it acts as an
    adversary that shapes the shared feature to become domain-invariant
    rather than domain-predictive."""

    def __init__(self, feat_dim: int, n_domains: int, hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_domains),
        )

    def forward(self, feat: torch.Tensor, lambd: float) -> torch.Tensor:
        return self.net(grad_reverse(feat, lambd))


class BioPMClassifier(nn.Module):
    def __init__(self, num_classes: int, pooling: str = "sequential",
                 per_axis: bool = True, gravity_len_per_ch: int | None = None,
                 gru_hidden: int = 96, head_hidden: int = 128, dropout: float = 0.3,
                 n_domains: int | None = None, domain_hidden: int = 64):
        super().__init__()
        assert pooling in ("sequential", "meanstd")
        self.pooling = pooling
        self.n_domains = n_domains
        self.biopm = BioPM()
        # The gravity stream feature is the raw low-pass window itself
        # (see fuse_window_feature) -- the learnable GravityCNNEncoder in
        # BioPM is an alternative not used by the paper's default protocol
        # and is left unused here.
        for p in self.biopm.encoder_gravity.parameters():
            p.requires_grad_(False)

        if pooling == "sequential":
            self.seq_pool = SequentialAccPool(d_model=64, hidden=gru_hidden, dropout=dropout)
            # keep the acc/gravity feature width roughly balanced instead of
            # the mean+std defaults (384-1023d), which would swamp a
            # 2*gru_hidden acc feature with a much larger raw-gravity block
            self.gravity_len_per_ch = gravity_len_per_ch or 32
            feat_dim = self.seq_pool.out_dim + 3 * self.gravity_len_per_ch
        else:
            self.per_axis = per_axis
            self.gravity_len_per_ch = gravity_len_per_ch or default_gravity_len_per_ch(per_axis)
            feat_dim = expected_feature_dim(per_axis=per_axis, gravity_len_per_ch=self.gravity_len_per_ch)

        self.head = nn.Sequential(
            nn.Linear(feat_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )
        self.feat_dim = feat_dim

        if n_domains:
            self.domain_head = DomainAdversarialHead(feat_dim, n_domains, hidden=domain_hidden, dropout=dropout)

    def load_pretrained(self, ckpt_path: str, verbose: bool = True) -> None:
        self.biopm.load_checkpoint(ckpt_path, verbose=verbose)

    def set_encoder_trainable(self, trainable: bool) -> None:
        for p in self.biopm.encoder_acc.parameters():
            p.requires_grad_(trainable)

    def encoder_parameters(self):
        return self.biopm.encoder_acc.parameters()

    def head_parameters(self):
        if self.pooling == "sequential":
            return list(self.head.parameters()) + list(self.seq_pool.parameters())
        return self.head.parameters()

    def domain_parameters(self):
        return self.domain_head.parameters()

    def compute_feat(self, patches: torch.Tensor, pos_info: torch.Tensor,
                      additional_embedding: torch.Tensor, gravity: torch.Tensor) -> torch.Tensor:
        B, L, _ = patches.shape
        mask_info = torch.zeros(B, L, device=patches.device)
        tokens = self.biopm.encoder_acc(patches, pos_info, mask_info, additional_embedding)

        if self.pooling == "sequential":
            valid_mask = ~torch.isnan(patches).any(dim=-1)
            acc_feat = self.seq_pool(tokens, pos_info, valid_mask)
            grav_feat = interpolate_gravity(gravity, self.gravity_len_per_ch)
            feat = torch.cat([acc_feat, grav_feat], dim=-1)
        else:
            feat = fuse_window_feature(
                tokens, additional_embedding, patches, gravity,
                per_axis=self.per_axis, gravity_len_per_ch=self.gravity_len_per_ch,
            )
        return feat

    def forward(self, patches: torch.Tensor, pos_info: torch.Tensor,
                additional_embedding: torch.Tensor, gravity: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (activity_logits, pooled_feat). ``pooled_feat`` is what
        the domain-adversarial head (if any) should be called on:
        ``model.domain_head(feat, lambd)``."""
        feat = self.compute_feat(patches, pos_info, additional_embedding, gravity)
        return self.head(feat), feat
