# -*- coding: utf-8 -*-
"""
Token-level spatial readout: a box head that does not pool the document away.

The geometry head in train_full_method.py receives one vector, the mean over
all decoder states, and run 4's diagnostic showed that vector carries no field
location (held-out geo within 0.003-0.007 of a blind head). This head reads the
visual tokens individually instead:

  * one learned query per field attends over the visual tokens;
  * the box centre is the attention-weighted mean of the tokens' grid
    positions, which are known exactly from image_grid_thw -- so position is
    not something the features have to encode, only which token to look at;
  * the box size is regressed from what the field query attended to.

Fed with visual.merger outputs it is the supervisor's skip connection: visual
features reach the box head without passing through the decoder.
"""
import math

import torch
import torch.nn as nn


def merged_token_centres(image_grid_thw, merge_size=2):
    """(x, y) centre in [0, 1] of every visual token, in sequence order.

    Qwen2-VL merges merge_size x merge_size patches into one token and emits
    the merged tokens row by row, frame by frame.
    """
    out = []
    for t, h, w in image_grid_thw.tolist():
        rows, cols = h // merge_size, w // merge_size
        ys = (torch.arange(rows, dtype=torch.float32) + 0.5) / rows
        xs = (torch.arange(cols, dtype=torch.float32) + 0.5) / cols
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        frame = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        out.append(frame.repeat(int(t), 1))
    return torch.cat(out, dim=0)


def _fourier(centres, n_freq=4):
    freqs = (2.0 ** torch.arange(n_freq, dtype=centres.dtype, device=centres.device)) * math.pi
    angles = centres.unsqueeze(-1) * freqs                      # (N, 2, n_freq)
    return torch.cat([angles.sin(), angles.cos()], dim=-1).reshape(centres.shape[0], -1)


class AttentionBoxHead(nn.Module):
    """Per-field attention over visual tokens -> one [x1, y1, x2, y2] box per field."""

    N_FREQ = 4

    def __init__(self, in_dim, num_fields=4, key_dim=64, mean_box=None):
        super().__init__()
        self.num_fields = num_fields
        self.key_dim = key_dim
        self.norm = nn.LayerNorm(in_dim)
        self.key = nn.Linear(in_dim + 4 * self.N_FREQ, key_dim)
        self.queries = nn.Parameter(torch.randn(num_fields, key_dim) * 0.02)
        self.size_mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 2))
        nn.init.zeros_(self.size_mlp[-1].weight)
        nn.init.zeros_(self.size_mlp[-1].bias)
        # Start from the dataset's mean box size, as BoxHead does for its bias.
        wh = torch.full((2,), 0.1)
        if mean_box is not None:
            wh = (mean_box[2:] - mean_box[:2]).abs().clamp(1e-3, 1 - 1e-3)
        self.size_bias = nn.Parameter(torch.log(wh / (1 - wh)).repeat(num_fields, 1))

    def forward(self, tokens, centres):
        """tokens: (N, in_dim) for one document; centres: (N, 2). Returns (1, F, 4)."""
        centres = centres.to(tokens.dtype)
        x = self.norm(tokens)
        keys = self.key(torch.cat([x, _fourier(centres, self.N_FREQ)], dim=-1))
        attn = torch.softmax(self.queries @ keys.T / math.sqrt(self.key_dim), dim=-1)  # (F, N)
        centre = attn @ centres                                                       # (F, 2)
        wh = torch.sigmoid(self.size_mlp(attn @ x) + self.size_bias)                  # (F, 2)
        box = torch.cat([centre - wh / 2, centre + wh / 2], dim=-1).clamp(0.0, 1.0)
        return box.unsqueeze(0)


# How the trainer turns a forward pass into field boxes.
#   pooled            run 1-4: mean of the last decoder layer over all tokens,
#                     into DocumentBBoxRegressionHead.
#   merger_attention  run 5: AttentionBoxHead over the visual.merger outputs, so
#                     the geometry loss reaches the projector's adapters directly
#                     instead of through the decoder.
GEO_READOUTS = ("pooled", "merger_attention")


def predict_field_boxes(geo_readout, bbox_head, last_hidden, attention_mask,
                        merger_tokens, image_grid_thw):
    """Boxes (batch, fields, 4) in 0-1000, from the representation `geo_readout` names."""
    if geo_readout == "pooled":
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        dtype = bbox_head.mlp[0].weight.dtype
        return bbox_head(pooled.to(dtype)) * 1000.0
    if geo_readout == "merger_attention":
        if last_hidden.shape[0] != 1:
            raise ValueError("merger_attention reads one document per step; use batch_size=1")
        if merger_tokens is None:
            raise RuntimeError("no visual.merger output was captured for this forward pass")
        centres = merged_token_centres(image_grid_thw.cpu()).to(merger_tokens.device)
        if merger_tokens.shape[0] != centres.shape[0]:
            raise RuntimeError("visual.merger gave %d tokens, image_grid_thw implies %d"
                               % (merger_tokens.shape[0], centres.shape[0]))
        dtype = bbox_head.key.weight.dtype
        return bbox_head(merger_tokens.to(dtype), centres.to(dtype)) * 1000.0
    raise ValueError("unknown geo_readout %r; expected one of %s" % (geo_readout, GEO_READOUTS))
