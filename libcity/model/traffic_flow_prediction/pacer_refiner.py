"""Decoder-side high-frequency residual refiner.

Motivation
----------
Offline spectral diagnosis of the flagship model showed the prediction is
over-smoothed:

    pred high-freq (k>=3) energy fraction 0.175  vs  truth 0.496
    mean |delta_t| of pred  3.85                  vs  truth 21.21

and an oracle bound: recovering the true high-frequency content perfectly would
give MAE 12.42 (bins > 1) / 15.41 (bins > 3).  The error budget therefore lives
almost entirely in the high-frequency band that the encoder's attention
averaging smooths away.

An earlier attempt to fix this with a *loss regulariser*
(`spectral_alignment_loss`) was not effective: it matched the power-spectrum
*magnitude*, which is phase-agnostic, so the network could satisfy it by adding
high-frequency energy that is wrong and therefore MAE-negative (RMSE improved,
MAE got worse).

This module takes the same diagnosis and fixes it *structurally* instead: a
small residual branch that reads the raw input window and its explicit
high-frequency residual (x minus a short moving average) and adds a
zero-initialised correction to the decoder output.  Because the correction path
is convolutional and local, it never passes through the encoder's smoothing
attention, so the high-frequency detail survives to the output.

Zero-init contract
------------------
The final projection is initialised to zero, so the corrected prediction is
*exactly* the backbone prediction at step 0.  That makes this branch safe to
bolt onto a converged model: it cannot make the model worse before training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def moving_average(x, kernel_size):
    """Centred moving average over the time axis.

    `x` is (B, T, N, C); averaging runs along T. Edge positions average over the
    *available* samples only: the pooling op's own zero padding is excluded from
    the divisor (`count_include_pad=False`), so a constant series stays exactly
    constant at the boundaries instead of decaying toward zero.

    Note the padding must be passed to the pooling op itself -- an explicit
    `F.pad` beforehand makes the padded cells real input cells, and
    `count_include_pad` then has no effect.
    """
    if kernel_size <= 1:
        return x
    B, T, N, C = x.shape
    pad = kernel_size // 2
    xp = x.permute(0, 3, 1, 2).reshape(B * C, 1, T, N)
    avg = F.avg_pool2d(xp, kernel_size=(kernel_size, 1), stride=1,
                       padding=(pad, 0), count_include_pad=False)
    avg = avg.reshape(B, C, T, N).permute(0, 2, 3, 1)
    return avg


def high_frequency_residual(x, kernel_size=3):
    """x minus its short moving average, along the time axis.

    Keeps the input window's local detail (the band the encoder smooths away).
    `x` is (B, T, N, C).
    """
    return x - moving_average(x, kernel_size)


class HFResidualRefiner(nn.Module):
    """Per-node temporal conv refiner producing a zero-init correction.

    Features per (batch, time, node):
      - the raw input window channels (full `input_dim`, e.g. flow + time-in-day
        + day-in-week), so the correction can be modulated by clock features;
      - the explicit high-frequency residual of the flow channel;
      - the backbone prediction (normalised scale, same as `x`).

    A depthwise-ish temporal Conv1d gives local context across neighbouring
    horizons, then a 1x1 MLP maps to a scalar correction.  Nodes are processed
    independently; spatial context already lives in the backbone prediction.

    Config knobs (defaults are the shipped probe configuration):
      refiner_hidden        hidden channels of the temporal conv (default 64)
      refiner_kernel        temporal conv kernel over the horizon axis (default 3)
      refiner_hf_kernel     moving-average window for the HF residual (default 3)
      refiner_use_raw       include raw input channels (default True)
      refiner_use_hf        include the HF residual channel (default True)
      refiner_use_base      include the backbone prediction (default True)
    """

    def __init__(self, input_dim, out_window, hidden=64, kernel_size=3,
                 hf_kernel=3, use_raw=True, use_hf=True, use_base=True):
        super().__init__()
        assert use_raw or use_hf or use_base, 'refiner needs at least one input stream'
        self.hidden = hidden
        self.kernel_size = kernel_size
        self.hf_kernel = hf_kernel
        self.use_raw = use_raw
        self.use_hf = use_hf
        self.use_base = use_base

        in_ch = 0
        if use_raw:
            in_ch += input_dim
        if use_hf:
            in_ch += 1
        if use_base:
            in_ch += 1
        self.in_ch = in_ch

        self.temporal = nn.Conv1d(in_ch, hidden, kernel_size, padding=kernel_size // 2)
        self.act = nn.GELU()
        self.out = nn.Sequential(
            nn.Conv1d(hidden, hidden, 1),
            nn.GELU(),
            nn.Conv1d(hidden, 1, 1),
        )
        # Zero-init the correction so the refiner starts as an exact identity.
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, base_pred):
        """Return the additive correction, shape (B, T, N, 1).

        `x`         : (B, T, N, input_dim) normalised input window
        `base_pred` : (B, T, N, 1) normalised backbone prediction
        """
        B, T, N, _ = x.shape
        feats = []
        if self.use_raw:
            feats.append(x)
        if self.use_hf:
            # HF residual of the flow channel only (channel 0); the remaining
            # channels are deterministic clock features with no detail to keep.
            feats.append(high_frequency_residual(x[..., :1], self.hf_kernel))
        if self.use_base:
            feats.append(base_pred)
        f = torch.cat(feats, dim=-1)                       # (B, T, N, C)
        f = f.permute(0, 2, 3, 1).reshape(B * N, self.in_ch, T)   # (B*N, C, T)
        h = self.act(self.temporal(f))
        corr = self.out(h)                                 # (B*N, 1, T)
        return corr.reshape(B, N, 1, T).permute(0, 3, 1, 2)       # (B, T, N, 1)
