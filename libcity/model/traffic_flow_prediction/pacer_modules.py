"""PACER building blocks: temporal/geographic attention, multi-scale decoder,
auxiliary losses and mixup utilities.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def drop_path(x, drop_prob=0.0, training=False):
    """Stochastic depth (per-sample drop)."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class TemporalSelfAttention(nn.Module):
    """T-axis bidirectional self-attention. x: (B, T, N, d_h) -> (B, T, N, d_h).

    Reshapes to (B*N, T, d_h) so each node attends to its own 12-step history.
    """
    def __init__(self, d_h: int, num_heads: int = 2, drop: float = 0.1, drop_path: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_h)
        self.attn = nn.MultiheadAttention(d_h, num_heads, dropout=drop, batch_first=True)
        self.proj = nn.Linear(d_h, d_h)
        self.drop_path_rate = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N, d = x.shape
        # (B, T, N, d) -> (B*N, T, d)
        x_r = x.permute(0, 2, 1, 3).reshape(B * N, T, d)
        x_n = self.norm(x_r)
        out, _ = self.attn(x_n, x_n, x_n)  # bidirectional
        out = self.proj(out)
        # (B*N, T, d) -> (B, T, N, d)
        out = out.reshape(B, N, T, d).permute(0, 2, 1, 3)
        out = drop_path(out, self.drop_path_rate, self.training)
        return x + out


class GeoSelfAttention(nn.Module):
    """N-axis self-attention with additive geo bias. x: (B, T, N, d_h) -> (B, T, N, d_h).

    Reshapes to (B*T, N, d_h) so each time-step attends over all nodes.
    geo_bias (N, N) is added to attention scores (broadcast over B, T).
    Use -inf to mask out non-neighbors.
    """
    def __init__(self, d_h: int, num_heads: int = 4, drop: float = 0.1, drop_path: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_h)
        self.attn = nn.MultiheadAttention(d_h, num_heads, dropout=drop, batch_first=True)
        self.proj = nn.Linear(d_h, d_h)
        self.drop_path_rate = drop_path

    def forward(self, x: torch.Tensor, geo_bias: torch.Tensor) -> torch.Tensor:
        B, T, N, d = x.shape
        # (B, T, N, d) -> (B*T, N, d)
        x_r = x.reshape(B * T, N, d)
        x_n = self.norm(x_r)
        # geo_bias: 2D (N, N) — PyTorch broadcasts across batch dim
        out, _ = self.attn(x_n, x_n, x_n, attn_mask=geo_bias)
        out = self.proj(out)
        # (B*T, N, d) -> (B, T, N, d)
        out = out.reshape(B, T, N, d)
        out = drop_path(out, self.drop_path_rate, self.training)
        return x + out


class SemSelfAttention(nn.Module):
    """N-axis self-attention with DTW-derived semantic affinity bias.

    x: (B, T, N, d_h), sem_aff: (N, N) -> (B, T, N, d_h).
    sem_aff is added to attention scores. DTW-derived (precomputed) values;
    higher = more semantically similar.
    """
    def __init__(self, d_h: int, num_heads: int = 2, drop: float = 0.1, drop_path: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_h)
        self.attn = nn.MultiheadAttention(d_h, num_heads, dropout=drop, batch_first=True)
        self.proj = nn.Linear(d_h, d_h)
        self.drop_path_rate = drop_path

    def forward(self, x: torch.Tensor, sem_aff: torch.Tensor) -> torch.Tensor:
        B, T, N, d = x.shape
        x_r = x.reshape(B * T, N, d)
        x_n = self.norm(x_r)
        # sem_aff: 2D (N, N) — PyTorch broadcasts across batch dim
        out, _ = self.attn(x_n, x_n, x_n, attn_mask=sem_aff)
        out = self.proj(out)
        out = out.reshape(B, T, N, d)
        out = drop_path(out, self.drop_path_rate, self.training)
        return x + out


class MultiScaleDecoder(nn.Module):
    """Multi-scale decoder: shared skip backbone + 3 output heads.

    skip_list: list of n_layers tensors each (B, embed_dim, T, N).
    Returns dict with head_3 (B, 3, T, N), head_6 (B, 6, T, N), head_12 (B, 12, T, N).
    """
    def __init__(self, embed_dim: int, skip_dim: int, n_layers: int):
        super().__init__()
        self.skip_convs = nn.ModuleList([
            nn.Conv2d(embed_dim, skip_dim, kernel_size=1) for _ in range(n_layers)
        ])
        self.end_conv1 = nn.Conv2d(12, 12, kernel_size=1)  # time-mixing
        # 3 output heads share skip backbone
        self.head_3 = nn.Sequential(
            nn.Conv2d(skip_dim, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, kernel_size=1),
        )
        self.head_6 = nn.Sequential(
            nn.Conv2d(skip_dim, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 6, kernel_size=1),
        )
        self.head_12 = nn.Sequential(
            nn.Conv2d(skip_dim, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 12, kernel_size=1),
        )

    def forward(self, skip_list: list) -> dict:
        # Sum skip connections: list of (B, embed_dim, T, N) -> (B, skip_dim, T, N)
        skip_sum = sum(conv(s) for conv, s in zip(self.skip_convs, skip_list))
        # Time-mixing: (B, skip_dim, T, N) -> (B, skip_dim, T, N) via 1x1 conv on T dim
        # Note: end_conv1 operates on T=12 dim which is at index 2; permute
        skip_sum = skip_sum.permute(0, 2, 1, 3)  # (B, T, skip_dim, N)
        skip_sum = self.end_conv1(skip_sum)  # (B, T, skip_dim, N) — 1x1 conv on T
        skip_sum = skip_sum.permute(0, 2, 1, 3)  # (B, skip_dim, T, N)
        # Heads produce (B, h_dim, T, N) for downstream loss / model
        return {
            'head_3':  self.head_3(skip_sum),    # (B, 3, T, N)
            'head_6':  self.head_6(skip_sum),    # (B, 6, T, N)
            'head_12': self.head_12(skip_sum),   # (B, 12, T, N)
        }


def horizon_weighted_mae(y_pred: torch.Tensor, y_true: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    """MAE with linearly increasing per-horizon weight.

    weight_t = 1.0 + (t / (T-1)) * alpha, so weights range from 1.0 to 1.0+alpha.
    y_pred, y_true: (B, T, N, d). Returns scalar.
    """
    assert y_pred.shape == y_true.shape, f"shape mismatch: {y_pred.shape} vs {y_true.shape}"
    T = y_pred.shape[1]
    # weights: (1, T, 1, 1) — linear from 1.0 to 1.0+alpha
    weights = torch.linspace(1.0, 1.0 + alpha, T, device=y_pred.device, dtype=y_pred.dtype)
    weights = weights.view(1, T, 1, 1)
    abs_err = torch.abs(y_pred - y_true)
    return (weights * abs_err).mean()


def pseudo_huber(y_pred: torch.Tensor, y_true: torch.Tensor, beta: float = 0.05) -> torch.Tensor:
    """Pseudo-Huber loss: smooth (quadratic) near 0, linear in tails.

    L = beta * (sqrt(1 + (err/beta)^2) - 1)
    Robust to outliers (unlike MSE which grows quadratically).
    y_pred, y_true: (B, T, N, d).
    """
    abs_err = torch.abs(y_pred - y_true)
    return beta * (torch.sqrt(1 + (abs_err / beta).pow(2)) - 1).mean()


def multi_scale_loss(outputs: dict, y_true: torch.Tensor,
                     alpha: float = 0.5, beta: float = 0.05,
                     w_aux: float = 0.3, w_robust: float = 0.1) -> torch.Tensor:
    """Combined training loss.

    outputs: dict with 'head_3' (B,3,T,N), 'head_6' (B,6,T,N), 'head_12' (B,12,T,N)
    y_true: (B, T=12, N, d=1)

    Returns scalar:
        L_main   = horizon_weighted_mae on mean-pooled head_12 prediction
        L_aux3   = MAE on mean-pooled head_3 prediction vs y_true
        L_aux6   = MAE on mean-pooled head_6 prediction vs y_true
        L_robust = pseudo_huber on mean-pooled head_12 prediction
        L_total  = L_main + w_aux*L_aux3 + w_aux*L_aux6 + w_robust*L_robust
    """
    # Mean-pool channels to get (B, T, N, 1) prediction from each head
    h12_pred = outputs['head_12'].mean(dim=1, keepdim=True).permute(0, 2, 3, 1)  # (B, T, N, 1)
    h3_pred = outputs['head_3'].mean(dim=1, keepdim=True).permute(0, 2, 3, 1)    # (B, T, N, 1)
    h6_pred = outputs['head_6'].mean(dim=1, keepdim=True).permute(0, 2, 3, 1)    # (B, T, N, 1)

    L_main = horizon_weighted_mae(h12_pred, y_true, alpha=alpha)
    L_aux3 = torch.abs(h3_pred - y_true).mean()
    L_aux6 = torch.abs(h6_pred - y_true).mean()
    L_robust = pseudo_huber(h12_pred, y_true, beta=beta)
    return L_main + w_aux * L_aux3 + w_aux * L_aux6 + w_robust * L_robust


def spatial_mixup(x: torch.Tensor, alpha: float = 0.2):
    """Mix two samples on the spatial (N) axis only.

    x: (B, T, N, d) input.
    Returns:
        mixed: (B, T, N, d) = lam * x + (1-lam) * x[perm]
        lam: float, mixing coefficient (Beta-distributed)
        perm: (B,) permutation indices
    """
    B = x.shape[0]
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(B, device=x.device)
    mixed = lam * x + (1 - lam) * x[perm]
    return mixed, lam, perm


class GLUFusion(nn.Module):
    """Per-token 3-way softmax gate. sum(t, g, s) -> Linear -> softmax -> weighted sum."""
    def __init__(self, d_h: int):
        super().__init__()
        self.gate = nn.Linear(d_h, 3)

    def forward(self, t, g, s):
        # t, g, s: (B, T, N, d_h) each
        x = t + g + s  # sum for gate input
        weights = F.softmax(self.gate(x), dim=-1)  # (B, T, N, 3)
        return weights[..., 0:1] * t + weights[..., 1:2] * g + weights[..., 2:3] * s


class PACERBlock(nn.Module):
    """3-way self-attention block: t-stream + geo-stream + sem-stream, fused via GLU + MLP residual."""
    def __init__(self, d_h: int, geo_num_heads: int = 4, sem_num_heads: int = 2,
                 t_num_heads: int = 2, mlp_ratio: float = 4.0, drop: float = 0.1,
                 drop_path: float = 0.1, use_glu_fusion: bool = True):
        super().__init__()
        self.t_attn = TemporalSelfAttention(d_h, num_heads=t_num_heads, drop=drop, drop_path=drop_path)
        self.geo_attn = GeoSelfAttention(d_h, num_heads=geo_num_heads, drop=drop, drop_path=drop_path)
        self.sem_attn = SemSelfAttention(d_h, num_heads=sem_num_heads, drop=drop, drop_path=drop_path)
        self.use_glu_fusion = use_glu_fusion
        if use_glu_fusion:
            self.fusion = GLUFusion(d_h)
        else:
            self.fusion = nn.Linear(d_h * 3, d_h)
        hidden = int(d_h * mlp_ratio)
        self.mlp_norm = nn.LayerNorm(d_h)
        self.mlp = nn.Sequential(
            nn.Linear(d_h, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_h),
        )
        self.mlp_drop_path = drop_path

    def forward(self, x, geo_bias, sem_aff):
        # 3 streams
        t_out = self.t_attn(x)
        g_out = self.geo_attn(x, geo_bias)
        s_out = self.sem_attn(x, sem_aff)
        # Fusion
        if self.use_glu_fusion:
            fused = self.fusion(t_out, g_out, s_out)
        else:
            fused = self.fusion(torch.cat([t_out, g_out, s_out], dim=-1))
        # MLP residual
        m = self.mlp(self.mlp_norm(fused))
        m = drop_path(m, self.mlp_drop_path, self.training)
        return fused + m


def mape_hybrid_loss(y_pred: torch.Tensor, y_true: torch.Tensor,
                     lambda_mape: float = 0.1, eps: float = 1.0) -> torch.Tensor:
    """MAE + MAPE hybrid loss with threshold guard against near-zero truth.

    L = mean(|pred - true|) + lambda * mean(|pred - true| / true)[true > eps]

    The MAPE term is computed only where |true| > eps, so it never explodes on
    near-zero flow (which is why a pure masked_mape loss NaN-crashed in trial R).
    This jointly optimises absolute and relative error, aiming to improve both
    MAE and MAPE in one loss.
    y_pred, y_true: (B, T, N, d). Returns scalar.
    """
    abs_err = torch.abs(y_pred - y_true)
    mae = abs_err.mean()
    mask = torch.abs(y_true) > eps
    if mask.any():
        mape_term = (abs_err[mask] / torch.abs(y_true[mask])).mean()
    else:
        mape_term = torch.zeros((), device=y_pred.device, dtype=y_pred.dtype)
    return mae + lambda_mape * mape_term


def horizon_weighted_mape_hybrid(y_pred: torch.Tensor, y_true: torch.Tensor,
                                 alpha: float = 0.3, lambda_mape: float = 0.1,
                                 eps: float = 1.0) -> torch.Tensor:
    """Horizon emphasis + guarded-MAPE, composed without double-counting MAE.

    Combines horizon-weighted MAE and guarded MAPE into a single term: the plain
    MAE inside mape_hybrid_loss is swapped for horizon_weighted_mae, so later
    horizons get the linearly-increasing weight while the MAPE term adds guarded
    relative-error regularisation. The loss scale stays close to
    horizon_weighted_mae, so the tuned LR/EMA recipe transfers.

    L = mean(w_t * |pred - true|) + lambda * mean(|pred - true| / true)[|true| > eps]

    y_pred, y_true: (B, T, N, d). Returns scalar.
    """
    hw_mae = horizon_weighted_mae(y_pred, y_true, alpha=alpha)
    abs_err = torch.abs(y_pred - y_true)
    mask = torch.abs(y_true) > eps
    if mask.any():
        mape_term = (abs_err[mask] / torch.abs(y_true[mask])).mean()
    else:
        mape_term = torch.zeros((), device=y_pred.device, dtype=y_pred.dtype)
    return hw_mae + lambda_mape * mape_term


def hard_example_weighted_mae(y_pred: torch.Tensor, y_true: torch.Tensor,
                              topk_ratio: float = 0.2, boost: float = 2.0) -> torch.Tensor:
    """MAE reweighted to focus on the hardest (largest-error) samples.

    Per-element absolute error is computed over the whole (B, T, N, d) batch; the
    top `topk_ratio` fraction by error get `boost`x weight, the rest weight 1.0.
    Directly targets the MAE tail (which dominates the pooled MAE metric).
    y_pred, y_true: (B, T, N, d). Returns scalar.
    """
    abs_err = torch.abs(y_pred - y_true)
    flat = abs_err.reshape(-1)
    k = max(1, int(flat.numel() * topk_ratio))
    topk_thr = flat.topk(k).values[-1]  # smallest error among the top-k
    hard = (abs_err >= topk_thr).float()
    weights = 1.0 + (boost - 1.0) * hard
    return (weights * abs_err).mean()


def spectral_alignment_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    eps: float = 1e-6,
    floor: float = 1e-3,
) -> torch.Tensor:
    """Shape-only spectral alignment on full-horizon (T == 12) predictions.

    Per-window non-DC-normalized power spectra (k = 1..6) of pred and truth are
    averaged over the non-silent windows of the batch, then compared in log
    domain. Matching SHAPE (not amplitude) redistributes the model's existing
    fluctuation energy toward the true frequency mix without inflating total
    variance -- avoids chasing irreducible step-scale noise. Caller gates to the
    full output window.

    Args:
        y_pred, y_true: (B, T, N, d) raw-scale flow tensors, T == output_window.
        eps: truth-window non-DC energy below this is "silent" (dropped -- its
            shape is pure noise). Also guards the normalization denominator.
        floor: clamp on pooled normalized power before log (bounds gradient).

    Returns:
        Scalar. 0.0 if every truth window is silent.
    """
    assert y_pred.shape == y_true.shape, f"shape mismatch {y_pred.shape} vs {y_true.shape}"
    yp = y_pred[..., 0]                                   # (B, T, N) flow channel
    yt = y_true[..., 0]
    Pp = torch.fft.rfft(yp, dim=1).abs().pow(2)           # (B, 7, N)
    Pt = torch.fft.rfft(yt, dim=1).abs().pow(2)
    p_p = Pp.permute(0, 2, 1)[..., 1:]                    # (B, N, 6) non-DC bins k=1..6
    p_t = Pt.permute(0, 2, 1)[..., 1:]
    n_p = p_p.sum(-1, keepdim=True)                       # (B, N, 1) per-window energy
    n_t = p_t.sum(-1, keepdim=True)
    norm_p = p_p / (n_p + eps)
    norm_t = p_t / (n_t + eps)
    keep = n_t[..., 0] > eps                              # (B, N) truth has real fluctuation
    if not bool(keep.any().item()):
        return y_pred.new_zeros(())
    a = norm_p[keep].mean(0).clamp(min=floor)             # (6,) pooled pred shape
    b = norm_t[keep].mean(0).clamp(min=floor)             # (6,) pooled truth shape
    return ((torch.log(a) - torch.log(b)) ** 2).mean()


class TemporalAttnDecoder(nn.Module):
    """Temporal self-attention refinement on the decoder head.

    Input: skip_sum (B, skip_dim, N, T) from the encoder's skip-conv path.
    Applies per-node temporal self-attention across the T axis (only 12 steps,
    cheap), then two conv heads to produce (B, output_dim, T, N).

    Swappable for the plain end_conv1/end_conv2 path via the
    `use_attn_decoder` flag. Keeps the same output shape so downstream loss /
    evaluator code is unchanged.
    """
    def __init__(self, skip_dim: int, output_dim: int = 1, num_heads: int = 4,
                 drop: float = 0.0, attn_drop: float = 0.0):
        super().__init__()
        self.skip_dim = skip_dim
        self.attn = nn.MultiheadAttention(
            embed_dim=skip_dim, num_heads=num_heads, dropout=attn_drop, batch_first=True)
        self.norm = nn.LayerNorm(skip_dim)
        self.end_conv1 = nn.Conv2d(skip_dim, skip_dim, kernel_size=1, bias=True)
        self.end_conv2 = nn.Conv2d(skip_dim, output_dim, kernel_size=1, bias=True)

    def forward(self, skip_sum: torch.Tensor) -> torch.Tensor:
        """skip_sum: (B, skip_dim, N, T) -> (B, T, N, output_dim)."""
        # (B, skip_dim, N, T) -> (B, N, T, skip_dim) for batch_first attention on T axis
        x = skip_sum.permute(0, 2, 3, 1)  # (B, N, T, skip_dim)
        B, N, T, D = x.shape
        x_flat = x.reshape(B * N, T, D)   # (B*N, T, D)
        attn_out, _ = self.attn(x_flat, x_flat, x_flat)
        x_flat = self.norm(x_flat + attn_out)
        x = x_flat.reshape(B, N, T, D).permute(0, 3, 1, 2)  # (B, skip_dim, N, T)
        h = F.relu(self.end_conv1(x))                        # (B, skip_dim, N, T)
        h = self.end_conv2(h)                                # (B, output_dim, N, T)
        return h.permute(0, 3, 2, 1)                         # (B, T, N, output_dim)
