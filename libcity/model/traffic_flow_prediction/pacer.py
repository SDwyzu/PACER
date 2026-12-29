"""PACER model: three-way spatial-temporal attention with in-block
bidirectional cross-attention fusion and adaptive path routing.

Each encoder block computes temporal (t), geographic (geo) and semantic (sem)
branches in parallel, then fuses them with bidirectional cross-attention:
  1. build full-dim streams: temporal = t branch; spatial = geo+sem fused
  2. s2t: spatial attends temporal (per node, along T) — injects temporal
     context into the spatial representation
  3. t2s: temporal attends the s2t output (per timestep, across N) — injects
     spatial context back into the temporal representation
  4. residual + pre-LN around each cross-attn; output feeds the MLP.

Module C (PathRouter) optionally interpolates, per (batch, node), between the
masked short-range geographic path and a no-delay global path.

Config knobs (all optional):
  cross_num_heads (default 4): heads for each cross-attention.
  use_cross (default True): disable to fall back to parallel-concat fusion.
  use_path_router (default False): enable adaptive path routing.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from logging import getLogger

from .st_backbone import STSelfAttention, Mlp, DropPath
from .pacer_base import PACERBase


class CrossAttn(nn.Module):
    """Manual cross-attention (Q from one stream, K/V from another), matching the
    codebase's conv-free bmm idiom. Inputs are (..., L, D); output is (..., L, D)."""

    def __init__(self, dim, num_heads, attn_drop=0.):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)

    def forward(self, q, k, v):
        B, L, D = q.shape
        q = self.q_proj(q).reshape(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(k).reshape(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(v).reshape(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, L, D)
        return self.proj(out)


class PathRouter(nn.Module):
    """Input-conditioned soft router over spatial attention paths.

    Emits, per (batch, node), the weight of the NO-DELAY GLOBAL path against the
    masked short-range delay path. `sigmoid` (not softmax) because the caller
    uses the residual form `short + w * (global - short)`, which already
    normalises the two paths to sum to 1 while keeping `w = 0` exactly equal to
    the baseline branch.

    Inputs are the pooled value embedding (which already carries time-of-day and
    day-of-week, since DataEmbedding adds them before the encoder) plus a
    per-block learnable node embedding that supplies node identity -- without it
    the router could only produce a whole-graph scalar, not the per-node routing
    the spec asks for.
    """

    def __init__(self, d_in, d_node, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in + d_node, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # Near-neutral init: with the bias at -6 the global path starts at
        # sigmoid(-6) ~ 0.0025, so an enabled router begins within ~0.3% of the
        # baseline branch instead of randomly perturbing it.
        #
        # The last weight is small-random rather than exactly zero: a zero last
        # layer makes the gradient w.r.t. EVERY upstream parameter (including the
        # node embedding) exactly zero at step 0, so the router could only learn
        # an input-independent global weight until that layer drifted off zero,
        # and the per-node routing the module exists for would develop late.
        # std=0.01 keeps the initial logit perturbation (~0.04) far below the
        # ~1.4 needed to move w outside the near-neutral band.
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.constant_(self.net[-1].bias, -6.0)

    def forward(self, pooled, node_emb):
        B = pooled.shape[0]
        z = torch.cat([pooled, node_emb.unsqueeze(0).expand(B, -1, -1)], dim=-1)
        return self.net(z).sigmoid().squeeze(-1)          # (B, N)


class STCrossSelfAttention(STSelfAttention):
    """Three-way self-attention with bidirectional spatial<->temporal
    cross-attention fusion replacing the parallel-concat."""

    def __init__(
        self, dim, s_attn_size, t_attn_size, geo_num_heads=4, sem_num_heads=2, t_num_heads=2,
        qkv_bias=False, attn_drop=0., proj_drop=0., device=torch.device('cpu'),
        output_dim=1, cross_num_heads=4, use_cross=True, use_path_router=False,
        num_nodes=None, router_hidden=16, router_d_node=8,
    ):
        # Build the three branches + projection.
        super().__init__(
            dim, s_attn_size, t_attn_size, geo_num_heads=geo_num_heads, sem_num_heads=sem_num_heads,
            t_num_heads=t_num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=proj_drop,
            device=device, output_dim=output_dim,
        )
        # use_cross=False keeps the three branches + projection but falls back
        # to parallel-concat, skipping the s2t/t2s cross fusion. Together with
        # lag_anchors / use_path_router this gives an orthogonal
        # A(use_cross) x B(lag) x C(router) ablation matrix.
        self.use_cross = use_cross
        self.cross_num_heads = cross_num_heads
        # Project partial-dim branch outputs to full-dim streams.
        t_ratio = self.t_ratio
        spat_ratio = self.geo_ratio + self.sem_ratio
        self.temp_proj = nn.Linear(int(dim * t_ratio), dim)
        self.spat_proj = nn.Linear(int(dim * spat_ratio), dim)
        # Bidirectional cross-attention (v9-style).
        self.cross_s2t = CrossAttn(dim, cross_num_heads, attn_drop=attn_drop)
        self.cross_t2s = CrossAttn(dim, cross_num_heads, attn_drop=attn_drop)
        # Pre-LN per cross-attention sublayer.
        self.ln_s2t = nn.LayerNorm(dim)
        self.ln_t2s = nn.LayerNorm(dim)

        # Module C: route between the masked short-range delay path and a
        # no-delay global path over the same Q/V (see PathRouter docstring for
        # why the global path shares Q/V instead of taking its own heads).
        self.use_path_router = use_path_router
        if use_path_router:
            assert num_nodes is not None, 'use_path_router needs num_nodes for the node embedding'
            self.path_router = PathRouter(dim, router_d_node, hidden=router_hidden)
            self.path_node_emb = nn.Parameter(torch.randn(num_nodes, router_d_node) * 0.02)

    def forward(self, x, x_patterns, pattern_keys, geo_mask=None, sem_mask=None):
        B, T, N, D = x.shape

        # ---- temporal branch ----
        t_q = self.t_q_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_k = self.t_k_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_v = self.t_v_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_q = t_q.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_k = t_k.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_v = t_v.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_attn = (t_q @ t_k.transpose(-2, -1)) * self.scale
        t_attn = t_attn.softmax(dim=-1)
        t_attn = self.t_attn_drop(t_attn)
        t_x = (t_attn @ t_v).transpose(2, 3).reshape(B, N, T, int(D * self.t_ratio)).transpose(1, 2)

        # ---- geo branch (plus module C's global path) ----
        geo_q = self.geo_q_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        # Key WITHOUT the delay injection: this is module C's no-delay global path.
        # It must be a distinct tensor -- the accumulation below would otherwise
        # mutate it in place and silently make both paths delay-aware.
        geo_k_plain = self.geo_k_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        geo_k = geo_k_plain
        for i in range(self.output_dim):
            pattern_q = self.pattern_q_linears[i](x_patterns[..., i])
            pattern_k = self.pattern_k_linears[i](pattern_keys[..., i])
            pattern_v = self.pattern_v_linears[i](pattern_keys[..., i])
            pattern_attn = (pattern_q @ pattern_k.transpose(-2, -1)) * self.scale
            pattern_attn = pattern_attn.softmax(dim=-1)
            geo_k = geo_k + pattern_attn @ pattern_v
        geo_v = self.geo_v_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        def _geo_attn(key, mask):
            q_ = geo_q.reshape(B, T, N, self.geo_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
            k_ = key.reshape(B, T, N, self.geo_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
            v_ = geo_v.reshape(B, T, N, self.geo_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
            a = (q_ @ k_.transpose(-2, -1)) * self.scale
            if mask is not None:
                a = a.masked_fill(mask, float('-inf'))
            a = self.geo_attn_drop(a.softmax(dim=-1))
            return (a @ v_).transpose(2, 3).reshape(B, T, N, int(D * self.geo_ratio))

        geo_x = _geo_attn(geo_k, geo_mask)
        if self.use_path_router:
            # Same Q/V, no delay offset, no hop mask: any node may attend any
            # node. The router decides per (batch, node) how much of it to mix in.
            geo_x_global = _geo_attn(geo_k_plain, None)
            w = self.path_router(x.mean(dim=1), self.path_node_emb)      # (B, N)
            geo_x = geo_x + w[:, None, :, None] * (geo_x_global - geo_x)

        # ---- sem branch ----
        sem_q = self.sem_q_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        sem_k = self.sem_k_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        sem_v = self.sem_v_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        sem_q = sem_q.reshape(B, T, N, self.sem_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        sem_k = sem_k.reshape(B, T, N, self.sem_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        sem_v = sem_v.reshape(B, T, N, self.sem_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        sem_attn = (sem_q @ sem_k.transpose(-2, -1)) * self.scale
        if sem_mask is not None:
            sem_attn.masked_fill_(sem_mask, float('-inf'))
        sem_attn = sem_attn.softmax(dim=-1)
        sem_attn = self.sem_attn_drop(sem_attn)
        sem_x = (sem_attn @ sem_v).transpose(2, 3).reshape(B, T, N, int(D * self.sem_ratio))

        if self.use_cross:
            # ---- NEW fusion: bidirectional cross-attention ----
            temporal = self.temp_proj(t_x)                              # (B, T, N, D)
            spatial = self.spat_proj(torch.cat([geo_x, sem_x], dim=-1))  # (B, T, N, D)

            # s2t: spatial attends temporal (per node, along T). Batch = B*N, seq = T.
            s2t_q = self.ln_s2t(spatial).permute(0, 2, 1, 3).reshape(B * N, T, D)
            s2t_kv = self.ln_s2t(temporal).permute(0, 2, 1, 3).reshape(B * N, T, D)
            s2t_out = self.cross_s2t(s2t_q, s2t_kv, s2t_kv).reshape(B, N, T, D).permute(0, 2, 1, 3)
            s2t = s2t_out + spatial                                       # residual

            # t2s: temporal attends s2t (per timestep, across N). Batch = B*T, seq = N.
            t2s_q = self.ln_t2s(temporal).reshape(B * T, N, D)
            t2s_kv = self.ln_t2s(s2t).reshape(B * T, N, D)
            t2s_out = self.cross_t2s(t2s_q, t2s_kv, t2s_kv).reshape(B, T, N, D)
            t2s = t2s_out + s2t                                           # residual

            x = self.proj(t2s)
        else:
            # ---- ablation arm "去A" (no cross): original parallel-concat ----
            x = self.proj(torch.cat([t_x, geo_x, sem_x], dim=-1))
        x = self.proj_drop(x)
        return x


class PostFusionHead(nn.Module):
    """Post-encoder fusion head (variant B): one more bidirectional spatial<->
    temporal exchange applied to the final encoder output before the decoder.

    Both streams derive from the final enc (B, T, N, D) through separate
    projections, then run the same s2t/t2s cross-attention as the in-block
    fusion. Output is (B, T, N, D) and is projected into the skip sum via a
    1x1 conv (post_fusion_conv in the model)."""

    def __init__(self, dim, num_heads=4, attn_drop=0.):
        super().__init__()
        self.temp_proj = nn.Linear(dim, dim)
        self.spat_proj = nn.Linear(dim, dim)
        self.cross_s2t = CrossAttn(dim, num_heads, attn_drop=attn_drop)
        self.cross_t2s = CrossAttn(dim, num_heads, attn_drop=attn_drop)
        self.ln_s2t = nn.LayerNorm(dim)
        self.ln_t2s = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, enc):
        B, T, N, D = enc.shape
        temporal = self.temp_proj(enc)                              # (B, T, N, D)
        spatial = self.spat_proj(enc)                               # (B, T, N, D)
        # s2t: spatial attends temporal (per node, along T)
        s2t_q = self.ln_s2t(spatial).permute(0, 2, 1, 3).reshape(B * N, T, D)
        s2t_kv = self.ln_s2t(temporal).permute(0, 2, 1, 3).reshape(B * N, T, D)
        s2t_out = self.cross_s2t(s2t_q, s2t_kv, s2t_kv).reshape(B, N, T, D).permute(0, 2, 1, 3)
        s2t = s2t_out + spatial                                      # residual
        # t2s: temporal attends s2t (per timestep, across N)
        t2s_q = self.ln_t2s(temporal).reshape(B * T, N, D)
        t2s_kv = self.ln_t2s(s2t).reshape(B * T, N, D)
        t2s_out = self.cross_t2s(t2s_q, t2s_kv, t2s_kv).reshape(B, T, N, D)
        t2s = t2s_out + s2t                                          # residual
        return self.out_proj(t2s)


class STCrossEncoderBlock(nn.Module):
    """Pre-LN transformer block hosting STCrossSelfAttention (mirrors STEncoderBlock)."""

    def __init__(
        self, dim, s_attn_size, t_attn_size, geo_num_heads=4, sem_num_heads=2, t_num_heads=2,
        mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.,
        act_layer=nn.GELU, norm_layer=nn.LayerNorm, device=torch.device('cpu'),
        type_ln="pre", output_dim=1, cross_num_heads=4, use_cross=True,
        use_path_router=False, num_nodes=None,
    ):
        super().__init__()
        self.type_ln = type_ln
        self.norm1 = norm_layer(dim)
        self.st_attn = STCrossSelfAttention(
            dim, s_attn_size, t_attn_size, geo_num_heads=geo_num_heads, sem_num_heads=sem_num_heads,
            t_num_heads=t_num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,
            device=device, output_dim=output_dim, cross_num_heads=cross_num_heads,
            use_cross=use_cross, use_path_router=use_path_router, num_nodes=num_nodes,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, x_patterns, pattern_keys, geo_mask=None, sem_mask=None):
        if self.type_ln == 'pre':
            x = x + self.drop_path(self.st_attn(self.norm1(x), x_patterns, pattern_keys, geo_mask=geo_mask, sem_mask=sem_mask))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        elif self.type_ln == 'post':
            x = self.norm1(x + self.drop_path(self.st_attn(x, x_patterns, pattern_keys, geo_mask=geo_mask, sem_mask=sem_mask)))
            x = self.norm2(x + self.drop_path(self.mlp(x)))
        return x


class PACER(PACERBase):
    """PACER flagship model: base encoder with in-block cross-attention fusion,
    causal lag anchors and adaptive path routing."""

    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)

        self.cross_num_heads = config.get("cross_num_heads", 4)
        # Variant B: post-encoder fusion head (bidirectional cross-attn on the
        # final encoder output, projected into the skip sum before the decoder).
        self.use_post_fusion = config.get("use_post_fusion", False)
        if self.use_post_fusion:
            post_heads = config.get("post_fusion_heads", 4)
            self.post_fusion = PostFusionHead(self.embed_dim, post_heads, attn_drop=config.get("attn_drop", 0.))
            self.post_fusion_conv = nn.Conv2d(self.embed_dim, self.skip_dim, kernel_size=1)
        # Re-read encoder hyperparams.
        geo_num_heads = config.get('geo_num_heads', 4)
        sem_num_heads = config.get('sem_num_heads', 2)
        t_num_heads = config.get('t_num_heads', 2)
        mlp_ratio = config.get("mlp_ratio", 4)
        qkv_bias = config.get("qkv_bias", True)
        drop = config.get("drop", 0.)
        attn_drop = config.get("attn_drop", 0.)
        drop_path = config.get("drop_path", 0.3)
        type_ln = config.get("type_ln", "pre")

        enc_dpr = [x.item() for x in torch.linspace(0, drop_path, self.enc_depth)]
        # Module C: per-node routing between the masked short-range delay path
        # and a no-delay global path. Default off keeps the encoder unchanged.
        self.use_path_router = config.get("use_path_router", False)
        self.use_cross = config.get("use_cross", True)
        self.encoder_blocks = nn.ModuleList([
            STCrossEncoderBlock(
                dim=self.embed_dim, s_attn_size=self.s_attn_size, t_attn_size=self.t_attn_size,
                geo_num_heads=geo_num_heads, sem_num_heads=sem_num_heads, t_num_heads=t_num_heads,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop, attn_drop=attn_drop,
                drop_path=enc_dpr[i], act_layer=nn.GELU,
                norm_layer=partial(nn.LayerNorm, eps=1e-6), device=self.device,
                type_ln=type_ln, output_dim=self.output_dim, cross_num_heads=self.cross_num_heads,
                use_cross=self.use_cross, use_path_router=self.use_path_router,
                num_nodes=self.num_nodes,
            ) for i in range(self.enc_depth)
        ])

    def _post_encoder_fusion_hook(self, enc, skip_sum, skip_list):
        """Variant B: run the post-encoder fusion head on the final encoder
        output and inject it into the skip sum (default-decoder path only)."""
        if self.use_post_fusion:
            fused = self.post_fusion(enc)                                   # (B, T, N, D)
            skip_sum = skip_sum + self.post_fusion_conv(fused.permute(0, 3, 2, 1))  # (B, skip_dim, N, T)
        return skip_sum, skip_list, enc
