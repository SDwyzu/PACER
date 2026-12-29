"""PACERBase: spatio-temporal transformer backbone with optional training components.

Optional components (all default False; flags are set in the model config):
- use_multi_scale:  MultiScaleDecoder (head_3/head_6/head_12) + auxiliary loss
- use_horizon_loss: horizon-weighted MAE in place of plain masked MAE
- use_mape_hybrid:  guarded MAPE term composed with the horizon-weighted loss
- use_robust_loss:  pseudo-Huber robust loss term
- use_ema:          exponential-moving-average shadow model for evaluation
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from functools import partial
from logging import getLogger

from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
from libcity.model import loss as libcity_loss

from .st_backbone import STBackbone
from .pacer_modules import (
    MultiScaleDecoder, horizon_weighted_mae, pseudo_huber, spatial_mixup,
    mape_hybrid_loss, horizon_weighted_mape_hybrid, hard_example_weighted_mae,
    TemporalAttnDecoder, spectral_alignment_loss,
)
from .pacer_refiner import HFResidualRefiner


class PACERBase(STBackbone):
    """Spatio-temporal transformer backbone with optional training components."""

    def __init__(self, config, data_feature):
        # Initialize the backbone state (encoder blocks, geo_mask, sem_mask, ...).
        super().__init__(config, data_feature)

        # ---- optional component flags (all default False) ----
        self.use_multi_scale = config.get("use_multi_scale", False)
        self.use_horizon_loss = config.get("use_horizon_loss", False)
        self.use_robust_loss = config.get("use_robust_loss", False)
        self.use_ema = config.get("use_ema", False)
        self.use_mixup = config.get("use_mixup", False)
        self.mixup_alpha = config.get("mixup_alpha", 0.2)
        self.use_mape_hybrid = config.get("use_mape_hybrid", False)
        self.mape_lambda = config.get("mape_lambda", 0.1)
        self.mape_eps = config.get("mape_eps", 1.0)
        self.use_attn_decoder = config.get("use_attn_decoder", False)
        self.use_hard_weight = config.get("use_hard_weight", False)
        self.hard_topk = config.get("hard_topk", 0.2)
        self.hard_boost = config.get("hard_boost", 2.0)
        self.hard_loss_weight = config.get("hard_loss_weight", 0.3)
        # Mixup state: lam + perm set in forward (training only), consumed in loss.
        self._mixup_lam = None
        self._mixup_perm = None

        # Loss hyperparameters
        self.horizon_alpha = config.get("horizon_alpha", 0.5)
        self.aux_loss_weight = config.get("aux_loss_weight", 0.3)
        self.robust_loss_beta = config.get("robust_loss_beta", 0.05)
        self.robust_loss_weight = config.get("robust_loss_weight", 0.1)

        # Shape-only spectral alignment (training-time, full-horizon only).
        self.use_spectral_loss = config.get("use_spectral_loss", False)
        self.spectral_lambda = config.get("spectral_lambda", 0.3)

        # ---- EMA shadow model state (lazy init on first forward) ----
        self._ema_decay = config.get("ema_decay", 0.999)
        self._ema_model = None
        self._ema_initialized = False

        # ---- Multi-scale decoder (replaces end_conv1/end_conv2 path when enabled) ----
        # The backbone skip_convs are kept (used by the end_conv path) but the
        # multi-scale decoder owns its own skip_convs internally, so when
        # use_multi_scale=True we feed raw encoder output (embed_dim=64) to
        # MultiScaleDecoder, not the skip-converted skip_h.
        if self.use_multi_scale:
            self.decoder = MultiScaleDecoder(
                embed_dim=self.embed_dim, skip_dim=self.skip_dim,
                n_layers=self.enc_depth,
            )
            self.end_conv1 = None
            self.end_conv2 = None
        elif self.use_attn_decoder:
            # Temporal attention decoder: replaces end_conv1/end_conv2 with an
            # attention-refined decoder. Keeps identical output shape (B, T, N, 1).
            self.decoder_attn = TemporalAttnDecoder(
                skip_dim=self.skip_dim, output_dim=self.output_dim,
                num_heads=config.get("attn_decoder_heads", 4),
            )
            self.end_conv1 = None
            self.end_conv2 = None
        # else: the backbone end_conv1/end_conv2 from super().__init__() are kept.

        # Cache for multi-scale decoder head outputs (set in forward, consumed in loss).
        self._last_decoder_outputs = None

        # ---- Decoder-side high-frequency residual refiner (zero-init, optional) ----
        # Local correction path from the raw input window that bypasses the
        # encoder's smoothing attention. Zero-init => exact identity at step 0.
        self.use_refiner = config.get("use_refiner", False)
        self.refiner = None
        if self.use_refiner:
            # `self.input_dim` is the *flow* channel count (1); DataEmbedding
            # consumes 1 + 1 (time-in-day) + 7 (day-in-week one-hot) channels.
            refiner_in = config.get("refiner_input_dim", None)
            if refiner_in is None:
                refiner_in = self.input_dim
                if config.get("add_time_in_day", False):
                    refiner_in += 1
                if config.get("add_day_in_week", False):
                    refiner_in += 7
            self.refiner = HFResidualRefiner(
                input_dim=refiner_in, out_window=self.output_window,
                hidden=config.get("refiner_hidden", 64),
                kernel_size=config.get("refiner_kernel", 3),
                hf_kernel=config.get("refiner_hf_kernel", 3),
                use_raw=config.get("refiner_use_raw", True),
                use_hf=config.get("refiner_use_hf", True),
                use_base=config.get("refiner_use_base", True),
            )

    @property
    def enc_depth(self):
        """Number of encoder layers."""
        return len(self.encoder_blocks)

    def forward(self, batch, lap_mx=None):
        x = batch['X']
        T = x.shape[1]
        # Reset aux head cache so stale outputs from prior batches do not leak.
        self._last_decoder_outputs = None
        # Spatial mixup data augmentation (training only). Mix x on the node axis
        # and record (lam, perm) so the loss can mix y_true identically.
        if self.use_mixup and self.training:
            mixed_x, lam, perm = spatial_mixup(x, alpha=self.mixup_alpha)
            x = mixed_x
            self._mixup_lam = lam
            self._mixup_perm = perm
        else:
            self._mixup_lam = None
            self._mixup_perm = None

        # Input window as actually seen by the model (post-mixup when training):
        # the refiner reads this directly, bypassing the encoder.
        x_in = x

        # ---- pattern embedding setup ----
        x_pattern_list = []
        for i in range(self.s_attn_size):
            x_pattern = F.pad(
                x[:, :T + i + 1 - self.s_attn_size, :, :self.output_dim],
                (0, 0, 0, 0, self.s_attn_size - 1 - i, 0),
                "constant", 0,
            ).unsqueeze(-2)
            x_pattern_list.append(x_pattern)
        x_patterns = torch.cat(x_pattern_list, dim=-2)  # (B, T, N, s_attn_size, output_dim)

        x_pattern_list = []
        pattern_key_list = []
        for i in range(self.output_dim):
            x_pattern_list.append(self.pattern_embeddings[i](x_patterns[..., i]).unsqueeze(-1))
            pattern_key_list.append(self.pattern_embeddings[i](self.pattern_keys[..., i]).unsqueeze(-1))
        x_patterns = torch.cat(x_pattern_list, dim=-1)
        pattern_keys = torch.cat(pattern_key_list, dim=-1)

        # ---- Encoder ----
        enc = self.enc_embed_layer(x, lap_mx)  # (B, T, N, embed_dim)
        skip_list = []  # for use_multi_scale; raw encoder outputs (B, embed_dim, T, N)
        skip_sum = 0    # for use_decoder=False path
        for i, encoder_block in enumerate(self.encoder_blocks):
            enc = encoder_block(enc, x_patterns, pattern_keys, self.geo_mask, self.sem_mask)
            if self.use_multi_scale:
                # MultiScaleDecoder expects (B, embed_dim, T, N).
                enc_perm = enc.permute(0, 3, 1, 2)
                skip_list.append(enc_perm)
            else:
                # Backbone skip_conv path: (B, embed_dim, N, T) ordering.
                enc_perm = enc.permute(0, 3, 2, 1)
                skip_h = self.skip_convs[i](enc_perm)  # (B, skip_dim, N, T)
                skip_sum = skip_sum + skip_h

        # ---- Lazy EMA init (after encoder/decoder fully constructed and on device) ----
        if self.use_ema and not self._ema_initialized:
            self._init_ema_shadow()

        # ---- Post-encoder hook (no-op; overridden by subclasses e.g.
        # PACER to add fusion heads on the final encoder output) ----
        skip_sum, skip_list, enc = self._post_encoder_fusion_hook(enc, skip_sum, skip_list)

        # ---- Decoder branch ----
        if self.use_multi_scale:
            outputs = self.decoder(skip_list)
            head_12 = outputs['head_12']  # (B, 12, T, N) — channels=12 is the "horizon" output
            main_pred = head_12.mean(dim=1, keepdim=True).permute(0, 2, 3, 1)
            # (B, 1, T, N) -> (B, T, N, 1) — matches y_true (B, T, N, 1) for loss.
            self._last_decoder_outputs = outputs
            return self._apply_refiner(x_in, main_pred)
        elif self.use_attn_decoder:
            # Temporal attention decoder: skip_sum (B, skip_dim, N, T) -> (B, T, N, 1)
            return self._apply_refiner(x_in, self.decoder_attn(skip_sum))
        else:
            # Backbone decoder (end_conv1/end_conv2)
            h = self.end_conv1(F.relu(skip_sum.permute(0, 3, 2, 1)))
            h = self.end_conv2(F.relu(h.permute(0, 3, 2, 1)))
            return self._apply_refiner(x_in, h.permute(0, 3, 2, 1))

    def _apply_refiner(self, x_in, pred):
        """Add the zero-init high-frequency correction. No-op when disabled."""
        if self.refiner is None:
            return pred
        return pred + self.refiner(x_in, pred)

    def predict(self, batch, lap_mx=None):
        return self.forward(batch, lap_mx)

    def _post_encoder_fusion_hook(self, enc, skip_sum, skip_list):
        """No-op post-encoder hook. Subclasses override to fuse the final encoder
        output (enc) into the skip stream before the decoder. Returns the
        (possibly mutated) skip_sum, skip_list and enc."""
        return skip_sum, skip_list, enc

    def calculate_loss_without_predict(self, y_true, y_predicted, batches_seen=None,
                                       set_loss='masked_mae'):
        """Compose main + aux + robust losses.

        Always inverse_transform to raw scale (matches evaluator). Curriculum
        learning: both y_true and aux predictions must be sliced to task_level.
        """
        lf = self.get_loss_func(set_loss=set_loss)
        # Unconditional inverse_transform of both predictions and targets.
        y_true_raw = self._scaler.inverse_transform(y_true[..., :self.output_dim])
        y_pred_raw = self._scaler.inverse_transform(y_predicted[..., :self.output_dim])

        # Spatial mixup: mix y_true with the same (lam, perm) used on the input x.
        if self.use_mixup and self.training and self._mixup_lam is not None and self._mixup_perm is not None:
            lam = self._mixup_lam
            perm = self._mixup_perm
            y_true_raw = lam * y_true_raw + (1 - lam) * y_true_raw[perm]

        if self.training:
            if (batches_seen is not None
                    and batches_seen % self.step_size == 0
                    and self.task_level < self.output_window):
                self.task_level += 1
                self._logger.info(
                    'Training: task_level increase from {} to {}'.format(
                        self.task_level - 1, self.task_level))
                self._logger.info('Current batches_seen is {}'.format(batches_seen))
            if self.use_curriculum_learning:
                y_true_raw = y_true_raw[:, :self.task_level, :, :]
                y_pred_raw = y_pred_raw[:, :self.task_level, :, :]

        # ---- Main loss ----
        if self.use_mape_hybrid and self.use_horizon_loss:
            # Horizon emphasis + guarded-MAPE composed in one term
            # (no double-counting MAE — MAE is replaced by horizon_weighted_mae).
            main_loss = horizon_weighted_mape_hybrid(
                y_pred_raw, y_true_raw, alpha=self.horizon_alpha,
                lambda_mape=self.mape_lambda, eps=self.mape_eps)
        elif self.use_mape_hybrid:
            # MAE + (guarded) MAPE hybrid: jointly minimises absolute and relative error.
            main_loss = mape_hybrid_loss(
                y_pred_raw, y_true_raw, lambda_mape=self.mape_lambda, eps=self.mape_eps)
        elif self.use_horizon_loss:
            main_loss = horizon_weighted_mae(y_pred_raw, y_true_raw, alpha=self.horizon_alpha)
        else:
            main_loss = lf(y_pred_raw, y_true_raw)

        # ---- Aux multi-scale loss (head_3 + head_6 mean-pool MAE) ----
        aux_loss = None
        if self.use_multi_scale and self._last_decoder_outputs is not None:
            outs = self._last_decoder_outputs
            aux_terms = []
            # head_3: (B, 3, T, N) -> mean over channel -> (B, 1, T, N) -> (B, T, N, 1)
            h3 = outs['head_3'].mean(dim=1, keepdim=True).permute(0, 2, 3, 1)
            h6 = outs['head_6'].mean(dim=1, keepdim=True).permute(0, 2, 3, 1)
            if self._scaler is not None:
                h3 = self._scaler.inverse_transform(h3)
                h6 = self._scaler.inverse_transform(h6)
            # CRITICAL: align aux T-dim with y_true_raw's task_level slice.
            # Without this, post-epoch-0 (task_level=2) crashes with shape mismatch.
            cur_T = y_true_raw.shape[1]
            if h3.shape[1] != cur_T:
                h3 = h3[:, :cur_T, :, :]
            if h6.shape[1] != cur_T:
                h6 = h6[:, :cur_T, :, :]
            aux_terms.append(torch.abs(h3 - y_true_raw).mean())
            aux_terms.append(torch.abs(h6 - y_true_raw).mean())
            aux_loss = sum(aux_terms)

        # ---- Pseudo-Huber robust loss on main prediction ----
        robust_loss = None
        if self.use_robust_loss:
            robust_loss = pseudo_huber(y_pred_raw, y_true_raw, beta=self.robust_loss_beta)

        # ---- Hard-example weighted MAE (focus on the pooled-MAE tail) ----
        hard_loss = None
        if self.use_hard_weight:
            hard_loss = hard_example_weighted_mae(
                y_pred_raw, y_true_raw, topk_ratio=self.hard_topk, boost=self.hard_boost)

        # ---- Spectral alignment: shape-only, full-horizon only ----
        spec_loss = None
        if self.use_spectral_loss and y_pred_raw.shape[1] == self.output_window:
            spec_loss = spectral_alignment_loss(y_pred_raw, y_true_raw)
            if self.training and (batches_seen is None or batches_seen % self.step_size == 0):
                self._logger.info('spectral_loss=%.6f lambda=%.2f',
                                  spec_loss.item(), self.spectral_lambda)

        total = main_loss
        if aux_loss is not None:
            total = total + self.aux_loss_weight * aux_loss
        if robust_loss is not None:
            total = total + self.robust_loss_weight * robust_loss
        if hard_loss is not None:
            total = total + self.hard_loss_weight * hard_loss
        if spec_loss is not None:
            total = total + self.spectral_lambda * spec_loss
        return total

    # ---------------- EMA shadow model (used by executor wiring) ----------------

    def _init_ema_shadow(self):
        """Build the EMA shadow model as a frozen deepcopy of `self`.

        Called lazily after the first forward (so all child modules are
        constructed and the live model is on the correct device). Skipped if
        use_ema=False or already initialized.
        """
        if self._ema_initialized or not self.use_ema:
            return
        self._ema_model = copy.deepcopy(self)
        self._ema_model.eval()
        for p in self._ema_model.parameters():
            p.requires_grad_(False)
        # The refiner is deliberately NOT exponential-averaged. It is a small,
        # directly-trained correction, and EMA (decay 0.999) would lag it into
        # irrelevance. Share the live module across both models instead.
        if self.refiner is not None:
            self._ema_model.refiner = self.refiner
        self._ema_initialized = True

    def update_ema(self):
        """Update EMA shadow weights: p_ema = decay*p_ema + (1-decay)*p.

        Called by the training loop after each optimizer.step(). No-op if
        use_ema=False or _ema_model is not yet initialized.
        """
        if not self.use_ema or self._ema_model is None:
            return
        with torch.no_grad():
            for p_ema, p in zip(self._ema_model.parameters(), self.parameters()):
                if p_ema is p:
                    # Shared module (the refiner). Blending a tensor into itself
                    # with these coefficients would silently decay it every step.
                    continue
                p_ema.data.mul_(self._ema_decay).add_(p.data, alpha=1.0 - self._ema_decay)
            for b_ema, b in zip(self._ema_model.buffers(), self.buffers()):
                b_ema.data.copy_(b.data)

    def predict_with_ema(self, batch, lap_mx=None):
        """Predict using EMA shadow weights (for evaluation under use_ema=True).

        Falls back to live model if EMA is disabled or not yet initialized.
        """
        if self._ema_model is not None:
            return self._ema_model.forward(batch, lap_mx=lap_mx)
        return self.forward(batch, lap_mx=lap_mx)