#!/usr/bin/env python
"""按 PACER 论文 grid 评测协议复算已保存的 predictions.npz。

原文 grid 协议（TrafficStateGridEvaluator + config mask_val）：
  - 逐输出通道 (inflow/outflow) 分别算 masked_MAE/MAPE/RMSE，null_val=0, mask_val=L
    （即只在 truth >= mask_val 的格点上评估）
  - 原文 task 是 6->1，报告 h=1 的通道均值
  - "mode: average" = 累积到第 i 步的 metric@i（原文只报告 i=H，这里 H=1）

用法：
  python scripts/grid_eval_protocol.py <predictions.npz> --mask-val 10 [--output-dim 2] [--name XX]

输出：论文口径 h=1 通道均值；若 >1 步还输出全步 pooled；另附 null=0（旧口径）对照。
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from libcity.model.loss import masked_mae_torch, masked_mape_torch, masked_rmse_torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--name", default=None)
    ap.add_argument("--mask-val", type=float)
    ap.add_argument("--output-dim", type=int, default=2)
    ap.add_argument("--null", type=float, default=0.0, help="附加的参考口径 null_val（默认 0.0）")
    args = ap.parse_args()

    d = np.load(args.npz)
    p = torch.from_numpy(d["prediction"]).float()  # (S,H,N,C)
    t = torch.from_numpy(d["truth"]).float()
    S, H, N, C = p.shape
    if C != args.output_dim:
        print("! prediction channels {C} != output_dim {args.output_dim} — 用通道序 0..{min(C,args.output_dim)}")
    C = min(C, args.output_dim)
    name = args.name or os.path.basename(args.npz)
    print(f"== {name}: {p.shape} ==")

    def row(tag, ph, th, mask_val):
        maes, mapes, rmses = [], [], []
        for j in range(C):
            pj, tj = ph[..., j].reshape(-1), th[..., j].reshape(-1)
            maes.append(float(masked_mae_torch(pj, tj, 0, mask_val)))
            mapes.append(float(masked_mape_torch(pj, tj, 0, mask_val)))
            rmses.append(float(masked_rmse_torch(pj, tj, 0, mask_val)))
        cov = float((th[..., 0].reshape(-1) >= mask_val).float().mean())
        print(f"  {tag}: MAE={np.mean(maes):.4f} MAPE={100*np.mean(mapes):.3f}% RMSE={np.mean(rmses):.4f}" +
              (f"  ch={['%.3f' % m for m in maes]}" if C > 1 else "") +
              f"  truth>={mask_val}覆盖={100*cov:.1f}%")
        return np.mean(maes)

    if args.mask_val is not None:
        row(f"论文口径 h=1  mask_val={args.mask_val}", p[:, 0], t[:, 0], args.mask_val)
        if H > 1:
            row(f"论文口径 h=1..{H} pooled", p, t, args.mask_val)
    if args.null is not None:
        row(f"null={args.null} 全格 h=1", p[:, 0], t[:, 0], args.null)
        if H > 1:
            row(f"null={args.null} 全格 h=1..{H} pooled", p, t, args.null)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())