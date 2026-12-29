"""Evaluate a saved PACER checkpoint with the native LibCity pipeline.

Runs the executor's test-set evaluation (config ``mode: average`` ->
12-step / single-step masked metrics as configured) on any checkpoint produced
by a training run.

EMA note: checkpoints carry a ``_ema_model.*`` submodule (evaluation uses
``predict_with_ema``). That submodule must be materialised via
``_init_ema_shadow()`` BEFORE ``load_state_dict``, otherwise every EMA weight is
silently dropped and the evaluation falls back to the non-EMA live weights.

Usage:
    python scripts/eval_ckpt.py --config configs/PeMS04_s1 --dataset PeMS04 \
        --model PACER --exp-id pacer_s1 \
        --ckpt libcity/cache/pacer_s1/model_cache/PACER_PeMS04.m \
        --gpu 0
"""
import os
import sys
import json
import argparse

import numpy as np

# NumPy 1.24+ removed np.float/np.int/np.bool; shim needed by tslearn.
# Must run BEFORE any libcity import.
for _attr in ('float', 'int', 'bool', 'object', 'long'):
    if not hasattr(np, _attr):
        setattr(np, _attr, float if _attr == 'float' else getattr(np, f'{_attr}64', None))

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from libcity.config import ConfigParser
from libcity.data.utils import get_dataset
from libcity.utils import get_model, get_executor, get_logger


def _load_state_dict(ckpt_path):
    """Checkpoint may be {'model_state_dict': sd}, or an (sd, opt) tuple."""
    obj = torch.load(ckpt_path, map_location='cpu')
    if isinstance(obj, (tuple, list)):
        obj = obj[0]
    if isinstance(obj, dict) and 'model_state_dict' in obj:
        obj = obj['model_state_dict']
    return obj


def run_one(tag, model_name, dataset, config_file, exp_id, ckpt_path, gpu):
    print(f"\n{'=' * 70}\n[{tag}] model={model_name} config={config_file}\n"
          f"  ckpt={ckpt_path}\n{'=' * 70}")

    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    other_args = {
        'exp_id': exp_id,
        'gpu_id': [gpu],
        'saved_model': True,
        'train': False,
    }
    config = ConfigParser(
        task='traffic_state_pred', model=model_name, dataset=dataset,
        config_file=config_file, saved_model=True, train=False,
        other_args=other_args,
    )
    get_logger(config)
    dataset_obj = get_dataset(config)
    train_data, valid_data, test_data = dataset_obj.get_data()
    data_feature = dataset_obj.get_data_feature()

    model = get_model(config, data_feature)
    executor = get_executor(config, model)   # moves to device, sets lap_mx

    # Materialise the EMA shadow submodule BEFORE loading so `_ema_model.*`
    # weights have somewhere to land.
    if getattr(model, 'use_ema', False):
        model._init_ema_shadow()
        assert model._ema_model is not None, 'EMA shadow failed to init'
    else:
        raise RuntimeError('use_ema is False -- config/ckpt mismatch')

    sd = _load_state_dict(ckpt_path)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [k for k in missing if not k.startswith('_ema_model._ema_model.')]
    ema_loaded = [k for k in sd if k.startswith('_ema_model.')
                  and not k.startswith('_ema_model._ema_model.')]
    ema_hit = [k for k in ema_loaded if k not in unexpected]
    print(f'  load: ema_keys={len(ema_loaded)} ema_loaded={len(ema_hit)} '
          f'real_missing={len(real_missing)}')
    if real_missing:
        print(f'  real_missing[:5]={real_missing[:5]}')
    if ema_loaded and len(ema_hit) != len(ema_loaded):
        raise RuntimeError('EMA weights did not all load -- aborting')

    # executor.evaluate -> evaluator.save_result returns a pandas DataFrame
    # (rows = horizons; last row under `masked_MAE` is the configured metric).
    df = executor.evaluate(test_data)
    masked_mae = float(df['masked_MAE'].iloc[-1])
    masked_rmse = float(df['masked_RMSE'].iloc[-1])
    masked_mape = float(df['masked_MAPE'].iloc[-1])
    print(f'\n[{tag}] RESULT  masked_MAE@last={masked_mae:.4f}  '
          f'masked_RMSE@last={masked_rmse:.4f}  masked_MAPE@last={masked_mape:.6f}')
    return {
        'tag': tag, 'model': model_name, 'dataset': dataset,
        'config': config_file, 'exp_id': exp_id, 'ckpt': ckpt_path,
        'masked_MAE@last': masked_mae, 'masked_RMSE@last': masked_rmse,
        'masked_MAPE@last': masked_mape,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--model', type=str, default='PACER')
    ap.add_argument('--dataset', type=str, default='PeMS04')
    ap.add_argument('--config', type=str, required=True)
    ap.add_argument('--exp-id', type=str, required=True)
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--tag', type=str, default=None)
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()

    r = run_one(args.tag or args.exp_id, args.model, args.dataset, args.config,
                args.exp_id, args.ckpt, args.gpu)
    out = args.out or f'eval_{args.exp_id}.json'
    with open(out, 'w') as f:
        json.dump([r], f, indent=2, default=str)
    print(f'written to {out}')


if __name__ == '__main__':
    main()
