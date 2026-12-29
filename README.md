# PACER

Official code for **PACER**, a single non-ensemble traffic forecasting model
with three orthogonal, config-switchable components:

| Module | Switch | Description |
|---|---|---|
| **A** — Cross-attention fusion | `use_cross` | Fuses the temporal / geographic / semantic attention branches with bidirectional spatial↔temporal cross-attention inside every encoder block. |
| **B** — Causal periodic lag anchors | `lag_anchors` | Adds strictly causal "yesterday / last week at the same time of day" input channels (e.g. `[288, 2016]` for 5-min PeMS, `[48, 336]` for 30-min grid, `[24, 168]` for 60-min grid). |
| **C** — Adaptive path router | `use_path_router` | Per-(batch, node) soft router interpolating between the masked short-range delay path and a no-delay global path over the same geo Q/V. |

The model is implemented in `libcity/model/traffic_flow_prediction/pacer.py`
(`PACER`, built on `PACERBase` and `STBackbone` in the same directory).

## Repository layout

```
PACER/
├── run_model.py                 # training / evaluation entry point
├── requirements.txt
├── configs/                     # flagship configs for the 6 datasets + PeMS04 ablations
│   ├── PeMS04_s1.json ... PeMS04_s4.json
│   ├── PeMS07_s1.json ... PeMS07_s3.json
│   ├── PeMS08_s1.json ... PeMS08_s3.json
│   ├── NYCTaxi_s1.json ... NYCTaxi_s3.json
│   ├── CHIBike_s1.json ... CHIBike_s3.json   # CHIBike flagship = no-anchor (A+C)
│   ├── T-Drive_s1.json ... T-Drive_s3.json
│   └── ablations/PeMS04_no{A,B,C}.json
├── scripts/
│   ├── eval_ckpt.py             # evaluate a saved checkpoint (EMA-aware)
│   └── grid_eval_protocol.py    # recompute grid-protocol metrics from predictions.npz
├── raw_data/                    # dataset metadata only; download raw data separately
│   └── <dataset>/config.json
└── libcity/                     # minimal runtime for PACER
    ├── cache/dataset_cache/     # small precomputed DTW matrices + pattern keys
    ├── config/                  # config parser + default JSONs
    ├── data/                    # dataset classes (lag anchors live here)
    ├── evaluator/, executor/, pipeline/, utils/
    └── model/                   # PACER, PACERBase, STBackbone, layers, loss
```

## Environment

Tested with:

- Python 3.9.25
- PyTorch 2.0.1+cu118 (CUDA 11.8), NumPy 1.26.4, Pandas 2.3.3, SciPy 1.13.1,
  scikit-learn 1.6.1, fastdtw 0.3.4, tslearn 0.5.2, tensorboard 2.21.0
- NVIDIA RTX 3090 (24 GB); PeMS04 batch 16 fits in 24 GB, PeMS07 uses batch 3

```bash
conda create -n pacer python=3.9 -y
conda activate pacer
# install a CUDA build of PyTorch 2.0.1 matching your driver first, e.g.:
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

`run_model.py` installs a small NumPy compatibility shim (`np.float`, `np.int`,
...) before importing `tslearn`. No `ray` installation is needed for training or
evaluation (Ray is only imported lazily if you call hyper-parameter search).

## Data

Raw datasets are **not** included in this repository. Download the six
LibCity atomic-format datasets from the
[public dataset release](https://drive.google.com/drive/folders/176Uogr_kty02NQcM9gB2ZT_ngulEhb0H?usp=share_link)
and place the files under `raw_data/<DATASET>/` as described in
[`raw_data/README.md`](raw_data/README.md). The `config.json` metadata files are
already included.

Small pre-computed DTW matrices (`dtw_*.npy`) and traffic-pattern keys
(`pattern_keys_kshape_*.npy`) are provided under `libcity/cache/dataset_cache/`.
The large dataset caches (`.npz`) are rebuilt automatically on the first run
(this may take a while and needs disk space).

## Training

Run from the repository root (`PACER/`). Config names are passed without the
`.json` suffix:

```bash
# PeMS04 (A+B+C flagship)
python run_model.py --task traffic_state_pred --model PACER \
  --dataset PeMS04 --config_file configs/PeMS04_s1 --exp_id pacer_pems04_s1 --gpu_id 0

# PeMS07 / PeMS08
python run_model.py --task traffic_state_pred --model PACER \
  --dataset PeMS07 --config_file configs/PeMS07_s1 --exp_id pacer_pems07_s1 --gpu_id 0
python run_model.py --task traffic_state_pred --model PACER \
  --dataset PeMS08 --config_file configs/PeMS08_s1 --exp_id pacer_pems08_s1 --gpu_id 0

# Grid datasets (6 -> 1, two channels)
python run_model.py --task traffic_state_pred --model PACER \
  --dataset NYCTaxi --config_file configs/NYCTaxi_s1 --exp_id pacer_nyctaxi_s1 --gpu_id 0
python run_model.py --task traffic_state_pred --model PACER \
  --dataset CHIBike --config_file configs/CHIBike_s1 --exp_id pacer_chibike_s1 --gpu_id 0
python run_model.py --task traffic_state_pred --model PACER \
  --dataset T-Drive --config_file configs/T-Drive_s1 --exp_id pacer_tdrive_s1 --gpu_id 0
```

Each dataset has `_s1` ... `_s3` (PeMS04 also `_s4`) configs that differ only in
`seed`. The CHIBike flagship is the **no-anchor** configuration
(`lag_anchors: []`, i.e. A+C), which is what `configs/CHIBike_s*.json` encode.
Ablation configs (`configs/ablations/PeMS04_no{A,B,C}.json`) toggle
`use_cross: false`, `lag_anchors: []` (+ `input_dim: 1`), and
`use_path_router: false`, respectively.

Training uses EMA weights for validation/test prediction (`use_ema: true`).
Checkpoints and evaluation artifacts are written under
`libcity/cache/<exp_id>/` (predictions in `evaluate_cache/*predictions.npz`).

## Evaluation protocol

- **PeMS04 / PeMS07 / PeMS08**: 12-step direct prediction with 6:2:2 split,
  `null_val=0` masked MAE/MAPE/RMSE pooled over all 12 horizons (`mode: "average"`
  in the configs; the last row of `average.csv` is the reported value). MAPE is
  reported as a percentage (×100).
- **NYCTaxi / CHIBike / T-Drive**: 6→1 prediction with 7:1:2 split, two channels
  (inflow/outflow), evaluated per channel on grid cells with
  `truth >= mask_val` (`NYCTaxi`/`T-Drive`: 10, `CHIBike`: 5) and averaged over
  the two channels. The default `TrafficStateEvaluator` CSV uses `null_val=0`
  and mixes channels, so do **not** use it for the grid paper metrics — recompute
  from the saved predictions with `scripts/grid_eval_protocol.py`:

```bash
python scripts/grid_eval_protocol.py \
  libcity/cache/<exp_id>/evaluate_cache/<timestamp>_PACER_NYCTaxi_predictions.npz \
  --mask-val 10 --output-dim 2
```

To evaluate a specific checkpoint without retraining:

```bash
python scripts/eval_ckpt.py --config configs/PeMS04_s1 --dataset PeMS04 \
  --exp-id <exp_id> --ckpt libcity/cache/<exp_id>/model_cache/PACER_PeMS04.m
```

### Reproducibility notes

- Every packaged flagship config was checked against the effective config in
  the original training logs; all hyperparameters match (the only cleanups are
  removing the machine-specific `gpu_id`, and `T-Drive_s1` keeps the logged
  `batch_size: 8`).
- Code-level defaults used by the model: `use_cross=True` when key absent,
  `ema_decay=0.999`, router `hidden=16`, router node embedding dim `8`
  (near-neutral init: last-layer weight std 0.01, bias −6); `T-Drive` seeds 2–3
  use `batch_size: 4`.
- Enabled training components (all explicit in configs unless noted): Huber
  (δ=2) loss on inverse-transformed values, horizon-weighted MAE
  (`horizon_alpha=0.3`), pseudo-Huber robust term (`beta=0.05`,
  `weight=0.05`), EMA (`use_ema: true`, decay 0.999 in code), DropPath 0.3,
  pre-LN, curriculum `task_level`, cosine LR with warmup 5 / `eta_min=1e-4`,
  weight decay 0.04, gradient clip 5, bidirectional adjacency, and random
  Laplacian-PE sign flip. Extra optional branches in the source (multi-scale
  decoder, mixup, spectral loss, post-fusion head, refiner, SAM/consistency)
  are off by default and unused by the flagship configs.
- `CHIBike` uses the no-anchor configuration (`lag_anchors: []`, module B
  disabled) for all three seeds.
- In PeMS `average.csv`, the unmasked `MAPE` column is `inf` by construction
  (zero-flow entries); read `masked_MAE` / `masked_MAPE` / `masked_RMSE`
  instead, with `masked_MAPE` as a fraction (×100 for percent). Grid CSV rows
  are standard `null_val=0` metrics — use `grid_eval_protocol.py` for the
  paper's `mask_val` protocol.
- Seeds are fixed (`seed` config, `cudnn.deterministic=True`); exact decimals
  can still differ slightly across GPU/CUDA/driver versions.

## Main results

12-step pooled masked MAE (PeMS, mean ± std over seeds) and paper-protocol MAE
(grid, 6→1 + `mask_val`, mean ± std over seeds):

| Dataset | Task | PACER (mean ± std) | Seeds |
|---|---|---|---|
| PeMS04 | 12→12 | **17.859 ± 0.044** | 4 |
| PeMS07 | 12→12 | **18.148 ± 0.089** | 3 |
| PeMS08 | 12→12 | **12.732 ± 0.030** | 3 |
| NYCTaxi | 6→1 | **12.130 ± 0.027** | 3 |
| CHIBike | 6→1 | **3.812 ± 0.028** | 3 |
| T-Drive | 6→1 | **16.501 ± 0.273** | 3 |

## Acknowledgements and license

The training and evaluation pipeline takes reference from the
[PDFormer](https://github.com/NickHan-cs/PDFormer) codebase (AAAI 2023).
This implementation uses a minimal runtime derived from the
[LibCity](https://github.com/LibCity/Bigscity-LibCity) framework. The repository
is released under the MIT License (see `LICENSE`).

If you use this code, please cite:

```
@inproceedings{libcity,
  author={Jingyuan Wang and Jiawei Jiang and Wenjun Jiang and Chao Li and Wayne Xin Zhao},
  title={LibCity: An Open Library for Traffic Prediction},
  booktitle={SIGSPATIAL/GIS},
  pages={145--148},
  year={2021}
}
```
