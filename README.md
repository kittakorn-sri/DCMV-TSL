# DCMV: Dual-Clock Motion Vectors for Thai Sign Language Recognition

Code and data splits for the paper

> K. Sriwanna and T. Thanavanich, "Dual-clock motion vectors for speed-robust, signer-independent Thai sign language recognition," submitted to *Image and Vision Computing*.

DCMV summarizes each sign clip as a fixed-size tensor of *K* segment-level vectors per joint: the displacement of the joint across the segment and its bone vector at the segment start. Segments are cut by two clocks: a **time clock** (segments of equal duration) and a **motion clock** (segments with equal amounts of arm motion). Each clock feeds a small GCN–Transformer, and their softmax outputs are averaged with that of a raw-keypoint stream.

## Dataset

The experiments use **TSL-ONE-S** (184 glosses, 29 signers, 4,152 clips):

> J. Chalotonpised, W.-H. Chen, W. Vijitkunsawat, Y.-C. Lin, "TSL-ONE-S: A real-world Thai sign language dataset with deep learning benchmarks," *IEEE Access*, vol. 14, pp. 37845–37870, 2026. doi:10.1109/ACCESS.2026.3670970

The dataset is **not** redistributed here. Obtain it from its authors and place it under `data/` (see below). This repository provides only the clip-level split files.

## Requirements

- Python ≥ 3.10, PyTorch ≥ 2.0 (CUDA recommended)
- `pip install -r requirements.txt`
- [SPOTER](https://github.com/maty-bohacek/spoter) (data loader, normalization and the SPOTER baseline)
- [sl-hwgat](https://github.com/suvajit-patra/sl-hwgat) (only for the HWGAT baseline)

## Directory layout

```
TSL-ONE/                      # working directory
├── data/
│   ├── tsl_one_s_dataset.json, tsl_one_s_id_to_label.json, TSL-ONE-Pose/   # from TSL-ONE-S
│   ├── csv/                  # official split, created by prepare_tsl_spoter.py
│   └── splits/               # signer_f0..f4, region_f0..f4 (provided in this repo)
├── spoter/                   # clone of SPOTER, patched by patch_spoter.py
├── sl-hwgat/                 # optional, for HWGAT
└── *.py, *.sh                # files from this repository
```

## Usage

```bash
# 1) Setup
git clone https://github.com/maty-bohacek/spoter.git
cd spoter && python ../patch_spoter.py && cd ..
python prepare_tsl_spoter.py --json data/tsl_one_s_dataset.json ...   # see the header of the script
python make_splits.py           # optional: data/splits/ is already provided

# 2) Train DCMV (three streams) on one split
bash run_dcmv.sh signer_f0           # or official, region_f2, ...; optional seed: bash run_dcmv.sh official 3
#    a single stream can also be trained directly, e.g. the time-clock stream:
#    MODEL=gcn_transformer_s MOTION_K=12 SEGMENT=time MOTION_FEAT=disp_bone NORM=hwgat SEED=1 \
#      DATA=data/splits/signer_f0 TAG=_signer_f0 bash run_models.sh

# 3) All folds / baselines / ablations
python run_splits.py --dry_run                 # list jobs
python run_splits.py --parallel 4              # signer five-fold + LORO
python run_splits.py --stage seeds             # raw x3 ensemble control
bash run_official.sh                           # official split, seeds 1-5

# 4) Evaluation
python eval_ensemble.py --protocol signer      # DCMV fusion + speed tests (also: region, official)
python eval_speed.py                           # single-model speed tests
python paired_ttest.py                         # paired t-tests across seeds
python measure_cost.py                         # parameters, FLOPs, latency (Table 5)
python per_region.py                           # per-region LORO accuracy
```

Results are written to `spoter/out-checkpoints/<experiment>/summary.json` and to the `results_*.csv` files.

## Names in the paper and in the code

The code keeps the names used when the experiments were run, so that the result folders match the paper.

| Paper | Code |
|---|---|
| Time clock / motion clock | `SEGMENT=time` / `SEGMENT=motion` |
| *K* = 12 segments | `MOTION_K=12` (`mv12t`, `mv12m` in experiment names) |
| Displacement and bone vector (dx, dy, bx, by) | `MOTION_FEAT=disp_bone` |
| Small GCN–Transformer (vector streams) | `MODEL=gcn_transformer_s` |
| GCN–Transformer (raw-keypoint stream) | `MODEL=gcn_transformer` |
| HWGAT normalization | `NORM=hwgat` (`nhwgat` in experiment names) |
| DCMV (fusion of the three streams) | `timeBs+motionBs+raw` in `eval_ensemble.py` |
| DCMV with full-size vector backbone | `timeB+motionB+raw` |
| Raw ×3 ensemble control | `raw+raw2+raw3` (seeds 1, 2, 3) |
| Speed test A (uniform tempo) | `warp=uniform`, `level` = *s* |
| Speed test B (rhythm) | `warp=fastslow`, `slowfast`, `random`, `level` = *r* |

Example: `tsl_gcn_transformer_s_mv12t_disp_bone_nhwgat_s1_signer_f0` is the time-clock stream, seed 1, signer fold 0.

## Protocols

| Protocol | Folds | Description |
|---|---|---|
| Signer-independent five-fold | `signer_f0`–`signer_f4` | 29 signers split into 5 disjoint groups |
| Leave-one-region-out (LORO) | `region_f0`–`region_f4` | North, Northeast, Central, East, South |
| Official split | `data/csv` | 3,327 / 468 / 357 clips, 5 seeds |

## Files

| File | Purpose |
|---|---|
| `train_models.py` | All models, motion-vector extraction (time/motion clocks), training loop |
| `run_dcmv.sh` | Trains the three DCMV streams on one split |
| `run_models.sh` | Wrapper that trains one configuration (environment variables) |
| `run_splits.py`, `run_official.sh` | Experiment queues for the three protocols |
| `prepare_tsl_spoter.py`, `make_splits.py` | Data conversion and split generation |
| `eval_ensemble.py`, `eval_speed.py` | Stream fusion and speed-perturbation tests |
| `paired_ttest.py`, `per_region.py`, `measure_cost.py` | Statistics, per-region results, cost |
| `analyze_motion.py` | Exploratory analysis of motion segmentation |
| `figures/` | Scripts for the figures in the paper |

Code comments are partly in Thai.

## Citation

```bibtex
@article{sriwanna2026dcmv,
  title   = {Dual-clock motion vectors for speed-robust, signer-independent Thai sign language recognition},
  author  = {Sriwanna, Kittakorn and Thanavanich, Thanawut},
  journal = {Image and Vision Computing},
  note    = {Under review},
  year    = {2026}
}
```

## License

MIT License (see `LICENSE`). SPOTER, sl-hwgat and TSL-ONE-S are subject to their own licenses.
