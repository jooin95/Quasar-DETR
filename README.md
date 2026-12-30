# Quasar-DETR

Official code for **Quasar-DETR: Local–Global Context Fusion and a Static Query Budget for Tiny Object Detection in Aerial Images**

In Joo, Hyoseok Oh, Carson Leung, and Kwan-Hee Yoo
Chungbuk National University · University of Manitoba

Quasar-DETR is built on [Dome-DETR](https://github.com/RicePasteM/Dome-DETR)-S. It keeps the HGNetv2-B0 backbone, the hybrid encoder,
the three-layer D-FINE decoder and the density machinery (DeFE, MWAS), and changes two parts:

- **s4R-G** (`quasar_code/s4rg_patch.py`): a zero-initialized residual branch on the stride-4 fused feature. Its hidden channels are modulated by a
  global vector of the stride-32 memory, so every stride-4 position receives scene context at linear cost
  (+156,544 parameters, +4.26 GMACs).
- **Static query budget (SQB)**, in place of PAQI: a fixed top-K of the encoder's candidates with a learned overlap decay
  (K = 1,046 from a pool of 1,500 on AI-TOD-v2; K = min(1,046, 500) = 500 with Dome-DETR's VisDrone configuration). Every image gets the
  same (B, K) query tensor, so inference runs in batches.

All models in this repository, the baseline included, realize MWAS as a mask over all windows (`quasar_code/src/zoo/dome/mwas_a1.py`),
which is evaluation-equivalent to the released gather.

## Results

**AI-TOD-v2 test.** Our models are trained on trainval (means of two seeds, stage-2 checkpoints). Latency: one RTX A5000, fp32,
800 × 800, batch size 1, model and post-processing, median over 200 batches after 50 warm-up batches.

| Model | AP | AP50 | AP75 | AP_vt | AP_t | GMACs | ms / image |
|---|---|---|---|---|---|---|---|
| Dome-DETR-S, released weights, our evaluator | 31.73 | 65.61 | 26.76 | 17.67 | 32.05 | 87.09* | 83.77 |
| Dome-DETR-S, released weights + SQB | 31.83 | – | – | 17.87 | – | 87.09* | 40.86 |
| Baseline: Dome-DETR-S + SQB, our training | 32.28 | 66.56 | 27.61 | 16.41 | 32.23 | 87.09 | 39.60 |
| **Quasar-DETR** | **32.72** | **66.67** | **28.13** | **17.83** | **33.12** | 91.35 | 43.05 |

\*Our count of the architecture in its static realization (MWAS on all windows, K = 1,046).

**VisDrone val** (trained on train, stage 2, seed 0 / seed 1): baseline 35.36 / 35.52, Quasar-DETR 36.13 / 35.92.

Parameters at inference: 13,168,812 (baseline) and 13,325,356 (Quasar-DETR).

## Installation

The code is in `quasar_code/`. Run every command below from that folder; all paths in this README are relative to it.

```bash
cd quasar_code
pip install -r requirements.txt
```

The model reads the HGNetv2-B0 ImageNet weights released with D-FINE whenever it is built, for training and for evaluation.
Download them before the first run:

```bash
mkdir -p weight/hgnetv2
wget -P weight/hgnetv2 https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B0_stage1.pth
```

## Data

```
dataset/
  AI-TOD-v2/
    images/train/  images/val/  images/test/  images/trainval/
    annotations/aitodv2_train.json  aitodv2_val.json  aitodv2_test.json  aitodv2_trainval_merged.json
  VisDrone/
    VisDrone2019-DET-train/images/  VisDrone2019-DET-val/images/
    annotations/VisDrone2019-DET_train_coco.json  VisDrone2019-DET_val_coco.json
```

`python make_trainval.py` builds `images/trainval/` (links to the train and val images) and
`annotations/aitodv2_trainval_merged.json` (train and val annotations merged), which the trainval configs use.

Paths are set in `configs/dataset/*.yml`, `configs/dome/Dome-S-AITOD-tv16_*.yml`, `configs/dome/Dome-S-VisDrone-*.yml` and in the
defaults at the top of `eval_test.py` and `eval_vd.py`.

## Training

Six GPUs with two images each (batch 12), 160 epochs (120 with augmentation, 40 without), bf16 mixed precision from the first epoch.
`ARM=quasar` trains Quasar-DETR and `ARM=ctrl` the baseline; `SEED=0` or `1`.

```bash
export DOME_DQR=on DOME_DQR_K=1046 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# AI-TOD-v2 trainval
ARM=quasar SEED=0 PREC_SWITCH_EP=0 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  torchrun --nproc_per_node=6 --master_port=29746 run_train_tv16.py

# VisDrone train
ARM=quasar SEED=0 PREC_SWITCH_EP=0 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  torchrun --nproc_per_node=6 --master_port=29747 run_train_vd.py
```

Checkpoints go to the config's `output_dir` (for example `output/dome_s_aitod_tv16_quasar_s0`). To resume, add
`RESUME=<output_dir>/last.pth`.

**Stage 2 on trainval.** At epoch 120 the solver starts stage 2 from `best_stg1.pth`, the stage-1 checkpoint with the best validation AP.
Trainval has no held-out split, so in the paper both models start stage 2 from epoch 119: once `checkpoint0119.pth` is written, stop the
run, copy `checkpoint0119.pth` to `best_stg1.pth`, move any `best_stg2.pth` of the interrupted stage 2 aside, and resume with
`RESUME=<output_dir>/checkpoint0119.pth`. VisDrone uses the solver's own rule.

## Evaluation

Single process, batch size 4, EMA weights, strict loading.

```bash
export DOME_DQR=on DOME_DQR_K=1046

# AI-TOD-v2 test
ARM=quasar SEED=0 PREC_SWITCH_EP=0 LN=run_train_tv16.py BS=4 TAG=quasar_s0 \
  CK=output/dome_s_aitod_tv16_quasar_s0/best_stg2.pth CUDA_VISIBLE_DEVICES=0 python3 -u eval_test.py

# VisDrone val
ARM=quasar SEED=0 PREC_SWITCH_EP=0 LN=run_train_vd.py BS=4 TAG=vd_quasar_s0 \
  CK=output/dome_s_visdrone_quasar_s0/best_stg2.pth CUDA_VISIBLE_DEVICES=0 python3 -u eval_vd.py
```

To remove the density machinery at inference (no retraining), add
`PATCH=combo_defe_patch:patch_all_defe DOME_MWAS_OFF=1` for Quasar-DETR or `PATCH=defe_off:patch_defe_off DOME_MWAS_OFF=1` for the
baseline.

## Compute, latency and the released weights

- `flops_account.py`, `gen_macs.py`: GMACs (convolutions, linear layers and multi-head attention).
- `timing.py`, `timing2.py`: latency (set `CFG` and `CK`; by default batch sizes 1, 4 and 8, median over 200 batches after 50 warm-up
  batches).
- `conv_official.py`, `eval_official.py`: a released Dome-DETR-S checkpoint converted for strict loading in this code, and its
  evaluation (run with `DOME_DQR=off`).

Comments and log messages in the code are partly in Korean.

## Acknowledgments

This code is based on [Dome-DETR](https://github.com/RicePasteM/Dome-DETR), [D-FINE](https://github.com/Peterande/D-FINE) and
[RT-DETR](https://github.com/lyuwenyu/RT-DETR).

This work was supported by the Innovative Human Resource Development for Local Intellectualization program through the Institute of
Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT)
(IITP-2026-RS-2020-II201462), and by Chungbuk National University Glocal30 project (2025).

## License

Apache License 2.0, as Dome-DETR. See `LICENSE` and `NOTICE`.

## Citation

To be added.
