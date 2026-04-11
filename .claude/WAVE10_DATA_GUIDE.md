# WAVE 10 WARDOG — Data + Training Guide

**Wave**: 10 (WARDOG — counter-UAV / drone-defense stack)
**Modules**: 33 dog-codenamed projects at `/mnt/forge-data/modules/10_wave10_wardogs/project_*`
**Demo**: Shenzhen Robot Fair, **2026-04-23 → 04-24** (13 days out)
**Base model rule**: YOLO26 **l** (51MB) or **x** (114MB) — NOT nano. GPU server has the capacity.
**YOLO26 weights**: `/mnt/forge-data/models/yolo26/{n,s,m,l,x}.pt`

---

## ⚠️ ACTIVE: NIGHTHAWK MEGA DATASET IS BUILDING

NIGHTHAWK HiRes mega dataset is running on **GPUs 2-7** for several days. See `.claude/NIGHTHAWK_NOTICE.md` for full details.

**Rule**: use GPUs **0 or 1** only for W10 training until NIGHTHAWK completion (flag: `/mnt/train-data/datasets/nighthawk_mega_highres/DONE.flag`).

---

## Primary training data (what's on disk RIGHT NOW)

| Dataset | Path | Size | Notes |
|---|---|---|---|
| **VisDrone-DET** | `/mnt/train-data/datasets/visdrone/yolo/` | 8.6K imgs | YOLO format, all detection modules |
| **DroneVehicle** | `/mnt/forge-data/shared_infra/datasets/dronevehicle_night/` | 34K | night reference |
| **DUT Anti-UAV** | `/mnt/train-data/datasets/dut_anti_uav/{train,val,test}/img/` | 10K | train 5.2K / val 2.6K / test 2.2K |
| **LAT-BirdDrone** | `/mnt/forge-data/shared_infra/datasets/lat_birddrone/` | 145K | bird vs drone classifier |
| **SERAPHIM** | `/mnt/forge-data/datasets/uav_detection/seraphim/` | 83K | YOLO bboxes |
| **Baidu UAV** | `/mnt/train-data/datasets/uav_dataset_baidu/` | 14.7K | YOLO |
| **scidb_tir_rgb_uav** | `/mnt/train-data/datasets/scidb_tir_rgb_uav/` | 1.2K | paired TIR+RGB |
| **LLVIP** | `/mnt/train-data/datasets/llvip/` | 62K | RGB+IR pairs (pedestrian, not flying — skip for detection) |
| **VEDAI** | `/mnt/train-data/datasets/vedai/` | — | aerial vehicles |
| **SAR ship combined** | `/mnt/forge-data/shared_infra/datasets/sar_ship_combined_11k/` | 11K | SAR (maritime) |
| **COCO** | `/mnt/forge-data/datasets/coco/` | 5K val | general pretrain |

### Shared W1-W9 assets (read-only)
- `/mnt/forge-data/datasets/DATA_REGISTRY.md` — canonical catalog for every shared dataset

---

## 🚫 Deferred to Shenzhen (do NOT try to download now)

These failed on current connection (dead sites, password gates, GDrive throttles, Baidu Pan). They will land on the Mac via Shenzhen fast link and be rsynced to server on Apr 23+:

- **UAVDT**, **UAVid**, **UAVDark135**, **Anti-UAV benchmark**
- **IndraEye**, **MAFS**, **UDD6**
- **MM-UAV Tri-Modal**, **AWMM-100K**, **CST Anti-UAV**, **EV-UAV**
- **MMOT 125-seq**, **UAV-Anti-UAV 1810 videos**
- Plus ~600 GB of Baidu Pan queued downloads

**Target**: +250K new flying RGB source frames → NIGHTHAWK mega pool grows to ~550K source / ~2.75M augmented.

If your module needs one of these datasets, **synthesize a bridge from what's already on disk** (CUT augmentation, SAM3 masks, COCO detections) until the real data lands. Do NOT block on missing data.

---

## CUDA / shared infrastructure

- **Python 3.11** + **torch==2.8 cu128** (NEVER let uv install default; it pulls cu13 which breaks everything)
- **Shared kernels**: `/mnt/forge-data/shared_infra/cuda_extensions/` — import via `anima_cuda_infra` wheel
- **Bootstrap**: `bash /mnt/forge-data/shared_infra/bootstrap_module.sh .` in your module dir
- **Full kernel catalog + speedups**: see `.claude/MAP.md`

---

## Training standards (MANDATORY — see ~/.claude/rules/training_standards.md)

1. **Config-driven** — ALL hyperparameters in `configs/*.toml`, no hardcoded values
2. **Auto batch size** — run `scripts/find_batch_size.py --target 0.65` before training (target 60-70% VRAM, hard cap 80%)
3. **Checkpointing** — every N steps (not epochs), keep top 2 + `best.pth`
4. **Smoke test resume** — verify save+reload+resume before the real run
5. **Crash protection** — always `nohup ... > logfile 2>&1 & disown`, log to `/mnt/artifacts-datai/logs/project_<module>/`
6. **NaN detection + early stopping** (patience 20)
7. **Warmup + cosine LR**, resume-aware scheduler
8. **Export pipeline**: pth → safetensors → ONNX → TRT (fp16+fp32) → HF push to `ilessio-aiflowlab/<module>`

---

## Venv

```bash
cd /mnt/forge-data/modules/10_wave10_wardogs/project_<name>
uv venv .venv --python python3.11
unset PYTHONPATH
export PYTHONPATH=""
uv sync --extra training     # pulls torch cu128 pinned, transformers, ultralytics, etc.
```

**Never** share venvs between modules. **Never** `pip install` outside the venv.

---

## Output paths

| What | Where |
|---|---|
| Checkpoints | `/mnt/artifacts-datai/checkpoints/project_<module>/` |
| Logs | `/mnt/artifacts-datai/logs/project_<module>/` |
| Final models | `/mnt/artifacts-datai/models/project_<module>_CANONICAL/` |
| Exports (ONNX/TRT) | `/mnt/artifacts-datai/exports/project_<module>/` |
| HF push target | `ilessio-aiflowlab/project_<module>` |

---

## Commit convention

- Prefix `[PROJECT_<NAME>]` (e.g. `[PROJECT_MASTIFF]`)
- Stage only your module dir: `git add project_<name>/` — never `git add .` or `-A`
- Push to `github.com/RobotFlow-Labs/project_<name>` (already created, main branch)
