## 1. Environment

Use Python 3.12 and a CUDA-capable machine. The reference environment is RTX 4090, PyTorch 2.5.1, CUDA 12.4, cuDNN 9.1.0. Install the official CUDA 12.4 PyTorch wheels first; confirm the cuDNN version reported at runtime.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.is_available())"
python -m pytest -q
python scripts/smoke.py
```

## 2. Data preparation

Acquire the official ISIC challenge Task 1 segmentation images and ground-truth masks under their applicable terms. Do not include them in Git unless redistribution is authorized. Organize data as:

```text
data/ISIC-2017/train/images/ISIC_....jpg
data/ISIC-2017/train/masks/ISIC_..._segmentation.png
data/ISIC-2017/val/{images,masks}/...
data/ISIC-2017/test/{images,masks}/...
data/ISIC-2018/{train,val,test}/{images,masks}/...
```

`manifest.csv` contains `dataset,split,image_id,image,mask`. Use the predefined split memberships; the script does not create new test splits. Counts are verified against the expected totals (2000/150/600 and 2594/100/1000). 

```bash
python scripts/make_manifest.py --root data --out data/manifest.csv
python run.py audit --manifest data/manifest.csv
```

The audit checks identifier overlap across datasets and rejects repeated identifiers within a dataset. It is not a content-hash or patient-level duplicate audit. For reproducibility, preserve the manifest (with paths suitably redacted) and the `split_ids.json` created per run.

## 3. Run one full experiment

```bash
python run.py train --manifest data/manifest.csv --dataset ISIC-2017 --seed 42 --out runs/isic17_seed42
python run.py evaluate --manifest data/manifest.csv --dataset ISIC-2017 --checkpoint runs/isic17_seed42/best.pt --split val --out runs/isic17_seed42/val
python run.py evaluate --manifest data/manifest.csv --dataset ISIC-2017 --checkpoint runs/isic17_seed42/best.pt --split test --out runs/isic17_seed42/test --save-prob
python scripts/compare.py --table 8 --model Proposed --summary runs/isic17_seed42/test/summary.json
```

Run with `ISIC-2018` for the second benchmark. Settings in `configs/paper.yaml` are recorded in each run. `--set key=value` overrides an individual setting. Use a fresh output folder per run. Do not select hyperparameters using test scores.

Outputs include `best.pt` (best native validation DSC), `last.pt`, `ssl.pt`, `history.json`, `config.json`, `split_ids.json`, `per_image.csv`, `summary.json`, `masks/`, `overlays/`, and optionally compressed probability maps. Training durations exclude validation; SSL time is separate. There is no automatic resume command. The checkpoint format assumes trusted local checkpoints.

## 4. Full suites

Run each command for each dataset, changing `--dataset`. These are long GPU experiments.

```bash
python scripts/experiments.py --manifest data/manifest.csv --dataset ISIC-2017 --suite main
python scripts/experiments.py --manifest data/manifest.csv --dataset ISIC-2017 --suite cv
python scripts/experiments.py --manifest data/manifest.csv --dataset ISIC-2017 --suite attention
python scripts/experiments.py --manifest data/manifest.csv --dataset ISIC-2017 --suite architecture
```

Main uses seeds 42, 123, 2024; CV uses five folds of training images only and seed 42 (fold memberships are predefined and recorded per run). SSL starts from scratch per fold. Attention suite evaluates validation; architecture suite evaluates both validation and test. For Table 12, train `--set ssl=false` and `--set ssl=true` as separate full models and evaluate both on test. Use the same model selection and aggregation protocol for every comparison. For Table 16 use validation unless another split is specified.

To aggregate independently measured seed/fold scores:

```bash
python run.py aggregate --scores runs/ISIC-2017/cv/proposed/fold*/val/per_image.csv --out runs/table13_isic17.csv
```

Shell wildcard expansion above is for Bash; on PowerShell supply explicit paths. This command reports sample SD across file means, distinct from per-image sample SD.

## 5. Baselines and statistical analysis

Obtain the FAT-Net, TMU-Net, Swin-Unet, HiFormer-B and AD-LA Former implementations and record commit hashes and licenses. Implement one adapter per model following `docs/BASELINES.md`. Copy and fill `configs/baseline_registry.example.json` as `configs/baselines.json`, then run:

```bash
python scripts/experiments.py --manifest data/manifest.csv --dataset ISIC-2017 --suite baselines --baseline-config configs/baselines.json
```

The following examples use one CSV per model for brevity; pass all three seed files per model for the seed-averaged paired protocol. Repeat `--baseline NAME CSV...` for **all five** baselines to reproduce the Holm family.

```bash
python run.py paired --proposed runs/proposed/test/per_image.csv --baseline FAT-Net runs/fatnet/test/per_image.csv --out runs/paired.csv
python run.py subgroups --proposed runs/proposed/test/per_image.csv --baseline runs/fatnet/test/per_image.csv --out runs/subgroups.csv
```

Paths in these two examples are schematic: replace them with actual output paths. Subgroup analysis uses the ground-truth lesion area and convex-hull solidity, then computes statistics directly from the per-image scores. Use all model runs and identical image IDs. Tables 14 and 18 should be derived from the same per-image aggregation if compared mathematically.

## 6. Profiling and figures

```bash
python run.py benchmark --checkpoint runs/isic17_seed42/best.pt --out runs/profile.json
python run.py curves --probabilities runs/isic17_seed42/test/probabilities --out runs/curves
python run.py ring --csv runs/validation_metrics.csv --metric hd95 --out runs/hd95.png
```

The ring input CSV must contain `model,dsc,iou,hd95` and the six model names in Table 7. Populate it from the validation summaries. HD95 chart uses 0–12 with angles `270*HD95/12`; overlap metrics use 70–100. Out-of-range metrics cause an explicit error; change the chart scale rather than clipping them. Pooled native-resolution ROC/PR may require very large RAM; use an exact external-sort or explicitly documented approximation if necessary. The curve command uses trapezoidal PR-AUC, not average precision.

GPU profiling uses 50 warm-ups and 200 timed forward passes at batch size 1, synchronized CUDA, AMP, and peak allocated memory in decimal GB. Run one model per process. FLOP estimates use fvcore; unsupported operators are reported, not silently treated as a complete FLOP count. Training times are in `history.json`.

For failure cases, use the saved overlays (white TP, black TN, red FP, blue FN) and the same `per_image.csv`. The six IDs for Table 17 are listed in `reference/table_17_ids.csv`; locate them in the test manifests and report their scores.



```bash
python scripts/worst_cases.py --manifest data/manifest.csv --dataset ISIC-2017 --evaluation runs/isic17_seed42/test --out runs/isic17_worst
```

Repeat for 2018. This ranks a single predeclared checkpoint's predictions. Record which seed/checkpoint generated the figures, especially if tables average multiple seeds. For mean-across-seed ranking, compute per-image means with `read_scores` and label any displayed mask with its own seed-specific score. Never report a mean score as if it were the displayed single mask's score.
