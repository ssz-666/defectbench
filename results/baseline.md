# Baseline results

All numbers below are from actual runs. Dataset: the author's synthetic
benchmark (405 test images, 256x256; 360 defective + 45 clean; textures
brushed_metal/woven/uniform_noise; defects scratch/pit/crack/stain;
illumination flat/moderate/strong). Synthetic data — see Limitations.

## Segmentation (primary task, pixel-level, from the author's experiments)

| Method | Dice | IoU | Precision | Recall | Median ms/img (CPU) |
|---|---|---|---|---|---|
| Otsu | 0.163 | 0.135 | 0.139 | 0.925 | 0.04 |
| AdaptiveGaussian | 0.328 | 0.261 | 0.315 | 0.806 | 0.65 |
| CannyMorphology | 0.347 | 0.280 | 0.307 | 0.838 | 1.09 |
| IL-MSD (author's, k=1.2) | 0.595 | 0.499 | 0.720 | 0.592 | 11.50 |

Real-data check (KolektorSDD2, fixed k=1.2, no tuning): IL-MSD Dice 0.084,
precision 0.445, recall 0.050, clean-image false-alarm rate 0.00012.

Multi-light (author's PS-Fuse, separate 345-scene synthetic benchmark):
Dice 0.625 vs single-light 0.184 and mean-image 0.222; 15.6 ms/img.

## Detection-box conversion (secondary, 2026-12-23 run)

GT box = bounding box of the defect mask; predicted boxes = connected
components (area >= 10 px) of each method's mask, score from component
area. This conversion is lossy — small pits rarely reach IoU 0.5 — so
treat it as a harness sanity check, not the headline result.
Predictions committed as results/predictions-<method>.json, GT as data/gt.json.

| Method | mAP@0.5 | mAP@0.5:0.95 | Precision@0.5 | Recall@0.5 | F1@0.5 | Miss rate@0.5 | ms/img |
|---|---|---|---|---|---|---|---|
| Otsu | 0.060 | 0.042 | 0.004 | 0.308 | 0.007 | 0.692 | 3.8 |
| AdaptiveGaussian | 0.564 | 0.450 | 0.002 | 0.578 | 0.004 | 0.422 | 5.4 |
| CannyMorphology | 0.145 | 0.122 | 0.080 | 0.322 | 0.128 | 0.678 | 3.1 |
| IL-MSD (author's) | 0.319 | 0.257 | 0.118 | 0.325 | 0.173 | 0.675 | 10.6 |

Illumination slice (mAP@0.5): IL-MSD flat 0.273 / moderate 0.322 / strong 0.363;
CannyMorphology flat 0.140 / moderate 0.180 / strong 0.139.

## Pending baselines
- YOLO11s (mainstream detector) — not yet run.
- Frontier vision-language model, zero-shot — not yet run.
No number is entered for a baseline until it has actually been run.

## Limitations
Synthetic benchmark; real multi-light data is scarce; box conversion is
lossy for small defects. Numbers will change as real data is added.

## Reproduce
```
python -m harness.evaluate --predictions results/predictions-IL-MSD.json --ground-truth data/gt.json
```
