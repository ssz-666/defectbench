# Baseline results

All numbers below are from actual runs of `harness/evaluate.py` on the
committed predictions files. No number is copied from a paper or vendor page.

| Model | Weights / config | mAP@0.5 | mAP@0.5:0.95 | Precision@0.5 | Recall@0.5 | F1@0.5 | Miss rate@0.5 | Latency (ms/img, device) | Date | Predictions file |
|---|---|---|---|---|---|---|---|---|---|---|
| TBD | configs/baseline.yaml | – | – | – | – | – | – | – | – | – |

## Per-class AP@0.5
| Model | class 0 | class 1 |
|---|---|---|
| TBD | – | – |

## Slices
Report the same table split by lighting condition (data/meta.json) — the
illumination-shift slice is the point of this benchmark.

## Reproduce
```
python -m harness.evaluate --predictions results/<pred>.json --ground-truth data/gt.json
```
