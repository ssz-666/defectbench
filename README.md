# defectbench

A public, reproducible benchmark for industrial surface-defect detection
under changing illumination — the condition where inspection models most
often fail in practice: geometric defects (dents, scratches) get confused
with albedo changes (stains, discoloration) when lighting direction or
intensity shifts.

Maintained by Sizhe Shang, independent researcher (Xi'an, China).
Contact: 945829446@qq.com

## What's here
- `docs/schema.md` — data schema and annotation protocol
- `harness/metrics.py` — mAP@0.5, mAP@0.5:0.95 (COCO 101-point AP),
  precision/recall/F1/miss rate, implemented from scratch
- `harness/evaluate.py` — unified evaluation entry point + model adapters
- `configs/` — one config per baseline run
- `results/baseline.md` — results from actual runs only

## Quick start
```
python -m harness.evaluate --predictions results/<pred>.json --ground-truth data/gt.json
```

## Related work by the author
Manuscripts on illumination-robust defect segmentation and multi-light
photometric stereo are under review at Signal, Image and Video Processing
and the International Journal of Advanced Manufacturing Technology.

Repository: https://github.com/ssz-666/defectbench
Project page: https://ssz-666.github.io/defectbench/
