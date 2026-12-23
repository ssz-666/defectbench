"""Unified evaluation entry point.

Usage:
    python -m harness.evaluate --config configs/baseline.yaml \
        --predictions results/predictions.json --ground-truth data/gt.json

Predictions / ground truth JSON: list of
    {"image_id": str, "class_id": int, "box": [x1,y1,x2,y2], "score": float}
(score only in predictions; boxes in absolute pixels, xyxy.)

To run a model end-to-end, implement an adapter in ADAPTERS below:
    def load_model(name, weights=None): -> callable(image_path) -> list[prediction]
Adapters must return predictions in the schema above. Keep model-specific
pre/post-processing inside the adapter so metrics stay comparable.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.metrics import evaluate_detections


def load_model(name, weights=None, device="cpu", conf=0.001):
    """Return a callable(image_path) -> list of prediction dicts.

    Add one branch per model family. Examples of what an adapter must do:
    - load weights, set eval mode, fix input size / normalization
    - run inference, apply the model's own NMS
    - convert boxes to absolute-pixel xyxy and class ids to the
      benchmark's class indexing (see docs/schema.md)
    - keep low-confidence boxes (conf=0.001) so AP curves are complete;
      the operating-point metrics threshold at 0.5 separately.
    """
    if name == "json":
        # Passthrough: predictions already computed elsewhere.
        raise ValueError("Use --predictions for precomputed results.")
    # TODO(user): add your model branch here, e.g.
    # if name == "yolov8":
    #     from ultralytics import YOLO
    #     model = YOLO(weights)
    #     def run(image_path):
    #         r = model.predict(image_path, conf=conf, device=device, verbose=False)[0]
    #         return [{"image_id": Path(image_path).stem,
    #                  "class_id": int(c), "box": [float(v) for v in b],
    #                  "score": float(s)}
    #                 for b, c, s in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf)]
    #     return run
    raise NotImplementedError(f"No adapter for model '{name}' yet.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--ground-truth", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    preds = json.loads(Path(args.predictions).read_text())
    gts = json.loads(Path(args.ground_truth).read_text())
    result = evaluate_detections(preds, gts)
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
