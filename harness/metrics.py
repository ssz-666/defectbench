"""Detection metrics implemented from scratch (no external eval library).

Conventions (COCO-style):
- Boxes are [x_min, y_min, x_max, y_max] in absolute pixels.
- Matching is greedy by descending confidence, per class, per IoU threshold;
  each ground-truth box matches at most once.
- AP uses 101-point interpolation (COCO) by default; 'all' gives the
  VOC all-point interpolated AP.
- mAP@0.5:0.95 averages AP over IoU thresholds 0.50, 0.55, ..., 0.95.
- Classes with no ground truth are excluded from mAP (reported separately).
"""
from collections import defaultdict


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _match_class(preds, gts_by_image, iou_thr):
    """preds: list of dicts {image_id, box, score} for one class.
    Returns (tp, fp) arrays aligned with preds sorted by score desc,
    and total GT count."""
    preds = sorted(preds, key=lambda p: -p["score"])
    matched = {img: [False] * len(boxes) for img, boxes in gts_by_image.items()}
    tp, fp = [], []
    for p in preds:
        gts = gts_by_image.get(p["image_id"], [])
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gts):
            if matched[p["image_id"]][j]:
                continue
            v = iou(p["box"], g)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= iou_thr:
            matched[p["image_id"]][best_j] = True
            tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    n_gt = sum(len(v) for v in gts_by_image.values())
    return tp, fp, n_gt


def average_precision(tp, fp, n_gt, interpolation="101"):
    if n_gt == 0:
        return None
    if not tp:
        return 0.0
    cum_tp, cum_fp, precisions, recalls = 0, 0, [], []
    for t, f in zip(tp, fp):
        cum_tp += t; cum_fp += f
        precisions.append(cum_tp / (cum_tp + cum_fp))
        recalls.append(cum_tp / n_gt)
    if interpolation == "101":
        ap = 0.0
        for r_thr in [i / 100 for i in range(101)]:
            cand = [p for p, r in zip(precisions, recalls) if r >= r_thr]
            ap += (max(cand) if cand else 0.0) / 101
        return ap
    elif interpolation == "all":
        # VOC all-point: precision envelope, integrate over recall steps
        mrec = [0.0] + recalls + [1.0]
        mpre = [0.0] + precisions + [0.0]
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        return sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]
                   for i in range(len(mrec) - 1))
    raise ValueError(interpolation)


def evaluate_detections(predictions, ground_truths, iou_thresholds=None):
    """predictions / ground_truths: lists of dicts
    {image_id, class_id, box[, score]}.
    Returns dict with mAP@0.5, mAP@0.5:0.95, per-class AP@0.5,
    and at score>=0.5 & IoU 0.5: precision, recall, F1, miss rate."""
    if iou_thresholds is None:
        iou_thresholds = [0.5 + 0.05 * i for i in range(10)]
    classes = sorted({g["class_id"] for g in ground_truths})
    preds_by_class = defaultdict(list)
    for p in predictions:
        preds_by_class[p["class_id"]].append(p)
    gts_by_class = {}
    for c in classes:
        d = defaultdict(list)
        for g in ground_truths:
            if g["class_id"] == c:
                d[g["image_id"]].append(g["box"])
        gts_by_class[c] = dict(d)

    per_class_ap50, aps_all = {}, []
    for c in classes:
        aps = []
        for thr in iou_thresholds:
            tp, fp, n_gt = _match_class(preds_by_class.get(c, []),
                                        gts_by_class[c], thr)
            aps.append(average_precision(tp, fp, n_gt))
        per_class_ap50[c] = aps[0]
        aps_all.append(sum(aps) / len(aps))
    map50 = sum(per_class_ap50.values()) / len(classes) if classes else 0.0
    map5095 = sum(aps_all) / len(aps_all) if aps_all else 0.0

    # Operating point: score >= 0.5, IoU 0.5, all classes pooled per class then summed
    TP = FP = FN = 0
    for c in classes:
        kept = [p for p in preds_by_class.get(c, []) if p["score"] >= 0.5]
        tp, fp, n_gt = _match_class(kept, gts_by_class[c], 0.5)
        TP += sum(tp); FP += sum(fp); FN += n_gt - sum(tp)
    precision = TP / (TP + FP) if TP + FP else 0.0
    recall = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "mAP@0.5": map50,
        "mAP@0.5:0.95": map5095,
        "per_class_AP@0.5": per_class_ap50,
        "precision@0.5": precision,
        "recall@0.5": recall,
        "F1@0.5": f1,
        "miss_rate@0.5": 1.0 - recall,
        "TP": TP, "FP": FP, "FN": FN,
    }
