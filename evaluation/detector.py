"""Evaluate the frozen checkpoint on the supplied COCO test split only."""

import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from speaker_feedback.slide_analysis.slide_transition_ssim import build_predictor

folder = Path("data/dataset/test")
out = Path("evaluation/results")
out.mkdir(exist_ok=True)
gt = COCO()
gt.dataset = json.loads((folder / "_annotations.coco.json").read_text())
# In COCOeval annotation ID zero denotes an unmatched prediction.
for i, ann in enumerate(gt.dataset["annotations"], 1):
    ann["id"] = i
gt.createIndex()
assert len(gt.imgs) == len(gt.anns) == 57
raw = out / "test_predictions.json"
if not raw.exists():
    predictor = build_predictor(
        "data/models/model_best.pth", "data/models/my_custom_config.yaml", 0.001
    )
    predictions = []
    for image_id, img in gt.imgs.items():
        frame = cv2.imread(str(folder / img["file_name"]))
        assert frame.shape[:2] == (img["height"], img["width"])
        instances = predictor(frame)["instances"].to("cpu")
        for box, score, label in zip(
            instances.pred_boxes.tensor.tolist(),
            instances.scores.tolist(),
            instances.pred_classes.tolist(),
        ):
            assert label == 0
            x, y, right, bottom = box
            predictions.append(
                dict(
                    image_id=image_id,
                    category_id=1,
                    bbox=[x, y, right - x, bottom - y],
                    score=score,
                )
            )
        print(image_id, len(instances), flush=True)
    raw.write_text(json.dumps(predictions, indent=1))
predictions = json.loads(raw.read_text())
ev = COCOeval(gt, gt.loadRes(predictions), "bbox")
ev.params.catIds = [1]
ev.evaluate()
ev.accumulate()
ev.summarize()
metrics = dict(zip(("AP", "AP50", "AP75"), ev.stats[:3]))


def iou(a, b):
    x, y, w, h = a
    u, v, r, s = b
    common = max(0, min(x + w, u + r) - max(x, u)) * max(0, min(y + h, v + s) - max(y, v))
    return common / (w * h + r * s - common)


for mode in ("top1_at_0.95", "whole_frame"):
    ious, count = [], 0
    for image_id, img in gt.imgs.items():
        (ann,) = gt.imgToAnns[image_id]
        candidates = [p for p in predictions if p["image_id"] == image_id and p["score"] > 0.95]
        if mode == "whole_frame":
            candidates = [dict(score=1, bbox=[0, 0, img["width"], img["height"]])]
        count += bool(candidates)
        ious.append(
            iou(ann["bbox"], max(candidates, key=lambda p: p["score"])["bbox"]) if candidates else 0
        )
    tp = sum(x >= 0.5 for x in ious)
    metrics[mode] = dict(
        images=len(ious),
        detected=count,
        matches=tp,
        precision50=tp / count if count else None,
        recall50=tp / len(ious),
        mean_iou_with_misses=float(np.mean(ious)),
    )
print(metrics)
(out / "detector.json").write_text(json.dumps(metrics, indent=2) + "\n")
screen = json.loads((out / "similarity.json").read_text())
flagged = {item["test_id"] for items in screen.values() for item in items}
ev.params.imgIds = sorted(set(gt.imgs) - flagged)
ev.evaluate()
ev.accumulate()
ev.summarize()
metrics["sensitivity_excluding_close_matches"] = dict(
    n=len(ev.params.imgIds), AP=ev.stats[0], AP50=ev.stats[1], AP75=ev.stats[2]
)
(out / "detector.json").write_text(json.dumps(metrics, indent=2) + "\n")
