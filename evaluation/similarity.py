"""Descriptive sensitivity screen. Not a replacement for recording-level splits."""

import json
from pathlib import Path

import cv2


def images(split):
    folder = Path("data/dataset") / split
    records = json.loads((folder / "_annotations.coco.json").read_text())["images"]
    return [
        (
            r,
            cv2.resize(
                cv2.imread(str(folder / r["file_name"]), 0), (96, 96), interpolation=cv2.INTER_AREA
            ),
        )
        for r in records
    ]


test = images("test")
summary = {}
for split in ["train", "valid"]:
    candidates = images(split)
    near = []
    for r, im in test:
        dist, j = min(
            (cv2.norm(im, other, cv2.NORM_L1) / im.size, i)
            for i, (_, other) in enumerate(candidates)
        )
        if dist <= 5:
            near.append(
                dict(
                    test_id=r["id"],
                    test=r["extra"]["name"],
                    neighbor=candidates[j][0]["extra"]["name"],
                    mae=dist,
                )
            )
    summary[split] = near
Path("evaluation/results/similarity.json").write_text(json.dumps(summary, indent=2) + "\n")
