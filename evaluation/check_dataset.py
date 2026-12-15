"""Audit the recovered Roboflow export against its COCO files."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2

root = Path("data/dataset")
audit, seen, hashes = {}, set(), {}
for split in ["train", "valid", "test"]:
    folder = root / split
    labels = folder / "_annotations.coco.json"
    data = json.loads(labels.read_text())
    images = {x["id"]: x for x in data["images"]}
    names = Counter(x["extra"]["name"] for x in images.values())
    assert not seen.intersection(names)
    seen.update(names)
    assert Counter(a["image_id"] for a in data["annotations"]) == Counter(images.keys())
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        assert a["category_id"] == 1 and w > 0 and h > 0
    for image in images.values():
        path = folder / image["file_name"]
        assert cv2.imread(str(path)).shape[:2] == (image["height"], image["width"]) == (640, 640), (
            path
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes.setdefault(digest, []).append(split)
    audit[split] = dict(
        source_filenames=len(names),
        images=len(images),
        annotations=len(data["annotations"]),
        exports_per_source=dict(Counter(names.values())),
        json_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),
    )
audit["distinct_source_names"] = len(seen)
audit["duplicate_byte_groups_across_splits"] = sum(len(set(g)) > 1 for g in hashes.values())
print(json.dumps(audit, indent=2))
Path("evaluation/results").mkdir(exist_ok=True)
Path("evaluation/results/dataset.json").write_text(json.dumps(audit, indent=2) + "\n")
