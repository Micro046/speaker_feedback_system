"""Isolate the empty second-read fallback on missing intervals in a trusted local run."""

import csv
import json
import os
import pickle
import tempfile
from pathlib import Path

from score import HERE, REFERENCES, RUNS, match

from speaker_feedback.slide_analysis.slide_refine_ocr import OCRRefineConfig, SlideOCRRefiner


def replay():
    root = RUNS.parent / "optimized" / "schoolwiki"
    with (root / "slide_extraction_tool.pkl").open("rb") as stream:
        data = pickle.load(stream)
    slides = data["segments"]
    gaps = [
        r
        for r in data["ssim"]["segments"]
        if not any(s["start_time"] <= r["start_time"] < s["end_time"] for s in slides)
    ]
    with tempfile.TemporaryDirectory(dir=root) as folder:
        path = Path(folder) / "page.mp4"
        os.link(HERE.parent / "data/inputs/pilot/schoolwiki.mp4", path)
        refiner = SlideOCRRefiner(None, OCRRefineConfig(adaptive=True))
        # Exercise only the empty response branch. No language model or report replay.
        refiner._strict_ocr_from_crop = lambda _: ""
        refiner._rich_analysis = lambda _: dict(description="", key_takeaway="")
        recovered = refiner.refine_segments(str(path), gaps)
    starts = sorted(s["start_time"] for s in slides + recovered)[1:]
    with (REFERENCES / "screens.csv").open() as stream:
        refs = [float(r["start"]) for r in csv.DictReader(stream)][1:]
    return dict(
        protocol="Isolated empty second read, existing intervals held fixed",
        gaps=[[r["start_time"], r["end_time"]] for r in gaps],
        recovered=[
            {k: r[k] for k in ("start_time", "end_time", "ocr_backend", "ocr_word_count")}
            for r in recovered
        ],
        projected_changes_1s=match(refs, starts, 1),
    )


if __name__ == "__main__":
    output = HERE / "results/adaptive/schoolwiki_gap_replay.json"
    output.write_text(json.dumps(replay(), indent=2) + "\n")
