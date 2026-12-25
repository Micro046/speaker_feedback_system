from pathlib import Path

import cv2
import numpy as np
import pytest

from speaker_feedback.slide_analysis.hybrid_slide_refinement import (
    candidate_frame_indices, crop_frame, refine_hybrid_candidates,
)


def test_frame_indices_respect_half_open_interval():
    indices = candidate_frame_indices(0.95, 1.15, 10, 30, 3)
    assert indices
    assert all(0.95 <= i / 10 < 1.15 for i in indices)
    assert candidate_frame_indices(0.01, 0.04, 10, 30, 3) == []


def test_crop_clipping_and_empty_box():
    frame = np.zeros((30, 40, 3), np.uint8)
    assert crop_frame(frame, [-5, -5, 60, 60]).shape == (30, 40, 3)
    assert crop_frame(frame, [50, 10, 60, 20]) is None


def test_candidate_retention_and_no_identity_merge(tmp_path):
    video = tmp_path / "test.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    for value in [30, 100, 180]:
        for _ in range(10):
            writer.write(np.full((64, 64, 3), value, np.uint8))
    writer.release()

    class Backend:
        def recognize(self, crop):
            if 70 < float(crop.mean()) < 130:
                return {"text": "", "status": "unresolved", "source": "qwen3.5"}
            return {"text": "Repeated visible heading", "status": "produced", "source": "primary"}

    segments = [
        {"slide_id": i+1, "start_time": i, "end_time": i+1, "bbox_xyxy": [0, 0, 64, 64]}
        for i in range(3)
    ]
    rows = refine_hybrid_candidates(video, segments, Backend(), tmp_path / "out")
    assert [(r["start_time"], r["end_time"]) for r in rows] == [(0, 1), (1, 2), (2, 3)]
    assert rows[1]["ocr_status"] == "unresolved"
    assert rows[1]["ocr_text"] == ""
    assert len(rows[1]["ocr_attempts"]) == 2
    assert all(Path(r["image_path"]).is_file() for r in rows)
    assert all(r["description_status"] == "not_requested" for r in rows)
    assert all(r["screen_status"] == "detector_candidate" for r in rows)


def test_reject_overlapping_candidates(tmp_path):
    with pytest.raises(ValueError, match="non-overlapping"):
        refine_hybrid_candidates(
            tmp_path / "unused.mp4",
            [{"start_time": 0, "end_time": 2}, {"start_time": 1, "end_time": 3}],
            object(), tmp_path / "out",
        )


def test_opt_in_requires_adaptive_and_output_dir():
    from speaker_feedback.agents.tools.slide_ocr_tool import slide_extraction_tool
    with pytest.raises(ValueError, match="adaptive candidates"):
        slide_extraction_tool("unused", "unused", "unused", hybrid_backend=object())
