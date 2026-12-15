from pathlib import Path

import cv2
import numpy as np
import pytest

from speaker_feedback.alignment import _assign_speech, _count_occurrences, _text_word_count
from speaker_feedback.slide_analysis.slide_refine_ocr import SlideOCRRefiner


@pytest.mark.parametrize(
    ("scene_script", "expected"),
    [
        (["Opening", "NO_SLIDE", "Opening", "Results"], [(0, 1), (2, 3), (3, 4)]),
        (["Opening", "Opening", "The video shows a stage", "Results"], [(0, 2), (3, 4)]),
    ],
)
def test_refinement_does_not_merge_across_unverified_video(
    tmp_path, monkeypatch, scene_script, expected
):
    path = tmp_path / "presentation.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    for index in range(len(scene_script)):
        marker = np.full((64, 64, 3), 32 + 48 * index, dtype=np.uint8)
        for _ in range(10):
            writer.write(marker)
    writer.release()

    refiner = SlideOCRRefiner(predictor=None)
    monkeypatch.setattr(refiner, "_crop_slide_region", lambda frame: frame)
    monkeypatch.setattr(
        refiner,
        "_generate_content_from_crop",
        lambda crop, prompt: scene_script[round((float(crop.mean()) - 32) / 48)],
    )
    monkeypatch.setattr(
        refiner,
        "_rich_analysis",
        lambda image_path: {"description": "Verified test slide", "layout": "", "key_takeaway": ""},
    )
    intervals = [{"start_time": i, "end_time": i + 1} for i in range(len(scene_script))]
    slides = refiner.refine_segments(str(path), intervals)
    assert [(s["start_time"], s["end_time"]) for s in slides] == expected
    assert all(Path(s["image_path"]).is_file() for s in slides)

    words = [{"start": i + 0.1, "end": i + 0.2, "text": str(i)} for i in range(len(scene_script))]
    assigned, unassigned = _assign_speech({"segments_raw": [{"words": words}]}, slides)
    assert sum(map(len, assigned.values())) + len(unassigned) == len(words)
    assert len(unassigned) == 1
    assert unassigned[0]["text"] == str(
        next(i for i, text in enumerate(scene_script) if text.startswith(("NO_", "The video")))
    )


def test_boundary_and_unicode_counts():
    word = {"start": 0.9, "end": 1.1, "text": "um"}
    slides = [
        {"slide_id": 1, "start_time": 0, "end_time": 1},
        {"slide_id": 2, "start_time": 1, "end_time": 2},
    ]
    assigned, unassigned = _assign_speech({"segments_raw": [{"words": [word]}]}, slides)
    assert assigned == {1: [], 2: [word]}
    assert not unassigned
    assert _count_occurrences([{"start": 1}], 0, 1) == 0
    assert _count_occurrences([{"start": 1}], 1, 2) == 1
    assert _text_word_count("test test test اردو") == 4


def test_report_uses_source_evidence_and_skips_unverified_slide(monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace

    from speaker_feedback.reporting import combined_recommendations as report

    requests = []

    async def fake_run(agent, payload):
        requests.append(json.loads(payload))
        return SimpleNamespace(
            final_output=json.dumps(
                {
                    "ocr_excerpt": "fabricated",
                    "speech_excerpt": "fabricated",
                    "metrics": {"wpm": 999},
                }
            )
        )

    monkeypatch.setattr(report.Runner, "run", fake_run)
    slide = {
        "slide_id": 1,
        "start_time": 0,
        "end_time": 7,
        "slide_verified": True,
        "ocr_text": "Actual slide title",
        "description": "A results map.",
        "speech": {"speech_text": "We measured viral detection at four locations.", "wpm": 120},
    }
    unknown = {**slide, "slide_id": 2, "slide_verified": False, "ocr_text": ""}
    silent = {**slide, "slide_id": 3, "speech": {"speech_text": ""}}
    result = asyncio.run(
        report.generate_content_report({"slides": [slide, unknown, silent]}, agent=object())
    )
    verified, skipped, silent_report = result["slides"]
    assert len(requests) == 1
    assert verified["ocr_excerpt"] == slide["ocr_text"]
    assert verified["speech_excerpt"] == slide["speech"]["speech_text"]
    assert verified["metrics"]["wpm"] == 120
    assert skipped["alignment_assessment"] == "unavailable"
    assert skipped["recommendations"] == []
    assert silent_report["alignment_assessment"] == "unavailable"
    assert silent_report["recommendations"] == []


def test_candidate_intervals_keep_short_screens_and_split_missing_detections():
    from speaker_feedback.slide_analysis.slide_transition_ssim import build_slide_segments

    samples = [
        {"t": t, "bbox_xyxy": [0, 0, 10, 10] if t not in (4, 8) else None} for t in range(11)
    ]
    segments = build_slide_segments(samples, [2, 9], 10.5, 1, 2)
    assert [(s["start_time"], s["end_time"]) for s in segments] == [(0, 2), (2, 4), (5, 8)]
    assert build_slide_segments([{"t": 0, "bbox_xyxy": None}], [], 3, 1, 2) == []
    assert (
        build_slide_segments(
            [{"t": 0, "bbox_xyxy": None}, {"t": 1, "bbox_xyxy": None}],
            [],
            2,
            1,
            2,
            use_full_frame=True,
        )[0]["end_time"]
        == 2
    )


def test_context_and_review_guards():
    from speaker_feedback.reporting.evidence import clean, prepare

    assert clean("to exit full screen press esc map of the school no slide") == "map of the school"
    assert not clean("!!!!")

    def sample(t, ocr, text):
        return dict(start_time=t, end_time=t + 7, ocr_text=ocr, speech={"speech_text": text})

    data = {
        "slides": [
            sample(0, "Schoolwiki project overview", "Here is the website for School Vicky today"),
            sample(9, "Map of Australia", "The researchers are in Victoria Queensland and"),
            sample(20, "Map of Australia", "one word"),
        ],
        "unassigned_speech": [{"start": 15.98, "end": 16.2, "text": "Western"}],
    }
    a, b, c = prepare(data)
    assert "transcription" in a["review_reason"]
    assert b["context_only"]["after_cut"] == "Western"
    assert "cut" in b["review_reason"] and "Western" not in b["speech"]["speech_text"]
    assert "Short" in c["review_reason"]
