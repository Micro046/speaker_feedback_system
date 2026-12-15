import cv2
import numpy as np

from speaker_feedback.slide_analysis import slide_transition_ssim as det


def test_sparse_localization_resets_on_miss(monkeypatch, tmp_path):
    path = str(tmp_path / "test.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 64))
    for val in [10, 230, 40]:
        for _ in range(24):
            w.write(np.full((64, 64, 3), val, np.uint8))
    w.release()

    def detect(img, *args):
        return None if img.mean() > 150 else det.SlideBBox(1, 1, 63, 63, 0.99)

    monkeypatch.setattr(det, "detect_bbox_on_frame", detect)
    r = det.detect_transitions_and_segments(path, predictor=object(), adaptive=True)
    assert len(r["samples"]) == 3
    assert [(s["start_time"], s["end_time"]) for s in r["segments"]] == [(0, 3), (6, 9)]


def test_cached_crop_and_fast_ocr(monkeypatch, tmp_path):
    from speaker_feedback.slide_analysis import local_ocr
    from speaker_feedback.slide_analysis.slide_refine_ocr import OCRRefineConfig, SlideOCRRefiner

    path = str(tmp_path / "static.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 64))
    for _ in range(48):
        w.write(np.full((64, 64, 3), 110, np.uint8))
    w.release()
    calls = []

    def read(img):
        calls.append(img.shape)
        return "a shared introduction", 0.99

    monkeypatch.setattr(local_ocr, "recognize", read)
    refiner = SlideOCRRefiner(None, OCRRefineConfig(adaptive=True))
    monkeypatch.setattr(
        refiner, "_rich_analysis", lambda path: dict(description="Test", key_takeaway="")
    )
    segments = [dict(start_time=t, end_time=t + 2, bbox_xyxy=[0, 0, 32, 32]) for t in [0, 4]]
    result = refiner.refine_segments(path, segments)
    assert len(result) == 2 and calls == [(32, 32, 3)]
    assert all(s["ocr_backend"] == "rapidocr" and s["ocr_quality"] > 0 for s in result)


def test_branding_needs_matching_bookends():
    from speaker_feedback.slide_analysis.stability import remove_branding_bookends

    first = dict(start_time=0, end_time=3, description="A logo", ocr_text="University name")
    last = dict(first, start_time=90, end_time=93, ocr_text="Universityname")
    body = dict(start_time=3, end_time=90, description="Results")
    assert remove_branding_bookends([first, body, last], 93) == [dict(body, slide_id=1)]
    assert len(remove_branding_bookends([first, body, dict(last, description="Slide")], 93)) == 3


def test_fused_token_cannot_erase_an_otherwise_legible_screen(monkeypatch, tmp_path):
    from speaker_feedback.slide_analysis import local_ocr
    from speaker_feedback.slide_analysis.slide_refine_ocr import OCRRefineConfig, SlideOCRRefiner

    path = str(tmp_path / "page.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 64))
    for _ in range(24):
        writer.write(np.full((64, 64, 3), 110, np.uint8))
    writer.release()
    refiner = SlideOCRRefiner(None, OCRRefineConfig(adaptive=True))
    monkeypatch.setattr(refiner, "_rich_analysis", lambda _: dict(description="", key_takeaway=""))
    monkeypatch.setattr(refiner, "_strict_ocr_from_crop", lambda _: "")
    monkeypatch.setattr(
        local_ocr,
        "recognize",
        lambda _: ("page thewordsareallfusedtogether menu search help", 0.95),
    )
    rows = [dict(start_time=0, end_time=3, bbox_xyxy=[0, 0, 64, 64])]
    (result,) = refiner.refine_segments(path, rows)
    assert result["ocr_backend"] == "rapidocr_partial"
    assert result["ocr_text"] == "page menu search help"
    monkeypatch.setattr(
        local_ocr,
        "recognize",
        lambda _: ("page thewordsareallfusedtogether menu search help", 0.45),
    )
    assert refiner.refine_segments(path, rows) == []
