"""Preserve screen-candidate intervals independently of OCR availability.

Opt-in English development path. Screen identity consolidation and semantic
screen classification are separate tasks; neither is inferred from OCR.
"""
import hashlib
import math
import re
import time
from pathlib import Path

import cv2
import numpy as np


def candidate_frame_indices(start, end, fps, frame_count, sample_count):
    """Sample actual frame indices strictly inside the half-open interval."""
    if not all(math.isfinite(x) for x in (start, end, fps)):
        raise ValueError("Non-finite time or fps")
    if start < 0 or end <= start or fps <= 0 or frame_count <= 0:
        raise ValueError("Invalid interval or video metadata")
    lo = max(0, math.ceil(start * fps - 1e-9))
    hi = min(frame_count - 1, math.ceil(end * fps - 1e-9) - 1)
    if hi < lo:
        return []
    targets = np.linspace(start + 0.1 * (end - start),
                          end - 0.1 * (end - start), max(3, int(sample_count)))
    return sorted({max(lo, min(hi, round(float(t) * fps))) for t in targets})


def crop_frame(frame, bbox):
    if bbox is None or len(bbox) != 4:
        raise ValueError("Adaptive candidate must provide bbox_xyxy")
    if not all(math.isfinite(float(x)) for x in bbox):
        raise ValueError("Non-finite box coordinates")
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x1 >= x2 or y1 >= y2:
        return None
    return frame[y1:y2, x1:x2].copy()


def refine_hybrid_candidates(video_path, segments, backend, output_dir,
                             sample_count=3, top_k=2, input_mode="camera_or_mixed"):
    """One output row per detector candidate; no OCR-dependent deletion/merge."""
    if input_mode not in ("camera_or_mixed", "slide_only", "fixed_region"):
        raise ValueError("Unknown hybrid input mode")
    is_full = input_mode == "slide_only"
    midpoint_first = input_mode in ("slide_only", "fixed_region")
    last_end = 0.0
    for seg in segments:
        start, end = float(seg["start_time"]), float(seg["end_time"])
        if not (math.isfinite(start) and math.isfinite(end)
                and start >= 0 and end > start and start >= last_end - 1e-6):
            raise ValueError("Candidate intervals must be ordered and non-overlapping")
        last_end = end
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open input video")
    rows = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or count <= 0:
            raise RuntimeError("Invalid source video metadata")
        if last_end > count / fps + 1e-6:
            raise ValueError("Candidate extends beyond source video duration")
        for slide_id, seg in enumerate(segments, 1):
            start, end = float(seg["start_time"]), float(seg["end_time"])
            row = dict(seg, slide_id=slide_id, candidate_id=seg.get("slide_id", slide_id),
                       duration=end-start, screen_status=("user_selected_viewport" if input_mode == "fixed_region" else "detector_candidate"),
                       ocr_status="frame_unavailable", ocr_text="", ocr_word_count=0,
                       ocr_backend=None, ocr_best_time=None, ocr_frame_index=None,
                       ocr_sharpness=None, ocr_attempts=[], image_path=None,
                       description="", key_takeaway="", layout="",
                       description_status="not_requested")
            row.update(ocr_input_mode=input_mode,
                       ocr_frame_selection="midpoint_first" if midpoint_first else "sharpness_first")
            candidates = []
            indices = candidate_frame_indices(start, end, fps, count, sample_count)
            mid = None
            if midpoint_first and indices:
                lo = max(0, math.ceil(start * fps - 1e-9))
                hi = min(count - 1, math.ceil(end * fps - 1e-9) - 1)
                mid = max(lo, min(hi, round((start + end) / 2 * fps)))
                indices = sorted(set(indices + [mid]))
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                crop = frame.copy() if is_full else crop_frame(frame, seg.get("bbox_xyxy"))
                if crop is None:
                    continue
                sharp = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                                           cv2.CV_64F).var())
                candidates.append((sharp, idx, crop))
            if midpoint_first and mid is not None:
                candidates.sort(key=lambda item: (item[1] != mid, -item[0], item[1]))
            else:
                candidates.sort(key=lambda item: (-item[0], item[1]))
            # Keep a visual crop even if no readable text is produced.
            selected = candidates[0] if candidates else None
            row["ocr_status"] = "unresolved" if selected else "frame_unavailable"
            for sharp, idx, crop in candidates[:max(1, int(top_k))]:
                started = time.perf_counter()
                result = backend.recognize(crop)
                elapsed = time.perf_counter() - started
                row["ocr_attempts"].append({
                    "frame_index": idx, "time_sec": idx / fps,
                    "sharpness": sharp, "crop_sha256_bgr": hashlib.sha256(crop.tobytes()).hexdigest(),
                    "crop_shape": list(crop.shape), "elapsed_sec": elapsed,
                    "result": result,
                })
                # No legacy cleanup, automatic correction, or old-Qwen fallback.
                text = result["text"].strip()
                if result["status"] == "produced" and text:
                    selected = (sharp, idx, crop)
                    row.update(
                        ocr_status="produced", ocr_text=text,
                        ocr_word_count=len(re.findall(r"[^\W_]+", text)),
                        ocr_backend={"primary":"ppocrv6","qwen3.5":"qwen3.5",
                                     "legacy_rapidocr":"legacy_rapidocr"}[result["source"]],
                    )
                    break
            if selected is not None:
                sharp, idx, crop = selected
                path = out / f"candidate_{slide_id:03d}_frame_{idx}.png"
                if not cv2.imwrite(str(path), crop):
                    raise IOError(f"Could not save crop {path}")
                row.update(image_path=str(path), ocr_best_time=idx / fps,
                           ocr_frame_index=idx, ocr_sharpness=sharp)
                if is_full:
                    row["ocr_input_bbox_xyxy"] = [0, 0, crop.shape[1], crop.shape[0]]
            rows.append(row)
            print(f"Candidate {slide_id:02d} [{start:.2f}, {end:.2f}) | "
                  f"OCR: {row['ocr_status']} | {row['ocr_backend']} | "
                  f"attempts: {len(row['ocr_attempts'])}", flush=True)
    finally:
        cap.release()
    return rows
