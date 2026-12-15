"""Assign speech and visual measurements to intervals and assemble report inputs."""

from __future__ import annotations

from typing import Dict, List, Optional

from .config.runtime import LOCAL_MODELS
from .reporting.rehearsal import words_from_speech
from .reporting.semantic import similarity as semantic_similarity


def _overlap_sec(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _weighted_avg(
    items: List[dict],
    value_key: str,
    start_key: str,
    end_key: str,
    seg_start: float,
    seg_end: float,
) -> Optional[float]:
    total = 0.0
    weight = 0.0
    for item in items:
        s = float(item.get(start_key, 0.0))
        e = float(item.get(end_key, s))
        o = _overlap_sec(s, e, seg_start, seg_end)
        if o > 0:
            total += o * float(item.get(value_key, 0.0))
            weight += o
    return (total / weight) if weight > 0 else None


def _assign_speech(speech_result: dict, slides: List[dict]) -> tuple[dict, list]:
    """Assign each timestamped word once. Keep speech outside slides for review."""
    words = words_from_speech(speech_result)
    if not words:
        # Older payloads only contain utterances, so assign those once as units.
        words = speech_result.get("segments", [])
    intervals = sorted(slides, key=lambda slide: slide["start_time"])
    assigned = {slide["slide_id"]: [] for slide in intervals}
    unassigned = []
    for word in words:
        midpoint = (float(word["start"]) + float(word["end"])) / 2
        for slide in intervals:
            if slide["start_time"] <= midpoint < slide["end_time"]:
                assigned[slide["slide_id"]].append(word)
                break
        else:
            unassigned.append(word)
    return assigned, unassigned


def _count_occurrences(occ_list: List[dict], seg_start: float, seg_end: float) -> int:
    count = 0
    for occ in occ_list:
        t = float(occ.get("start", 0.0))
        if seg_start <= t < seg_end:
            count += 1
    return count


def _noise_fraction(noise_intervals: List[List[float]], seg_start: float, seg_end: float) -> float:
    dur = max(0.0, seg_end - seg_start)
    if dur == 0:
        return 0.0
    total = 0.0
    for a, b in noise_intervals:
        total += _overlap_sec(a, b, seg_start, seg_end)
    return total / dur


def _clip_intervals(
    intervals: List[List[float]], seg_start: float, seg_end: float
) -> List[List[float]]:
    out = []
    for a, b in intervals:
        a = float(a)
        b = float(b)
        if _overlap_sec(a, b, seg_start, seg_end) > 0:
            out.append([max(a, seg_start), min(b, seg_end)])
    return out


def _text_tokens(text: str) -> list[str]:
    import re

    return re.findall(r"[^\W_]+", (text or "").casefold())


def _text_similarity(a: str, b: str) -> Dict[str, float]:
    from difflib import SequenceMatcher

    ta = set(_text_tokens(a))
    tb = set(_text_tokens(b))
    jaccard = (len(ta & tb) / len(ta | tb)) if (ta or tb) else 0.0
    edit = SequenceMatcher(None, (a or "").lower(), (b or "").lower()).ratio()
    return {
        "jaccard": round(float(jaccard), 3),
        "edit_ratio": round(float(edit), 3),
    }


def _text_word_count(text: str) -> int:
    return len(_text_tokens(text))


def _label_counts(frames: List[dict], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for f in frames or []:
        label = f.get(key)
        if label:
            counts[label] = counts.get(label, 0) + 1
    return counts


def _align_slides(speech_result, slide_result):
    """Attach measured speech evidence to each visible interval."""
    speech_segments = speech_result.get("segments", [])
    rate_windows = speech_result.get("speech_rate", {}).get("windows", [])
    intel_segments = speech_result.get("intelligibility", {}).get("per_segment", [])
    fillers_words = speech_result.get("filler_occurrences", {}).get("words", [])
    fillers_phrases = speech_result.get("filler_occurrences", {}).get("phrases", [])
    noise_intervals = speech_result.get("background_noise", {}).get("intervals", [])
    slow_intervals = speech_result.get("speech_rate", {}).get("slow", [])
    fast_intervals = speech_result.get("speech_rate", {}).get("fast", [])
    low_intel_intervals = speech_result.get("intelligibility", {}).get(
        "low_confidence_intervals", []
    )

    slides = slide_result.get("segments", [])
    assigned, unassigned = _assign_speech(speech_result, slides)
    per_slide = []
    for s in slides:
        start = float(s.get("start_time", 0.0))
        end = float(s.get("end_time", start))
        units = assigned[s["slide_id"]]
        speech_full = " ".join(word["text"].strip() for word in units)
        similarity = (
            _text_similarity(s["ocr_text"], speech_full)
            if s.get("ocr_text") and speech_full
            else {}
        )
        speech_word_count = _text_word_count(speech_full)
        if similarity:
            similarity["semantic_cosine"] = semantic_similarity(
                s["ocr_text"], speech_full, LOCAL_MODELS / "minilm"
            )
        ocr_word_count = int(s.get("ocr_word_count", 0))
        speech_overlap_sec = 0.0
        for seg in speech_segments:
            seg_s = float(seg.get("start", 0.0))
            seg_e = float(seg.get("end", seg_s))
            speech_overlap_sec += _overlap_sec(seg_s, seg_e, start, end)
        speech_coverage_ratio = min(1.0, speech_overlap_sec / max(1e-6, end - start))
        per_slide.append(
            {
                "slide_id": s.get("slide_id"),
                "start_time": start,
                "end_time": end,
                "duration": float(s.get("duration", max(0.0, end - start))),
                "ocr_text": s.get("ocr_text", ""),
                "description": s.get("description", ""),
                "layout": s.get("layout", ""),
                "image_path": s.get("image_path"),
                "slide_verified": bool(s.get("ocr_text") and s.get("image_path")),
                "speech": {
                    "wpm": _weighted_avg(rate_windows, "wpm", "start", "end", start, end),
                    "intelligibility": _weighted_avg(
                        intel_segments, "score", "start", "end", start, end
                    ),
                    "filler_word_count": _count_occurrences(fillers_words, start, end),
                    "filler_phrase_count": _count_occurrences(fillers_phrases, start, end),
                    "noise_fraction": _noise_fraction(noise_intervals, start, end),
                    "speech_text": speech_full,
                    "speech_word_count": speech_word_count,
                    "speech_overlap_sec": round(float(speech_overlap_sec), 3),
                    "speech_coverage_ratio": round(float(speech_coverage_ratio), 3),
                    "speech_text_preview": speech_full[:300],
                    "evidence_intervals": {
                        "slow_speech": _clip_intervals(slow_intervals, start, end),
                        "fast_speech": _clip_intervals(fast_intervals, start, end),
                        "low_intelligibility": _clip_intervals(low_intel_intervals, start, end),
                        "background_noise": _clip_intervals(noise_intervals, start, end),
                    },
                    "filler_occurrences": {
                        "words": [
                            f for f in fillers_words if start <= float(f.get("start", 0.0)) < end
                        ][:10],
                        "phrases": [
                            f for f in fillers_phrases if start <= float(f.get("start", 0.0)) < end
                        ][:10],
                    },
                },
                "content_alignment": {
                    "similarity": similarity,
                    "ocr_word_count": ocr_word_count,
                },
            }
        )

    return per_slide, unassigned


def build_payloads(
    *,
    speech_result: dict,
    slide_result: dict,
    clothing_result: dict | None,
    gaze_result: dict | None,
    emotion_result: dict | None,
    gesture_result: dict | None,
) -> tuple[dict, dict]:
    """Return separate content and delivery payloads for the two coaches."""
    per_slide, unassigned = _align_slides(speech_result, slide_result)
    rate_windows = speech_result.get("speech_rate", {}).get("windows", [])
    clothing_summary = None
    if clothing_result is not None:
        clothing_summary = {
            "summary": clothing_result.get("summary"),
            "description": clothing_result.get("description", ""),
            "style": clothing_result.get("style", ""),
            "top": clothing_result.get("top", ""),
            "is_appropriate": clothing_result.get("is_appropriate"),
            "recommendation": clothing_result.get("recommendation"),
            "detected_attributes": clothing_result.get("detected_attributes", []),
            "coverage": clothing_result.get("coverage", {}),
        }

    gaze_summary = None
    if gaze_result is not None:
        gaze_summary = {
            "overall_summary": gaze_result.get("overall_summary", {}),
            "issues": gaze_result.get("issues", {}),
            "meta": gaze_result.get("meta", {}),
        }

    emotion_summary = None
    if emotion_result is not None:
        emotion_summary = {
            "overall_stats": emotion_result.get("overall_stats", {}),
            "issues": emotion_result.get("issues", {}),
            "meta": emotion_result.get("meta", {}),
        }

    gesture_summary = None
    if gesture_result is not None:
        gesture_summary = {
            "overall": gesture_result.get("overall", {}),
            "issues": gesture_result.get("issues", {}),
            "meta": gesture_result.get("meta", {}),
        }

    overall = {
        "speech": {
            "filler_words": speech_result.get("filler_words", {}),
            "filler_phrases": speech_result.get("filler_phrases", {}),
            "intelligibility_global": speech_result.get("intelligibility", {}).get("global_score"),
            "noise_fraction": speech_result.get("background_noise", {}).get("fraction"),
            "avg_wpm": _weighted_avg(rate_windows, "wpm", "start", "end", 0.0, float("inf")),
        },
        "slides": {
            "count": len(slide_result.get("segments", [])),
            "avg_words": (
                sum([s.get("ocr_word_count", 0) for s in slide_result.get("segments", [])])
                / max(1, len(slide_result.get("segments", [])))
            ),
        },
        "clothing": clothing_summary,
        "gaze": gaze_summary,
        "emotion": emotion_summary,
        "gesture": gesture_summary,
    }

    sim_jaccards = [
        s.get("content_alignment", {}).get("similarity", {}).get("jaccard") for s in per_slide
    ]
    sim_edits = [
        s.get("content_alignment", {}).get("similarity", {}).get("edit_ratio") for s in per_slide
    ]
    avg_jaccard = sum([v for v in sim_jaccards if isinstance(v, (int, float))]) / max(
        1, len(sim_jaccards)
    )
    avg_edit = sum([v for v in sim_edits if isinstance(v, (int, float))]) / max(1, len(sim_edits))

    multimodal_events = []
    g_slides = (gesture_result or {}).get("slide_summaries", {})
    gaze_slides = (gaze_result or {}).get("slide_summaries", {})
    emo_slides = (emotion_result or {}).get("slide_summaries", {})
    for sid, gs in g_slides.items():
        events = gs.get("events", [])
        gaze_ev = (gaze_slides.get(str(sid)) or {}).get("evidence_frames", [])
        emo_ev = (emo_slides.get(str(sid)) or {}).get("evidence_frames", [])
        for ev in events:
            st = float(ev.get("start_time", 0.0))
            en = float(ev.get("end_time", st))
            g_in = [g for g in gaze_ev if st <= float(g.get("t_sec", -1)) <= en]
            e_in = [e for e in emo_ev if st <= float(e.get("t_sec", -1)) <= en]
            multimodal_events.append(
                {
                    "slide_id": int(sid),
                    "event": ev.get("event"),
                    "start_time": st,
                    "end_time": en,
                    "gaze_labels": _label_counts(g_in, "gaze"),
                    "emotion_labels": _label_counts(e_in, "emotion"),
                }
            )

    content_report_payload = {
        "overall": {
            "speech": overall["speech"],
            "slides": overall["slides"],
        },
        "slides": per_slide,
        "unassigned_speech": unassigned,
        "derived_metrics": {
            "avg_slide_speech_similarity_jaccard": round(float(avg_jaccard), 3),
            "avg_slide_speech_similarity_edit": round(float(avg_edit), 3),
        },
    }

    visual_report_payload = {
        "overall": {
            "clothing": clothing_summary,
            "gaze": gaze_summary,
            "emotion": emotion_summary,
            "gesture": gesture_summary,
        },
        "events": {
            "gesture_by_slide": g_slides,
            "gaze_by_slide": gaze_slides,
            "emotion_by_slide": emo_slides,
            "multimodal_events": multimodal_events,
        },
    }

    return content_report_payload, visual_report_payload
