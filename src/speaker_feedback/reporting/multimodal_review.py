"""Preliminary English rehearsal prompts from existing timed OCR/ASR evidence.

These transparent heuristics produce review triggers, not scores of speaker
quality, gaze, readability, semantic alignment or verified slide reading.
No model calls and no mutation of the supplied evidence.
"""
import math
import re
import unicodedata

RULES = {
    "version": "review-v1-fixed-heuristics",
    "min_ocr_confidence": 0.88,  # existing primary OCR routing floor
    "phrase_tokens": 5,
    "min_distinct_content_tokens_in_phrase": 3,
    "min_speech_tokens": 20,
    "min_matched_speech_tokens": 12,
    "min_speech_overlap_fraction": 0.25,
    "max_interword_gap_sec": 1.5,
    "text_load_word_trigger": 60,
    "text_load_distinct_word_trigger": 40,
}
STOP = set("about above after again along also among and are because been before being between both could does down during each from further have here into just like many more most much must only other over same should some such than that their them then there these they this those through under until upon very want well were what when where which while will with would your".split())


def tokens(text):
    """Unicode normalization, literal whole tokens; no fuzzy/stem matching."""
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _informative(phrase):
    return len({w for w in phrase if len(w) >= 4 and w.isalpha() and w not in STOP}) >= RULES["min_distinct_content_tokens_in_phrase"]


def _selected_confidence(seg):
    # Only trust the actual selected OCR attempt, not the best score across attempts.
    for attempt in seg.get("ocr_attempts", []):
        if attempt.get("frame_index") != seg.get("ocr_frame_index"):
            continue
        result = attempt.get("result", {})
        if result.get("status") != "produced" or str(result.get("text", "")).strip() != seg.get("ocr_text", "").strip():
            continue
        if result.get("source") == "legacy_rapidocr":
            value = result.get("confidence")
        elif result.get("source") == "primary":
            value = (result.get("primary") or {}).get("confidence")
        else:
            return None
        if isinstance(value, (float, int)) and math.isfinite(value) and 0 <= value <= 1:
            return float(value)
    return None


def _matching_spans(screen, group):
    n = RULES["phrase_tokens"]
    screen_phrases = {p for i in range(len(screen)-n+1)
                      if _informative(p := tuple(screen[i:i+n]))}
    lexical = [(t, w) for w in group for t in tokens(w["text"])]
    matched = set()
    for i in range(len(lexical)-n+1):
        window = lexical[i:i+n]
        if (tuple(t for t, _ in window) in screen_phrases
            and all(float(b[1]["start"])-float(a[1]["end"]) <= RULES["max_interword_gap_sec"]
                    for a,b in zip(window, window[1:]))):
            matched.update(range(i, i+n))
    # Union matched positions: no inflated count from overlapping n-grams.
    runs = []
    for i in sorted(matched):
        if (not runs or i != runs[-1][-1]+1 or
            float(lexical[i][1]["start"])-float(lexical[runs[-1][-1]][1]["end"]) > RULES["max_interword_gap_sec"]):
            runs.append([])
        runs[-1].append(i)
    spans = [dict(start=float(lexical[r[0]][1]["start"]), end=float(lexical[r[-1]][1]["end"]),
                  token_count=len(r), normalized_text=" ".join(lexical[i][0] for i in r)) for r in runs]
    return len(lexical), len(matched), spans


def analyze_multimodal(rows, extraction, words, presenter_start):
    """One diagnostic row per retained candidate; all examples refer to source times."""
    segs = extraction["segments"]
    if len(segs) != len(rows) or len({s["slide_id"] for s in segs}) != len(segs):
        raise ValueError("Review source candidate mismatch")
    if not math.isfinite(float(presenter_start)):
        raise ValueError("Invalid presenter start")
    samples = []
    last_end = 0.0
    for row, seg in zip(rows, segs):
        for k in ("slide_id", "start_time", "end_time", "ocr_text", "ocr_status",
                  "ocr_best_time", "image_path"):
            if row.get(k) != seg.get(k):
                raise ValueError(f"Review source mismatch: {k}")
        a, b = float(row["start_time"]), float(row["end_time"])
        if not (math.isfinite(a) and math.isfinite(b) and b > a >= last_end - 1e-6):
            raise ValueError("Invalid/non-monotonic candidate interval")
        last_end = b
        group = [w for w in words if a <= (float(w["start"])+float(w["end"]))/2 < b]
        if len(group) != row["assigned_word_units"]:
            raise ValueError("Review word conservation mismatch")
        # Presenter filter is the same source as the existing rehearsal guide.
        group = sorted((w for w in group if float(w["start"]) >= presenter_start), key=lambda w:(w["start"],w["end"]))
        screen = tokens(row.get("ocr_text") or "")
        conf = _selected_confidence(seg)
        sample = dict(slide_id=row["slide_id"], start_time=a, end_time=b,
                      representative_time=row.get("ocr_best_time"), ocr_confidence=conf,
                      ocr_tokens=len(screen), ocr_distinct_tokens=len(set(screen)),
                      speech_tokens=sum(len(tokens(w["text"])) for w in group),
                      matched_speech_tokens=None, overlap_fraction=None, matched_spans=[],
                      redundancy="withheld", text_load="withheld", reason=None)
        # Do not infer actual slide visibility or accuracy from a high confidence score.
        t = row.get("ocr_best_time")
        if b <= presenter_start or not group:
            reason = "no_presenter_speech"
        elif not row.get("image_path") or t is None or not a <= float(t) < b:
            reason = "missing_representative_frame"
        elif seg.get("semantic_screen_status") in ("uncertain_forward_to_ocr", "rejected"):
            reason = "uncertain_screen_candidate"
        elif row.get("ocr_status") != "produced" or not screen:
            reason = "no_usable_ocr"
        elif conf is None or conf < RULES["min_ocr_confidence"]:
            reason = "unknown_or_low_ocr_confidence"
        else:
            reason = None
        sample["reason"] = reason
        if reason is None:
            sample["text_load"] = ("review" if len(screen) >= RULES["text_load_word_trigger"]
                                   and len(set(screen)) >= RULES["text_load_distinct_word_trigger"]
                                   else "not_triggered")
            if sample["speech_tokens"] < RULES["min_speech_tokens"]:
                sample["reason"] = "too_little_speech_for_overlap"
            else:
                total, matched, spans = _matching_spans(screen, group)
                fraction = matched/total
                sample.update(matched_speech_tokens=matched, overlap_fraction=fraction, matched_spans=spans,
                              redundancy=("review" if matched >= RULES["min_matched_speech_tokens"]
                                          and fraction >= RULES["min_speech_overlap_fraction"] else "not_triggered"))
        samples.append(sample)
    return dict(scope="English preliminary review triggers; no verified reading or readability judgement",
                rules=dict(RULES), candidates=samples)


def selected_prompts(review):
    """At most one suggestion of each kind, chosen by deterministic evidence strength."""
    slides = review["candidates"]
    prompts = []
    overlaps = [s for s in slides if s["redundancy"] == "review"]
    if overlaps:
        s = max(overlaps, key=lambda x:(x["overlap_fraction"],x["matched_speech_tokens"],-x["start_time"]))
        span = max(s["matched_spans"], key=lambda x:(x["token_count"],-x["start"]))
        prompts.append(dict(title="Explain rather than repeat", start=span["start"], end=span["end"],
            evidence=f"Candidate {s['slide_id']}: {s['matched_speech_tokens']}/{s['speech_tokens']} spoken tokens overlap in exact phrase matches ({s['overlap_fraction']:.0%}).",
            example="Matching words (normalized): " + " ".join(span["normalized_text"].split()[:15]),
            action="Replay the passage. If you are repeating the slide, keep the key idea visible and explain it in your own words or give an example."))
    loads = [s for s in slides if s["text_load"] == "review"]
    if loads:
        s = max(loads,key=lambda x:(x["ocr_tokens"],x["ocr_distinct_tokens"],-x["start_time"]))
        prompts.append(dict(title="Check the amount of on-screen text",start=s["start_time"],end=s["end_time"],
            evidence=f"Candidate {s['slide_id']}: OCR returned {s['ocr_tokens']} word tokens ({s['ocr_distinct_tokens']} distinct) at {s['representative_time']:.1f}s.",
            example="The count can include overlays and repeated text; inspect the representative frame first.",
            action="If the slide is text-heavy, keep the core message and move supporting details to notes, a diagram or a separate slide."))
    return prompts
