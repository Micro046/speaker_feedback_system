"""Conservative content review shared by the live report and offline demonstration."""

import re


def clean(value):
    text = re.sub(
        r"(?i)\bto exit full screen press esc(?:ape)?\b|\bno[_ ]slide\b\s*$", "", value or ""
    )
    return " ".join(text.split()) if any(c.isalnum() for c in text) else ""


def name_conflict(speech, ocr):
    return bool(
        re.search(r"(?i)\b(?:school\s*vicky|vicky data)\b", speech)
        and re.search(r"(?i)\b(?:school\s*wiki|wikidata)\b", ocr)
    )


def prepare(data):
    slides = data.get("slides", [])
    for i, source in enumerate(slides):
        s = dict(source)
        ocr = s["ocr_text"] = clean(s.get("ocr_text"))
        desc = s["description"] = clean(s.get("description"))
        speech = (s.get("speech") or {}).get("speech_text") or ""
        start, end = s["start_time"], s["end_time"]
        context = {}
        for j, key in [(i - 1, "previous"), (i + 1, "next")]:
            if 0 <= j < len(slides):
                other = slides[j]
                gap = start - other["end_time"] if j < i else other["start_time"] - end
                if 0 <= gap <= 2:
                    words = ((other.get("speech") or {}).get("speech_text") or "").split()
                    context[key] = " ".join(words[-12:] if j < i else words[:12])
                    if ocr and clean(other.get("ocr_text")) == ocr:
                        context["repeated_text"] = True
        for key, boundary in [("before_cut", start), ("after_cut", end)]:
            words = [
                w["text"]
                for w in data.get("unassigned_speech", [])
                if 0
                <= ((w["start"] + w["end"]) / 2 - boundary) * (1 if key == "after_cut" else -1)
                < 3
            ]
            if words:
                context[key] = " ".join(words)
        s["context_only"] = context
        reason = ""
        if s.get("slide_verified") is False or not ocr:
            reason = "No usable slide text. Inspect the frame before giving advice."
        elif not speech.strip():
            reason = (
                "Possible branding card. " if "logo" in desc.lower() else ""
            ) + "No presenter speech in this interval."
        elif len(ocr.split()) < 3:
            reason = "Too little slide text to assess the visual. Check the original frame."
        elif end - start < 4 or len(speech.split()) < 7:
            reason = "Short fragment. Review the surrounding speech before judging alignment."
        elif name_conflict(speech, ocr):
            reason = "Possible name or domain transcription error. Check the audio before editing the slide."
        elif (
            context.get("repeated_text")
            or context.get("after_cut")
            and speech.rstrip().endswith((",", " and", " or"))
        ):
            reason = "Speech may continue across a cut. Review adjacent words together."
        s["review_reason"] = reason
        yield s


def offline_review(s):
    if s["review_reason"]:
        return s["review_reason"]
    spoken = s["speech"]["speech_text"].lower()
    tokens = re.findall(r"\w+", s["ocr_text"].lower())
    anchors = list(
        dict.fromkeys(
            t
            for t in tokens
            if len(t) > 4
            and t not in {"these", "those", "about", "which", "there", "their", "school"}
            and re.search(r"\b" + re.escape(t) + r"\b", spoken)
        )
    )
    if anchors:
        return (
            "Shared wording: "
            + ", ".join(anchors[:3])
            + ". Try pointing to the matching text as you introduce it."
        )
    return "Compare the narration with the visual. If the link is unclear, explain what to look at in one sentence."


def speech_review(slide):
    """Only report repeated hesitation sounds backed by distinct timed occurrences."""
    speech = slide["speech"]
    tokens = re.findall(r"\b\w+\b", speech["speech_text"].casefold())
    for word in ("um", "uh", "erm"):
        events = (speech.get("filler_occurrences") or {}).get("words", [])
        times = sorted(
            {
                e["start"]
                for e in events
                if e.get("text", "").casefold() == word
                and slide["start_time"] <= e["start"] < slide["end_time"]
            }
        )
        if len(times) >= 2 and len(times) == tokens.count(word):
            return (
                f'The transcript contains "{word}" at {times[0]:.2f} and {times[1]:.2f} seconds.',
                "Replay those moments and try a silent pause before continuing.",
            )
    return None


def _source_span(value, source):
    if not isinstance(value, str):
        return ""
    value = " ".join(value.split())
    if not 1 <= len(value.split()) <= 12 or len(value) > 120 or not any(c.isalnum() for c in value):
        return ""
    match = re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", " ".join(source.split()), re.I)
    return match.group() if match else ""


def verify_coaching(slide, proposal):
    """The model chooses evidence and an action. Only checked spans enter the report."""
    spoken = slide["speech"]["speech_text"]
    visual = slide["ocr_text"]
    a = _source_span(proposal.get("slide_quote"), visual)
    b = _source_span(proposal.get("speech_quote"), spoken)
    action = proposal.get("action")
    findings, advice = [], []
    state = "abstained" if action == "abstain" else "rejected"
    if a and b and len(b.split()) >= 2 and action in ("connect", "point", "pause"):
        state = "accepted"
        findings.append(f"Slide text “{a}” and transcript “{b}”.")
        if action == "point" and set(a.lower().split()) & set(b.lower().split()):
            advice.append(f"Try pointing to “{a}” as you say “{b}”.")
        elif action == "pause":
            advice.append(f"Try a short pause after “{b}” to give listeners time to locate “{a}”.")
        else:
            advice.append(
                f"When you say “{b}”, explain how it relates to “{a}” if the connection is unclear."
            )
    check = speech_review(slide)
    if check:
        findings.append(check[0])
        advice.append(check[1])
    if not findings:
        findings.append("No pair of source excerpts selected for coaching.")
    return dict(
        alignment_assessment="review" if advice else "unavailable",
        verification=state,
        evidence=findings,
        layout_note="",
        recommendations=advice,
    )


def verify_visual(data, proposal):
    """Select a rehearsal exercise only if the requested measurement is available."""
    options = {}
    if data["gaze"]["distribution"]:
        options["gaze"] = (
            "Review the head-direction estimate against the recording before changing where you look."
        )
    if data["gesture"].get("pose_coverage"):
        options["gesture"] = (
            "Watch this interval without audio. Check whether your gestures emphasize your main point."
        )
    action = proposal.get("action")
    if not isinstance(action, str) or action not in options:
        action = None
    return dict(
        slide_id=data["slide_id"],
        status="Review" if action else "Unavailable",
        summary="Automated visual measurements only.",
        gaze_feedback=str(data["gaze"]["distribution"] or "Insufficient visibility"),
        gesture_feedback=str(
            {k: v for k, v in data["gesture"].items() if v is not None} or "Insufficient visibility"
        ),
        facial_feedback="No inference about intent or confidence.",
        coaching_tip=options.get(action, "No supported visual exercise selected."),
    )
