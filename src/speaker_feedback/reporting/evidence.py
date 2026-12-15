"""Conservative content review shared by the live report and offline demonstration."""
import re


def clean(value):
    text = re.sub(r"(?i)\bto exit full screen press esc(?:ape)?\b|\bno[_ ]slide\b\s*$", "", value or "")
    return " ".join(text.split()) if any(c.isalnum() for c in text) else ""


def prepare(data):
    slides = data.get("slides", [])
    for i, source in enumerate(slides):
        s = dict(source)
        ocr = s["ocr_text"] = clean(s.get("ocr_text"))
        desc = s["description"] = clean(s.get("description"))
        speech = (s.get("speech") or {}).get("speech_text") or ""
        start, end = s["start_time"], s["end_time"]
        context = {}
        for j, key in [(i-1, "previous"), (i+1, "next")]:
            if 0 <= j < len(slides):
                other = slides[j]
                gap = start-other["end_time"] if j < i else other["start_time"]-end
                if 0 <= gap <= 2:
                    words = ((other.get("speech") or {}).get("speech_text") or "").split()
                    context[key] = " ".join(words[-12:] if j < i else words[:12])
                    if ocr and clean(other.get("ocr_text")) == ocr:
                        context["repeated_text"] = True
        for key, boundary in [("before_cut", start), ("after_cut", end)]:
            words = [w["text"] for w in data.get("unassigned_speech", [])
                     if 0 <= ((w["start"]+w["end"])/2-boundary)*(1 if key=="after_cut" else -1) < 3]
            if words:
                context[key] = " ".join(words)
        s["context_only"] = context
        reason = ""
        if s.get("slide_verified") is False or not ocr:
            reason = "No usable slide text. Inspect the frame before giving advice."
        elif not speech.strip():
            reason = ("Possible branding card. " if "logo" in desc.lower() else "") + "No presenter speech in this interval."
        elif len(ocr.split()) < 3:
            reason = "Too little slide text to assess the visual. Check the original frame."
        elif end-start < 4 or len(speech.split()) < 7:
            reason = "Short fragment. Review the surrounding speech before judging alignment."
        elif re.search(r"(?i)\b(?:school\s*vicky|vicky data)\b", speech) and re.search(r"(?i)\b(?:school\s*wiki|wikidata)\b", ocr):
            reason = "Possible name or domain transcription error. Check the audio before editing the slide."
        elif context.get("repeated_text") or context.get("after_cut") and speech.rstrip().endswith((",", " and", " or")):
            reason = "Speech may continue across a cut. Review adjacent words together."
        s["review_reason"] = reason
        yield s


def offline_review(s):
    if s["review_reason"]:
        return s["review_reason"]
    spoken = s["speech"]["speech_text"].lower()
    tokens = re.findall(r"\w+", s["ocr_text"].lower())
    anchors = list(dict.fromkeys(t for t in tokens if len(t) > 4 and
                    t not in {"these","those","about","which","there","their","school"} and
                    re.search(r"\b"+re.escape(t)+r"\b", spoken)))
    if anchors:
        return "Shared wording: " + ", ".join(anchors[:3]) + ". Try pointing to the matching text as you introduce it."
    return "Compare the narration with the visual. If the link is unclear, explain what to look at in one sentence."
