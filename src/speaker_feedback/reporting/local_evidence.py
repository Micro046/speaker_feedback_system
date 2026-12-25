"""Local evidence assembly: preserve exact text and time boundaries."""
from bisect import bisect_right
from collections import Counter
import math
from .offline_pdf import description_status

def text_of(words):
    return " ".join(w["text"].strip() for w in words)

def outside_passages(words,segments):
    """Separate unassigned words by candidate gaps (not one concatenated transcript)."""
    ends=sorted(float(s["end_time"]) for s in segments)
    groups={}
    for word in words:
        mid=(float(word["start"])+float(word["end"]))/2
        bucket=bisect_right(ends,mid)
        groups.setdefault(bucket,[]).append(word)
    return [dict(start=min(float(w["start"]) for w in group),
                 end=max(float(w["end"]) for w in group),
                 units=len(group),text=text_of(group))
            for group in groups.values()]

def assemble_records(speech,extraction,descriptions,assign):
    from .rehearsal import words_from_speech
    segments=extraction["segments"]
    words=words_from_speech(speech)
    # Keep the same timestamped word definition as the tested temporal baseline.
    if any(not math.isfinite(float(w[k])) for w in words for k in ("start","end")):
        raise ValueError("Nonfinite ASR timing")
    if len({s["slide_id"] for s in segments})!=len(segments):
        raise ValueError("Duplicate candidate IDs")
    assigned,outside=assign({"segments_raw":speech.get("segments_raw",[])},segments)
    # Word conservation is exact, including duplicate lexical tokens.
    if Counter(id(w) for w in words)!=Counter(id(w) for w in
        [w for group in assigned.values() for w in group]+outside):
        raise RuntimeError("Word conservation failed")
    result=[]
    from .evidence import name_conflict
    for s in segments:
        group=assigned[s["slide_id"]]
        if any(not s["start_time"]<=(float(w["start"])+float(w["end"]))/2<s["end_time"] for w in group):
            raise RuntimeError("Word assigned outside interval")
        ocr=s.get("ocr_text") or ""
        spoken=text_of(group)
        d=descriptions.get(s["slide_id"])
        desc,status=description_status(d["raw_description"],d["limit_reached"],ocr,spoken) if d else ("","unavailable")
        if not spoken: review="No assigned presenter speech in this interval."
        elif not ocr: review="No usable OCR text. Inspect the frame before judging speech–slide alignment."
        elif name_conflict(spoken,ocr): review="Possible transcription conflict. Check the audio before editing the slide."
        else: review="Inspect the frame and replay the corresponding speech. No semantic alignment or delivery judgment is asserted."
        result.append(dict(slide_id=s["slide_id"],start_time=s["start_time"],end_time=s["end_time"],
            ocr_text=ocr,ocr_status=s.get("ocr_status"),ocr_backend=s.get("ocr_backend"),
            description=desc,description_status=status,speech_text=spoken,assigned_word_units=len(group),
            image_path=s.get("image_path"),ocr_best_time=s.get("ocr_best_time"),local_review=review))
    return words,result,outside_passages(outside,segments)
