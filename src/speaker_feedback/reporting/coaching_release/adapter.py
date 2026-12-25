"""Live adapter for the approved Phase 15G/15H plan; no new model inference."""
from pathlib import Path
import json
import math
import copy
import shutil
from .actionable import build
from .final_coaching import decode_level
from .render_polished import render
from speaker_feedback.reporting.multimodal_review import RULES

def audio_levels(video, duration):
    path=shutil.which("ffmpeg")
    if not path:
        from imageio_ffmpeg import get_ffmpeg_exe
        path=get_ffmpeg_exe()
    return decode_level(Path(video),duration,ffmpeg=path)

def focus_from_plan(plan):
    """Use the exact saved plan; never select a second independent UI recommendation."""
    by_id={e["id"]:e for e in plan["entries"]}
    ids=plan["priority_ids"] or plan["verification_ids"] or plan["retention_ids"] or list(by_id)
    if not ids:return {"coaching_release":True,"entry":None}
    return {"coaching_release":True,"entry":by_id[ids[0]]}

def write_coaching(run_dir,video,words,start,duration,review=None,rows=None,title="Your presentation",on_focus=None):
    out=Path(run_dir);duration=float(duration);start=float(start)
    if not math.isfinite(duration) or not 0<=start<duration:
        raise ValueError("Presenter start must be inside the recording.")
    if not words:raise ValueError("No recognizable presenter speech after the selected start time.")
    screen_available=review is not None
    review=review if screen_available else dict(rules=RULES,candidates=[])
    rows=rows if rows is not None else []
    # Use exactly the JSON representation persisted as evidence. Whisper may
    # return numeric scalar subclasses (e.g. numpy.float64) that serialize
    # correctly but are rejected by the frozen strict built-in-type validator.
    # No sorting, rounding, filtering, or inventing timestamps is performed.
    words,review,rows=json.loads(json.dumps([words,review,rows],ensure_ascii=False,allow_nan=False))
    db,audio_duration=audio_levels(video,duration)
    plan=build(words,review,rows,start,duration,db,screen_available=screen_available)
    if sum(s["word_units"] for s in plan["sections"])!=len(words) or sum(w["units"] for w in plan["rate_windows"])!=len(words):
        raise RuntimeError("Coaching coverage does not conserve recognized units.")
    if any((a["start"],a["end"])>(b["start"],b["end"]) for a,b in zip(plan["entries"],plan["entries"][1:])):
        raise RuntimeError("Coaching entries are not chronological.")
    before=copy.deepcopy(plan)
    guide=out/"presentation_feedback_report.pdf"
    diagnostics=out/"coaching_diagnostics.pdf"
    render(guide,plan,out,title)
    render(diagnostics,plan,out,title,report_kind="diagnostics")
    if plan!=before:raise RuntimeError("Report renderer changed coaching evidence.")
    (out/"coaching_evidence.json").write_text(json.dumps(plan,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    if on_focus:on_focus(focus_from_plan(plan))
    return guide,diagnostics,plan,audio_duration
