"""Deterministic evidence-led coaching candidate. Not a validated quality grader."""
from __future__ import annotations
import math
import re
import statistics
import subprocess
from pathlib import Path
import numpy as np
from speaker_feedback.reporting.rehearsal import phrase
from speaker_feedback.reporting.multimodal_review import tokens, RULES, _informative
from .coaching_redesign import validate, speech_candidates, groups_of, complete, amount_in, GAP

VERSION = "prism-evidence-led-rehearsal-candidate-v1"
RATE_WINDOW_SEC = 30
ENERGY_FRAME_SEC = .020
SAMPLE_RATE = 16000
RELATIVE_QUIET_DB = 15.0
# These are selection/display rules, NOT evidence-based universal presentation targets.
RELATIVE_RATE_RATIO = 1.20
RATE_DELTA = 20
MIN_WINDOW_UNITS = 20

def decode_level(video, duration, ffmpeg="ffmpeg"):
    """Decode first local audio stream; retain only 20ms RMS levels in memory."""
    # Keep timeline origin and pad an initially delayed stream. No files or audio exports.
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error",
           "-protocol_whitelist", "file,pipe", "-i", str(video), "-map", "0:a:0", "-vn",
           "-af", f"aresample={SAMPLE_RATE}:async=1:first_pts=0",
           "-ac", "1", "-ar",str(SAMPLE_RATE), "-f","f32le", "-"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
                       timeout=max(60, int(duration*2+30)))
    if r.returncode:
        raise RuntimeError("Local audio decoding failed.")
    pcm = np.frombuffer(r.stdout, dtype="<f4")
    if not pcm.size or not np.isfinite(pcm).all():
        raise RuntimeError("No usable decoded audio.")
    duration_decoded = len(pcm)/SAMPLE_RATE
    if abs(duration_decoded-duration)>1.0:
        raise RuntimeError("Audio/video duration mismatch; do not assume timestamps are aligned.")
    n = int(SAMPLE_RATE*ENERGY_FRAME_SEC)
    pcm = pcm[:len(pcm)//n*n].reshape(-1,n)
    db = 20*np.log10(np.maximum(np.sqrt(np.mean(pcm**2,axis=1)),1e-8))
    return db, duration_decoded

def exact_quote(g):
    return dict(start=float(g[0]["start"]), end=float(g[-1]["end"]), text=phrase(g))

def reliable_word(w):
    c=w.get("confidence")
    return isinstance(c,(float,int)) and math.isfinite(c) and 0<=c<=1 and c>=.60

def good_excerpt(g):
    # Scores are routing hints, not calibrated correctness probabilities.
    return len(g)>=4 and sum(reliable_word(w) for w in g)/len(g)>=.8

def words_for_quote(words,q):
    for i,w in enumerate(words):
        if w["start"]!=q["start"]:continue
        for j in range(i,min(len(words),i+100)):
            if words[j]["end"]==q["end"] and phrase(words[i:j+1])==q["text"]:
                return words[i:j+1]
            if words[j]["start"]>q["end"]:break
    return []

def overlap(a,b):
    return a["start"]<b["end"] and b["start"]<a["end"]

def local_energy(db, start, end, reference_start=None, reference_end=None):
    """Exploratory relative low energy, not VAD, silence, or evidence of a speaker's pause."""
    def segment(a,b):
        if not (0<=a<b and b <= len(db)*ENERGY_FRAME_SEC+.02): return np.array([])
        # Use frame centres inside interval.
        lo=max(0,math.ceil(a/ENERGY_FRAME_SEC-.5))
        hi=min(len(db),math.ceil(b/ENERGY_FRAME_SEC-.5))
        return db[lo:hi]
    a=segment(start,end)
    ref=segment(reference_start if reference_start is not None else start,
                reference_end if reference_end is not None else end)
    if len(a)<5 or len(ref)<20:return None
    typical=float(np.percentile(ref,75))
    if typical < -55 or float(np.percentile(ref,90)) - float(np.percentile(ref,10)) < 8:return None
    threshold=typical-RELATIVE_QUIET_DB
    is_low=(a<=threshold)
    best=run=0
    for flag in is_low:
        run=run+1 if flag else 0
        best=max(best,run)
    return dict(low_energy_fraction=float(is_low.mean()),
                longest_low_energy_sec=round(best*ENERGY_FRAME_SEC,3),
                threshold_dbfs=round(threshold,2), reference_q75_dbfs=round(typical,2),
                scope="20 ms RMS; 15 dB below local 75th percentile; not speech/silence classification")

def rate_windows(words,start,duration):
    out=[]
    for i in range(int((duration-start)//RATE_WINDOW_SEC)):
        a=start+i*RATE_WINDOW_SEC;b=a+RATE_WINDOW_SEC
        g=[w for w in words if a<=(w["start"]+w["end"])/2<b]
        if len(g)<MIN_WINDOW_UNITS or not good_excerpt(g):continue
        out.append(dict(start=a,end=b,units=len(g),wpm=60*len(g)/RATE_WINDOW_SEC))
    return out

def choose_pace(words,start,duration,db,exclude):
    windows=rate_windows(words,start,duration)
    if len(windows)<3:return None,windows
    typical=float(statistics.median(w["wpm"] for w in windows))
    groups=[g for g in groups_of(words) if complete(g) and good_excerpt(g)]
    for w in sorted(windows,key=lambda x:(-x["wpm"],x["start"])):
        if any(overlap(w,e) for e in exclude):continue
        if w["wpm"]<typical*RELATIVE_RATE_RATIO or w["wpm"]<typical+RATE_DELTA:
            # Do not force a fast-passage diagnosis.
            break
        eligible=[g for g in groups if w["start"]<=g[0]["start"] and g[-1]["end"]<=w["end"]]
        if not eligible:continue
        g=max(eligible,key=lambda x:(len(x),-x[0]["start"]))
        q=exact_quote(g)
        if len(q["text"])>300: continue
        target=60*w["units"]/typical
        energy=local_energy(db,w["start"],w["end"])
        obs=(f"{w['units']} recognized word units in 30 s ({w['wpm']:.0f}/min), "
             f"versus your median {typical:.0f}/min in comparable 30 s windows. "
             "This is a relative increase, not proof the audience struggled.")
        if energy:
            obs+=f" Longest relative low-energy run: {energy['longest_low_energy_sec']:.2f} s (not measured silence)."
        return dict(kind="relative_pace",title="Make this faster passage easier to follow",
            start=w["start"],end=w["end"],source="Timed ASR + audio" if energy else "Timed ASR",
            observation=obs,evidence=q["text"],quote=q,
            action=(f"Record this 30-second passage again, keeping its meaning and figures. "
                    f"Try taking about {target:.0f} s, close to your own typical rate, "
                    "using the ends of complete thoughts rather than pauses inside phrases."),
            check="Listen without the slides. Compare whether the main point and its supporting detail are easier to recall; keep the original if already clear.",
            priority=False,energy=energy,window=w,median_wpm=typical),windows
    return None,windows

def choose_screen(words,review,slide_rows):
    """Review only previously verified high-overlap intervals; exact phrase in both streams."""
    by_id={r["slide_id"]:r for r in slide_rows}
    withheld=[]
    if review.get("rules")!=RULES:return None,[{"reason":"Unknown review rules"}]
    follow_groups=[g for g in groups_of(words) if complete(g) and good_excerpt(g)]
    def screen_groups(a,b):
        # The OCR interval, not ASR punctuation or a fixed short gap, is the
        # extent of the review. Keep contiguous word excerpts and never
        # diagnose grammar from punctuation or segmentation.
        group=[]
        for w in words:
            if not a<=w["start"]<=w["end"]<=b:continue
            group.append(w)
            if w["text"].rstrip().endswith((".","?","!")) or len(group)>=45:
                if good_excerpt(group):yield group
                group=[]
        if good_excerpt(group):yield group
    for c in sorted((r for r in review["candidates"] if r.get("redundancy")=="review"),
                    key=lambda r:(-r["overlap_fraction"],-r["matched_speech_tokens"],r["start_time"])):
        row=by_id.get(c["slide_id"])
        if not row or row.get("ocr_status")!="produced":continue
        a,b,t=c["start_time"],c["end_time"],c["representative_time"]
        n,m,f=c["speech_tokens"],c["matched_speech_tokens"],c["overlap_fraction"]
        conf=c["ocr_confidence"]
        if not (a<=t<b and 0<=m<=n and n>=RULES["min_speech_tokens"] and
                m>=RULES["min_matched_speech_tokens"] and math.isclose(f,m/n,abs_tol=1e-9)
                and f>=RULES["min_speech_overlap_fraction"] and conf>=RULES["min_ocr_confidence"]
                and c.get("reason") is None):continue
        ocr=tokens(row.get("ocr_text") or "")
        matches=[]
        for g in screen_groups(a,b):
            q=exact_quote(g)
            if not a<=q["start"]<q["end"]<=b or len(q["text"])>300 or not words_for_quote(words,q):continue
            if not any(overlap(q,p) for p in c.get("matched_spans",[])):continue
            spoken=tokens(q["text"])
            excerpt=None
            # Actual literal overlapping subsequence within a complete ASR passage,
            # even if the original matched span straddles two sentence boundaries.
            for length in range(min(14,len(spoken),len(ocr)),4,-1):
                vocabulary={tuple(ocr[j:j+length]) for j in range(len(ocr)-length+1)}
                for i in range(len(spoken)-length+1):
                    x=tuple(spoken[i:i+length])
                    if x in vocabulary and _informative(x):
                        excerpt=" ".join(x);break
                if excerpt:break
            if excerpt:matches.append((len(excerpt.split()),q,excerpt))
        if not matches:
            withheld.append({"slide_id":c["slide_id"],"reason":"No eligible ASR excerpt with a literal shared phrase"})
            continue
        _,q,excerpt=max(matches,key=lambda x:(x[0],-x[1]["start"]))
        follow=None
        for g in follow_groups:
            s,e=g[0]["start"],g[-1]["end"]
            if q["end"]<=s<=q["end"]+3 and e<=b+20:
                v=exact_quote(g)
                if len(v["text"])<=210:follow=v;break
        extra=(" The subsequent recorded passage is shown below (the screen may change); if it already explains the point, keep it." if follow else "")
        return dict(kind="screen_overlap",title="Check whether the slide and speech add different value",
            start=q["start"],end=q["end"],source="Timed ASR + OCR",quote=q,
            observation=(f"{m}/{n} speech tokens ({f:.0%}) in this candidate's "
                         f"interval occur in literal OCR phrase matches. Representative screen at {t:.1f} s; "
                         "this does not prove slide reading."),
            evidence=q["text"],match=excerpt,frame_time=t,slide_id=c["slide_id"],
            image_path=row.get("image_path"),follow=follow,
            action=("Replay the quoted wording with the screen visible. Check whether the matching phrase is correct. "
                    "If you repeat it without explaining it, keep that phrase visible and spend the next sentence explaining its meaning or consequence in your own words."
                    +extra),
            check="After each take, ask what the point means and what additional information was spoken. Retain the clearer version.",
            priority=False),withheld
    return None,withheld

def choose_delivery(words,db,duration,exclude):
    cs=speech_candidates(words)
    order={"question":0,"quantity":1}
    eligible=[]
    for c in cs:
        if c["kind"] not in order:continue
        q=c["quote"]
        if any(overlap(q,x) for x in exclude):continue
        g=words_for_quote(words,q)
        if not good_excerpt(g):continue
        if c["kind"]=="question" and ("?" in c["right"]["text"] or not c["left"]["text"].endswith("?")):continue
        if c["gap_sec"]>=GAP:continue
        a,b=c["left_boundary"]["end"],c["right_boundary"]["start"]
        # Check a neighbourhood, without inferring exact word boundaries from RMS.
        x,y=max(0,a-.20),min(duration,b+.20)
        r=local_energy(db,x,y,max(0,a-1),min(duration,b+1))
        # Withhold if either the audio measurement is unavailable or a substantial
        # relative low-energy stretch is already present.
        if not r or r["longest_low_energy_sec"]>=.25:continue
        eligible.append((order[c["kind"]],c["gap_sec"],q["start"],c,r))
    if not eligible:return None
    _,_,_,c,r=min(eligible,key=lambda x:x[:3])
    q=c["quote"]
    anchor=" ".join(c["left"]["text"].split()[-8:]).rstrip(",")
    if c["kind"]=="question":
        title="Let the audience consider your question"
        action=f"Try a second take with a deliberate beat after “{anchor}”, then continue with your own answer unchanged."
        check="Compare the takes: can someone listening state the question and its answer?"
    else:
        title="Give the concrete figure prominence"
        action=f"Stress the complete figure “{c['amount']}” and its context. Try separating the following thought after “{anchor}” only if it sounds natural."
        check=f"Can a listener recall “{c['amount']}” and explain what it measures?"
    return dict(kind="delivery_practice",title=title,start=q["start"],end=q["end"],source="Timed ASR + audio",
        observation=(f"Estimated word-boundary gap: {c['gap_sec']:.2f} s. "
            f"Longest relative low-energy run near that boundary: {r['longest_low_energy_sec']:.2f} s. "
            "Neither value establishes an exact silence or a delivery fault."),
        evidence=q["text"],quote=q,action=action,check=check,
        energy=r,priority=False)

def keep_evidence(words,exclude):
    # A full, matched quantity can be a useful positive anchor, but not a
    # judgement that the presenter actually emphasized it.
    for g in groups_of(words):
        if not complete(g) or not good_excerpt(g):continue
        q=exact_quote(g); val=amount_in(q["text"])
        if not val or any(overlap(q,e) for e in exclude):continue
        return dict(kind="retain_figure",title="Keep this concrete evidence",start=q["start"],end=q["end"],
            source="Timed ASR",observation="This passage contains a specific quantity. Verify its exact wording.",
            evidence=q["text"],quote=q,
            action=f"Retain “{val}” together with the context that explains it. Check whether a listener understands why this figure matters before shortening the passage.",
            check=f"Can the listener repeat the quantity and explain what it refers to?",priority=False)
    return None

def build(words,review,slide_rows,start,duration,db):
    validate(words)
    if not words or any(w["start"]<start or w["end"]>duration+.10 for w in words):
        raise ValueError("ASR words outside the verified presenter interval")
    entries=[]
    screen,withheld=choose_screen(words,review,slide_rows)
    if screen:entries.append(screen)
    pace,windows=choose_pace(words,start,duration,db,entries)
    if pace:entries.append(pace)
    delivery=choose_delivery(words,db,duration,entries)
    if delivery:entries.append(delivery)
    if len(entries)<3:
        keep=keep_evidence(words,entries)
        if keep:entries.append(keep)
    priority=next((x for x in entries if x["kind"] in ("relative_pace","delivery_practice")),None) or next((x for x in entries if x["kind"]=="screen_overlap"),None)
    if priority:priority["priority"]=True
    entries.sort(key=lambda e:(e["start"],e["end"]))
    if any(overlap(a,b) for a,b in zip(entries,entries[1:])):
        raise RuntimeError("Overlapping selected practice cards")
    for e in entries:
        q=e["quote"]
        g=words_for_quote(words,q)
        if not g:
            raise RuntimeError("Selected excerpt not traceable to original ASR")
    elapsed=max(w["end"] for w in words)-start
    return dict(version=VERSION,scope="Automated rehearsal experiments, not validated deficiencies or quality grades",
        presenter_start_sec=start,duration_sec=duration,recognized_units=len(words),
        recognized_units_per_minute=round(60*len(words)/elapsed,1),
        rate_window_median=statistics.median(w["wpm"] for w in windows) if windows else None,
        rate_windows=windows,screen_candidates=len(review["candidates"]),
        entries=entries,withheld_screen_diagnostics=withheld,
        rules=dict(rate_window_sec=RATE_WINDOW_SEC,min_window_units=MIN_WINDOW_UNITS,
                   rate_ratio=RELATIVE_RATE_RATIO,rate_delta=RATE_DELTA,
                   relative_energy_db=RELATIVE_QUIET_DB,audio_frame_sec=ENERGY_FRAME_SEC,
                   max_cards=3,asr_boundary_heuristic_sec=GAP,all_thresholds="engineering selection rules, not calibrated quality thresholds"))
