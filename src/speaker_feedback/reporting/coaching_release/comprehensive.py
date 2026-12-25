"""Evidence-led English coaching preview. No model generation, no quality grades.
Every heuristic is a review trigger, not a calibrated presentation standard.
"""
from __future__ import annotations
import math
import re
import statistics
from decimal import Decimal
from collections import Counter
from .final_coaching import (good_excerpt, exact_quote, words_for_quote, local_energy,
    choose_screen, reliable_word, overlap, RATE_WINDOW_SEC, MIN_WINDOW_UNITS,
    RELATIVE_RATE_RATIO, RATE_DELTA)
from .coaching_redesign import validate, speech_candidates, groups_of, complete, GAP, amount_in
from speaker_feedback.reporting.multimodal_review import RULES, STOP, tokens
from speaker_feedback.reporting.rehearsal import passages, phrase

VERSION = "comprehensive-evidence-preview-v2"
SECTION_SEC = 120
MIN_COMPARABLE_SEC = 20
ROLE = r"(?:train(?:ing)?|test(?:ing)?|validat(?:ion|ing)|accuracy|precision|recall|error rate|total(?: number| count)?)"
QUAL = r"(?:at least|at most|more than|less than|up to|about|around|roughly|approximately|over|under|nearly|almost)"
NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:st|nd|rd|th)?"
UNIT = r"(?:%|percent|images?|samples?|examples?|records?|observations?|cases?|participants?|documents?|items?|patients?|students?|seconds?|minutes?|hours?|days?|years?|epochs?|iterations?|dollars?|euros?|pounds?)"
# Only explicit nearby roles. No generic unaligned number matching, spoken-number conversion,
# inferred sums, or automatic correction. Unlabeled numbers remain unassessed.
N = rf"(?:(?P<qual>{QUAL})\s+)?(?P<num>{NUM})(?:\s*(?P<unit>{UNIT})(?!\w))?"
AFTER = re.compile(rf"(?<![\w.\-+/$€£]){N}\s+(?:for\s+)?(?P<role>{ROLE})(?!\w)", re.I)
BEFORE = re.compile(rf"\b(?P<role>{ROLE})(?:\s+(?:set|split|subset|samples|images|count))?\s*(?::|=|\bis\b|\bwas\b|\bcontains\b|\bconsists of\b|\bof\b)\s*{N}(?![\w.])", re.I)
UNIT_FAMILY = {"%":"percent", "percent":"percent"}
for unit in ("image","sample","example","record","observation","case","participant","document","item","patient","student","second","minute","hour","day","year","epoch","iteration","dollar","euro","pound"):
    UNIT_FAMILY[unit]=UNIT_FAMILY[unit+"s"]=unit

def role_name(name):
    name=name.lower()
    if name.startswith("train"): return "training"
    if name.startswith("test"): return "testing"
    if name.startswith("validat"): return "validation"
    if name.startswith("total"): return "total"
    return name

def labeled_values(text):
    out=[]
    occupied=set()
    for pattern in (BEFORE, AFTER):
        for m in pattern.finditer(text):
            ns=m.span("num"); raw=m.group("num").lower()
            # Don't extract a number from a larger numeric expression, negative, range, currency,
            # ratio or identifier. A trailing ordinal is explicitly marked ambiguous.
            if any(i in occupied for i in range(*ns)):continue
            if re.search(r"(?:\d\s*[-–—/]\s*|[$€£]|[+\-])$",text[max(0,ns[0]-12):ns[0]]):continue
            if re.match(r"\s*[-–—/]\s*\d",text[ns[1]:]):continue
            # Avoid role-as-adjective (training epochs, test accuracy, validation loss).
            if pattern is AFTER and re.match(r"\s+(?:epochs?|iterations?|hours?|days?|years?|minutes?|seconds?|accuracy|precision|recall|loss|error|score)\b",text[m.end():],re.I):continue
            ordinal=bool(re.search(r"(?:st|nd|rd|th)$",raw))
            val=Decimal(re.sub(r"(?:st|nd|rd|th)$","",raw).replace(",",""))
            role=role_name(m.group("role"))
            unit=UNIT_FAMILY.get((m.group("unit") or "").lower(),"unspecified")
            # Values without explicit units are comparable only with another unspecified unit.
            if role in ("accuracy","precision","recall","error rate") and unit!="percent":continue
            out.append(dict(role=role,value=str(val.normalize()),unit=unit,qualifier=m.group("qual"),
                ordinal=ordinal,text=m.group(),start=m.start(),end=m.end()))
            occupied.update(range(*ns))
    return sorted(out,key=lambda r:r["start"])

def contiguous(words,a,b):
    """Candidate-local complete contiguous source segments. Never join across a long gap."""
    group=[]
    for w in words:
        if not a<=w["start"]<=w["end"]<=b:
            if group:yield group;group=[]
            continue
        if group and (w["start"]-group[-1]["end"]>1.6 or len(group)>=45):
            yield group;group=[]
        group.append(w)
        if w["text"].rstrip().endswith((".","?","!")):
            yield group;group=[]
    if group:yield group

def window_quote(group, lo, hi, padding=6):
    # Character offsets in normalized, original ASR words.
    positions=[];cursor=0
    for w in group:
        s=" ".join(w["text"].split())
        positions.append((cursor,cursor+len(s)));cursor+=len(s)+1
    hit=[i for i,(a,b) in enumerate(positions) if a<hi and lo<b]
    if not hit:return None
    subset=group[max(0,hit[0]-padding):min(len(group),hit[-1]+padding+1)]
    if not good_excerpt(subset):return None
    return exact_quote(subset)

def distinct_by_role(rows):
    groups={}
    for r in rows:groups.setdefault(r["role"],[]).append(r)
    # Consecutive repeats are OK; inconsistent values/units/qualifiers are ambiguous.
    return {k:v for k,v in groups.items() if len({(r["value"],r["unit"],r["qualifier"],r["ordinal"]) for r in v})==1}

def numeric_differences(ocr,groups,audit=None):
    """Inspect every explicit role; record why comparisons were withheld.
    Ambiguity is assessed before confidence filtering, including noisy repeats.
    """
    screen_all=labeled_values(ocr)
    screen=distinct_by_role(screen_all)
    spoken=[]
    for g in groups:
        raw=exact_quote(g)["text"]
        for x in labeled_values(raw):
            # One shared source excerpt for roles from the same reliable thought.
            q=exact_quote(g) if good_excerpt(g) and len(raw)<=300 else window_quote(g,x["start"],x["end"])
            if q is None and good_excerpt(g) and len(raw)<=400:
                q=exact_quote(g)
            pos=0;hit_words=[]
            for w in g:
                end=pos+len(" ".join(w["text"].split()))
                if pos<x["end"] and x["start"]<end:hit_words.append(w)
                pos=end+1
            x=dict(x,quote=q,low_confidence=not all(reliable_word(w) for w in hit_words))
            spoken.append(x)
    found=[];statuses=[]
    distinct=distinct_by_role(spoken)
    for role in sorted({x["role"] for x in screen_all+spoken}):
        sr=[x for x in screen_all if x["role"]==role]
        pr=[x for x in spoken if x["role"]==role]
        if not sr:status="missing_explicit_ocr_role_value"
        elif not pr:status="missing_explicit_asr_role_value"
        elif role not in screen or role not in distinct:status="ambiguous_role_values"
        else:
            s=screen[role][0]
            p=next((x for x in distinct[role] if x["quote"]),None)
            if p is None:status="unreliable_asr_context"
            elif s["unit"]!=p["unit"]:status="units_not_comparable"
            elif s["qualifier"] or p["qualifier"] or s["ordinal"]:status="qualified_value_or_ordinal_ocr"
            elif Decimal(s["value"])==Decimal(p["value"]) and not p["ordinal"]:status="same_value"
            else:
                status="verify_recognition"
                found.append(dict(role=role,screen=s,spoken=p))
        statuses.append(dict(role=role,status=status,ocr_expressions=sr,asr_expressions=pr))
    if audit is not None:
        audit["numeric_roles"]=statuses
        audit["explicit_ocr_expression_count"]=len(screen_all)
        audit["explicit_asr_expression_count"]=len(spoken)
    return found

def one_edit(a,b):
    if a==b or abs(len(a)-len(b))>1:return False
    if len(a)==len(b):return sum(x!=y for x,y in zip(a,b))==1
    if len(a)>len(b):a,b=b,a
    return any(a==b[:i]+b[i+1:] for i in range(len(b)))

def content(t):
    return t.isalpha() and len(t)>=4 and t not in STOP

def near_terms(ocr,groups):
    """Possible recognition discrepancy, never an automatic spelling/terminology fix.
    Require matched same-side informative neighbours, distinct spellings, and no
    identical occurrence of either alternative in the opposing text. Repeated
    spellings must have an unambiguous alternative in the local context.
    """
    ss=tokens(ocr);sc=set(ss); found=[]
    for g in groups:
        if not good_excerpt(g):continue
        pairs=[(t,i) for i,w in enumerate(g) for t in tokens(w["text"])]
        ts=[t for t,_ in pairs];tc=set(ts)
        for i,t in enumerate(ts):
            if not content(t) or t in sc:continue
            near=set(ts[max(0,i-5):i]+ts[i+1:i+6])
            for j,s in enumerate(ss):
                if not content(s) or s in tc:continue
                # Exclude simple singular/plural and common inflection variations.
                if s.rstrip("s")==t.rstrip("s") or not one_edit(s,t):continue
                if any(a+b==c for a,c in ((s,t),(t,s)) for b in ("s","es","d","ed","ing")):continue
                context=set(ss[max(0,j-5):j]+ss[j+1:j+6])
                # Keep shared anchors on the same side of the differing term.
                # Unordered bag overlap can confuse two separate concepts.
                tl=[x for x in ts[max(0,i-5):i] if content(x)]
                tr=[x for x in ts[i+1:i+6] if content(x)]
                sl=[x for x in ss[max(0,j-5):j] if content(x)]
                sr=[x for x in ss[j+1:j+6] if content(x)]
                left=set(tl)&set(sl);right=set(tr)&set(sr)
                nearest_left=bool(tl and sl and tl[-1]==sl[-1])
                nearest_right=bool(tr and sr and tr[0]==sr[0])
                supported=(nearest_left and nearest_right) or (
                    len(tl)>=2 and len(sl)>=2 and tl[-2:]==sl[-2:]) or (
                    len(tr)>=2 and len(sr)>=2 and tr[:2]==sr[:2])
                anchors=sorted(left|right)
                if not supported or len(anchors)<2:continue
                wi=pairs[i][1]
                qg=g[max(0,wi-5):min(len(g),wi+6)]
                if not good_excerpt(qg):continue
                found.append(dict(screen_term=s,asr_term=t,anchors=anchors,
                    screen_context=" ".join(ss[max(0,j-5):j+6]),quote=exact_quote(qg),
                    low_confidence=not reliable_word(g[wi])))
    # De-duplicate repeated detections; ambiguous alternative spellings are withheld.
    result=[]
    for t in sorted({x["asr_term"] for x in found}):
        a=[x for x in found if x["asr_term"]==t]
        if len({x["screen_term"] for x in a})==1 and len({x["asr_term"] for x in found if x["screen_term"]==a[0]["screen_term"]})==1:
            result.append(max(a,key=lambda x:(len(x["anchors"]),not x["low_confidence"],-x["quote"]["start"])))
    return result

def screen_eligible(c,row):
    if not row or row.get("ocr_status")!="produced" or not row.get("ocr_text"):return False
    # For labeled facts, a few speech tokens may suffice, unlike overlap.
    return (c.get("reason") in (None,"too_little_speech_for_overlap")
            and isinstance(c.get("ocr_confidence"),(int,float)) and c["ocr_confidence"]>=RULES["min_ocr_confidence"]
            and c.get("representative_time") is not None and c["start_time"]<=c["representative_time"]<c["end_time"]
            and row.get("ocr_best_time")==c["representative_time"]
            and bool(row.get("image_path")))

def scene_check(words,c,row,audit=None):
    if audit is not None:
        audit.update(slide_id=c["slide_id"],eligible=screen_eligible(c,row),
            reason=c.get("reason") or (None if screen_eligible(c,row) else "missing_or_ineligible_ocr_evidence"),numeric_roles=[],near_terms=[])
    if not screen_eligible(c,row):return None
    a,b=c["start_time"],c["end_time"]
    g=list(contiguous(words,a,b))
    nums=numeric_differences(row["ocr_text"],g,audit)
    terms=near_terms(row["ocr_text"],g)
    if audit is not None:
        audit["near_terms"]=terms
        audit["contiguous_speech_groups"]=len(g)
    if not nums and not terms:return None
    checks=[]
    for v in nums:
        s,p=v["screen"],v["spoken"]
        checks.append(dict(type="labeled_number",role=v["role"],ocr=s["text"],asr=p["text"],
            quote=p["quote"],ordinal=p["ordinal"],
            note=("ASR contains an ordinal; its intended number is uncertain." if p["ordinal"] else "Different numeric text near the same label.")+(" Low or missing ASR confidence in the expression." if p.get("low_confidence") else "")))
    for v in terms:
        checks.append(dict(type="near_term",ocr=v["screen_context"],asr=v["asr_term"],
            quote=v["quote"],anchors=v["anchors"],note=f"Similar spelling near shared words: {', '.join(v['anchors'])}." + (" Low or missing ASR confidence in the term." if v['low_confidence'] else "")))
    checks.sort(key=lambda v:v["quote"]["start"])
    lo=min(v["quote"]["start"] for v in checks);hi=max(v["quote"]["end"] for v in checks)
    kind="source_comparison"
    return dict(kind=kind,title="Verify slide figures and wording" if nums else "Verify the recognized wording",
        start=lo,end=hi,source="OCR + timed ASR (possible recognition discrepancy)",priority_score=90 if nums else 32,
        slide_id=c["slide_id"],frame_time=c["representative_time"],image_path=row.get("image_path"),
        observation="The two automatic readings differ. This may be recognition noise, a change within the screen interval, or a spoken mismatch.",
        comparisons=checks,
        action="Open the slide at the indicated frame and listen to each ASR excerpt. Check each labelled value or term separately. If the audio matches the slide and your intended claim, ignore the automatic discrepancy. Otherwise rehearse the verified value or term with its label; do not replace words using OCR alone.",
        check="Check the actual slide and audio, then ask a listener to repeat the intended value or term and what it refers to.")

def all_rate_windows(words,start,end,db):
    out=[];a=start
    while a<end-1e-7:
        b=min(end,a+RATE_WINDOW_SEC);g=[w for w in words if a<=(w["start"]+w["end"])/2<b]
        eligible=b-a>=MIN_COMPARABLE_SEC-1e-6 and len(g)>=MIN_WINDOW_UNITS and good_excerpt(g)
        out.append(dict(start=a,end=b,units=len(g),wpm=round(60*len(g)/(b-a),2),
            eligible=eligible,partial=b-a<RATE_WINDOW_SEC-1e-6,reason=None if eligible else ("partial_window" if b-a<MIN_COMPARABLE_SEC-1e-6 else "sparse_or_uncertain_ASR"),
            energy=local_energy(db,a,b) if db is not None else None))
        a=b
    rates=[x["wpm"] for x in out if x["eligible"] and not x["partial"]]
    median=statistics.median(rates) if len(rates)>=3 else None
    for w in out:
        w["faster"]=bool(w["eligible"] and median is not None and w["wpm"]>=median*RELATIVE_RATE_RATIO and w["wpm"]>=median+RATE_DELTA)
    return out,median

def pace_cards(words,windows,median):
    # One exercise per contiguous faster run, not one per arbitrary fixed time or video.
    clusters=[]
    for w in windows:
        if not w["faster"]:continue
        if clusters and abs(clusters[-1][-1]["end"]-w["start"])<1e-6:clusters[-1].append(w)
        else:clusters.append([w])
    groups=[g for g in groups_of(words) if complete(g) and good_excerpt(g)]
    out=[]
    for group in clusters:
        w=max(group,key=lambda e:(e["wpm"],-e["start"]))
        eligible=[g for g in groups if w["start"]<=g[0]["start"] and g[-1]["end"]<=w["end"]]
        q=exact_quote(max(eligible,key=len)) if eligible else None
        elapsed=sum(v["end"]-v["start"] for v in group)
        units=sum(v["units"] for v in group)
        rate=60*units/elapsed
        delta=rate-median
        relative=100*delta/median
        borderline=len(group)==1 and relative<25 and delta<30
        # Priority is relative evidence coverage, not a speech-quality rating.
        score=35 if borderline else min(58,46+4*(len(group)-1))
        observation=(f"{units} recognized word units in {elapsed:.0f}s ({rate:.0f}/min); "
            f"your median comparable window is {median:.0f}/min (+{relative:.0f}%). ")
        if len(group)>1:
            observation+=f"Across {len(group)} consecutive windows, {min(v['wpm'] for v in group):.0f}–{max(v['wpm'] for v in group):.0f}/min."
        if borderline:observation+=" This is only slightly above the review threshold."
        action=("Replay the entire interval, including the quoted source excerpt. " if q else
                "Replay the entire time window; no reliable complete sentence was selected. ")
        action+=("Mark each complete thought in your own recording; record a second take with clearer separation. "
                 "If the time budget is fixed, remove only nonessential repetition. Preserve figures, conditions and qualifications.")
        out.append(dict(kind="relative_pace",title="Compare this faster passage with your usual pace",
            start=group[0]["start"],end=group[-1]["end"],source="Timed ASR",priority_score=score,
            quote=q,observation=observation,action=action,
            check="Ask a listener to state the main point and one specific detail from each take. Keep the version that communicates both clearly.",
            window=w,group_windows=[v["start"] for v in group],median_wpm=median,
            aggregate=dict(units=units,elapsed_sec=elapsed,units_per_min=rate,relative_percent=relative,
                peak_wpm=w["wpm"],window_count=len(group),borderline=borderline)))

    return out

def delivery_candidates(words,db,duration):
    out=[]
    for c in speech_candidates(words):
        q=c["quote"];g=words_for_quote(words,q)
        if not good_excerpt(g):continue
        # Recover the full preceding thought if legacy segmentation began mid-sentence.
        # Withhold if its beginning cannot be located within a readable source excerpt.
        index=next((i for i,w in enumerate(words) if w is g[0]),None)
        if index is None:continue
        k=index
        while k>0 and words[k]["start"]-words[k-1]["end"]<=1.6 and not words[k-1]["text"].rstrip().endswith((".","?","!")):
            k-=1
            if index-k>24:break
        if index-k>24:continue
        if k<index:
            g=words[k:index]+g
            if len(g)>55 or len(exact_quote(g)["text"])>400 or not good_excerpt(g):continue
            left_words=[w for w in g if w["end"]<=c["left"]["end"]]
            if not left_words:continue
            c=dict(c,quote=exact_quote(g),left=exact_quote(left_words))
            q=c["quote"]
        kind=c["kind"];l=c["left"]["text"];r=c["right"]["text"]
        # A lower-case fragment after an ASR cut is not a complete context.
        if not l or not (l[0].isupper() or l[0].isdigit()):continue
        if kind=="question" and ("?" in r or not l.endswith("?")):continue
        if kind not in ("question","quantity","contrast","reason","sequence","example"):continue
        a,b=c["left_boundary"]["end"],c["right_boundary"]["start"]
        if c["gap_sec"]>=GAP:continue
        energy=local_energy(db,max(0,a-.2),min(duration,b+.2),max(0,a-1),min(duration,b+1)) if db is not None else None
        # If existing separation is suggested by the waveform, don't prescribe a pause.
        if energy is None or energy["longest_low_energy_sec"]>=.25:continue
        name,action,check={
            "question":("Let the listener consider your question","Deliver the complete question, then give a listener time to consider it before the following statement.","Can they state the question and the response?"),
            "quantity":("Make the figure and its meaning memorable",f"Keep the complete expression “{c['amount']}”. Emphasize it and its context before the next thought; do not round or remove qualifiers.",f"Can they recall “{c['amount']}” and explain what it refers to?"),
            "contrast":("Make the two sides of your contrast distinct",f"Stress the transition “{c['marker']}” between these two quoted parts. Keep both claims, especially qualifications and negations.","Can they explain both sides without reversing the contrast?"),
            "reason":("Make your claim and explanation distinct",f"Deliver the first part as one thought. Use the existing “{c['marker']}” to connect it to the second part.","Can they explain the claim and the reason supplied?"),
            "sequence":("Make the next step easy to follow",f"Separate the two steps at your existing transition “{c['marker']}”; keep their order and technical terms.","Can they repeat the steps in the correct order?"),
            "example":("Connect your example to the main point","Keep the preceding statement and introduce the actual example distinctly; avoid adding an example that changes your claim.","Can they state what your example illustrates?"),
        }[kind]
        # Give the presenter a concrete rehearsal script without rewriting technical claims.
        # The two exact ASR excerpts are the practice blocks.
        target=c.get("amount") if kind=="quantity" else c.get("marker")
        focus={
            "question":"Finish the first quoted question, leave a beat for a listener to think, then speak the second quoted part.",
            "quantity":f"Say “{c.get('amount', '')}” with its surrounding qualification in the first block; then continue with the second block.",
            "contrast":f"Speak the first block as one thought; stress “{c.get('marker', '')}” at the start of the transition into the second. Make the difference audible without changing either claim.",
            "reason":f"Finish the first block; make the connecting word “{c.get('marker', '')}” audible, then explain the second block.",
            "sequence":f"Say the first block in its existing order, then start the next block with “{c.get('marker', '')}”. If the first block contains several steps, divide it at complete thoughts, not mid-term.",
            "example":"Finish the first block, introduce the second block explicitly as your example, and retain its actual details.",
        }[kind]
        keep={"question":"Keep the question and its following statement together.",
              "contrast":"Keep your existing contrast and both quoted claims.",
              "reason":"Keep the reason connector and the explanation.",
              "sequence":"Keep the order of your existing statements and the transition.",
              "example":"Keep the actual example next to the preceding point.",
              "quantity":"Keep the full figure and its surrounding context."}[kind]
        out.append(dict(kind="delivery_"+kind,title=name,start=q["start"],end=q["end"],quote=q,
            left=c["left"],right=c["right"],source="Timed ASR + relative audio energy",
            priority_score={"question":45,"quantity":44,"contrast":42,"reason":38,"sequence":36,"example":40}[kind],
            observation=f"ASR-estimated boundary gap {c['gap_sec']:.2f}s; nearby low-energy run {energy['longest_low_energy_sec']:.2f}s. Try the alternate phrasing/timing, not a mandatory pause.",
            action=focus,check=check,keep=keep,practice_target=target,energy=energy,boundary_sec=a))
    return out

def retention_candidate(words,entries,screen_available):
    """Optional example of an existing communicative structure to retain, not a grade.
    No automatic commendation of the correctness of figures. In mixed recordings
    numerical reinforcement is omitted because the two readings may disagree.
    """
    gs=list(passages(words))
    for left,right in zip(gs,gs[1:]):
        l,r=phrase(left),phrase(right)
        gap=right[0]["start"]-left[-1]["end"]
        if not (3<=len(left)<=12 and 6<=len(right)<=30 and
                re.match(r"^(what|why|how|when|where|who|which)\b",l,re.I) and l.endswith("?") and
                r.endswith(".") and .65<=gap<=2.0 and good_excerpt(left+right) and
                len(phrase(left+right))<=280):continue
        q=exact_quote(left+right)
        if any(overlap(q,e) for e in entries):continue
        return dict(kind="retain_question",title="Keep this question and follow-up together",start=q["start"],end=q["end"],
            source="Timed ASR",quote=q,priority_score=15,
            observation=f"A direct question is followed by a statement; ASR boundary gap {gap:.2f}s. This is an existing structure, not a proven delivery strength.",
            action=f"Keep your question “{l}” with the following explanation as a reference take. Keep the existing separation unless a second take communicates the point more clearly.",
            check="Ask a listener to answer the question after hearing the passage; preserve it if the answer is clear.")
    if not screen_available:
        for i,g in enumerate(gs):
            if not complete(g) or not good_excerpt(g):continue
            val=amount_in(phrase(g))
            if not val:continue
            if re.match(r"^(it|this|that|these|those|they)\b",phrase(g),re.I):
                if not i or not complete(gs[i-1]) or g[0]["start"]-gs[i-1][-1]["end"]>1.6:continue
                g=gs[i-1]+g
            q=exact_quote(g)
            if len(q["text"])>300 or any(overlap(q,e) for e in entries):continue
            return dict(kind="retain_context",title="Keep the figure with its context",start=q["start"],end=q["end"],
                source="Timed ASR",quote=q,priority_score=12,
                observation="This statement contains a concrete figure and surrounding context. Its recognition and factual accuracy are not independently verified.",
                action=f"Verify “{val}” against your recording. Keep its complete context and qualifiers when shortening or rehearsing the statement.",
                check="Ask a listener to recall the figure and what it measures.")
    return None

def coverage_screens(review,rows,start,duration):
    out=[];cursor=start;seen=set()
    for c in review["candidates"]:
        a,b=float(c["start_time"]),float(c["end_time"])
        if not (0<=a<b<=duration+.10) or c["slide_id"] in seen:raise ValueError("Invalid candidate timeline")
        seen.add(c["slide_id"])
        if b<=start:continue
        a=max(start,a);b=min(duration,b)
        if a<cursor-1e-6:raise ValueError("Overlapping screen candidates")
        if a>cursor+1e-6:out.append(dict(start=cursor,end=a,slide_id=None,status="No retained screen",review_reason="No candidate; not proof there was no slide"))
        row=rows.get(c["slide_id"])
        if not row:status="No OCR row"
        elif screen_eligible(c,row):status="Comparable OCR"
        else:status="Review limited"
        out.append(dict(start=a,end=b,slide_id=c["slide_id"],status=status,review_reason=c.get("reason"),
            ocr_tokens=c.get("ocr_tokens"),overlap_fraction=c.get("overlap_fraction"),
            text_count_flag=c.get("text_load")=="review"))
        cursor=b
    if cursor<duration-1e-7:out.append(dict(start=cursor,end=duration,slide_id=None,status="No retained screen",review_reason="No candidate; not proof there was no slide"))
    return out

def build(words,review,slide_rows,start,duration,db=None,screen_available=True):
    validate(words)
    if not (math.isfinite(start) and math.isfinite(duration) and 0<=start<duration):raise ValueError("Invalid presenter interval")
    if not words or any(w["start"]<start or w["end"]>duration+.10 for w in words):raise ValueError("ASR outside presenter interval")
    if review.get("rules")!=RULES:raise ValueError("Frozen review rules changed")
    rows={r["slide_id"]:r for r in slide_rows}
    if len(rows)!=len(slide_rows):raise ValueError("Duplicate OCR source rows")
    windows,median=all_rate_windows(words,start,duration,db)
    ledger=coverage_screens(review,rows,start,duration) if screen_available else []
    entries=[];unselected=[];source_diagnostics=[]
    for c in review["candidates"]:
        row=rows.get(c["slide_id"])
        audit={}
        card=scene_check(words,c,row,audit)
        source_diagnostics.append(audit)
        if card:entries.append(card)
        elif row:
            e,withheld=choose_screen(words,dict(rules=RULES,candidates=[c]),[row])
            if e:
                e["priority_score"]=60
                e["title"]="Check what your speech adds to this slide"
                e["observation"]=f"{c['matched_speech_tokens']}/{c['speech_tokens']} speech tokens match OCR phrases ({c['overlap_fraction']:.0%}) in this screen interval. This is wording overlap, not evidence of reading."
                e["action"]=("Replay the shared phrase and the following quoted passage. Check whether the follow-up already explains the point; if so, retain it. Otherwise keep the key phrase visible and use the spoken time for its meaning or a relevant example." if e.get("follow") else "Replay the shared phrase with the slide. Keep the key phrase visible and try explaining its meaning or giving a relevant example instead of repeating it; retain the original if clearer.")
                entries.append(e)
            unselected.extend(withheld)
    for e in pace_cards(words,windows,median):
        entries.append(e)
    # Additional specific delivery opportunities per part of the talk, selected
    # by evidence and non-overlap rather than forced three-card total.
    ds=delivery_candidates(words,db,duration)
    previous_kinds=[]
    for section in range(math.ceil((duration-start)/SECTION_SEC)):
        a=start+section*SECTION_SEC;b=min(duration,a+SECTION_SEC)
        candidates=[e for e in ds if a<=e["start"]<b]
        relevant=[e for e in candidates if not any(overlap(e,x) for x in entries)]
        # Prefer varied coaching over repetitive instructions to pause.
        relevant.sort(key=lambda e:(e["kind"] in previous_kinds,-e["priority_score"],e["start"]))
        if relevant:
            e=relevant[0];entries.append(e);previous_kinds.append(e["kind"])
        for e in candidates:
            if not any(e is x for x in entries):
                unselected.append(dict(kind=e["kind"],start=e["start"],end=e["end"],reason="overlap or similar delivery cue not selected for this section"))
    if (retained:=retention_candidate(words,entries,screen_available)):
        entries.append(retained)
    entries.sort(key=lambda e:(e["start"],e["end"],e["kind"]))
    strength_notes=[];first_by_skill={}
    for i,e in enumerate(entries,1):
        e["id"]=i
        if e["kind"].startswith("delivery_") or e["kind"] in ("relative_pace","screen_overlap"):
            if e["kind"] in first_by_skill:e["repeat_of"]=first_by_skill[e["kind"]]
            else:first_by_skill[e["kind"]]=i
        if e.get("keep") and e.get("left") and e.get("right"):
            strength_notes.append(dict(item_id=i,feature=e["kind"],note=e["keep"],left=e["left"],right=e["right"]))
        qs=[e["quote"]] if e.get("quote") else []
        qs.extend(v["quote"] for v in e.get("comparisons",[]))
        qs.extend(e[k] for k in ("left","right") if e.get(k))
        if e.get("follow"):qs.append(e["follow"])
        if any(not words_for_quote(words,q) for q in qs):raise ValueError("Untraceable source excerpt")
    ranked=sorted([e for e in entries if not e["kind"].startswith("retain_")],key=lambda e:(-e["priority_score"],e["start"]))
    priorities=[]; kinds=set()
    for e in ranked:
        if e["kind"] not in kinds and e["priority_score"]>=35:
            priorities.append(e);kinds.add(e["kind"])
        if len(priorities)==3:break
    if len(priorities)<3:
        priorities.extend([e for e in ranked if e not in priorities and e["priority_score"]>=35][:3-len(priorities)])
    for e in entries:e["priority"]=e in priorities
    sections=[]
    for i in range(math.ceil((duration-start)/SECTION_SEC)):
        a=start+i*SECTION_SEC;b=min(duration,a+SECTION_SEC)
        sections.append(dict(start=a,end=b,word_units=sum(a<=(w["start"]+w["end"])/2<b for w in words),
            screen_sec=round(sum(max(0,min(b,v["end"])-max(a,v["start"])) for v in ledger if v["slide_id"] is not None),2) if screen_available else None,
            finding_ids=[e["id"] for e in entries if e["start"]<b and a<e["end"]]))
    return dict(version=VERSION,duration_sec=duration,presenter_start_sec=start,
        recognized_units=len(words),overall_units_per_min=60*len(words)/(duration-start),
        rate_window_median=median,rate_windows=windows,screen_candidates=len(review["candidates"]),
        screen_available=screen_available,screen_ledger=ledger,sections=sections,
        entries=entries,strength_notes=strength_notes,source_diagnostics=source_diagnostics,priority_ids=[e["id"] for e in priorities],unselected=unselected,
        rules=dict(rate_window_sec=RATE_WINDOW_SEC,rate_ratio=RELATIVE_RATE_RATIO,rate_delta=RATE_DELTA,
            section_sec=SECTION_SEC,min_comparable_sec=MIN_COMPARABLE_SEC,max_delivery_cues_per_section=1,number_roles=ROLE,
            quality_scope="Heuristic coaching experiments and recognition checks; not validated speaker-quality judgments."))
