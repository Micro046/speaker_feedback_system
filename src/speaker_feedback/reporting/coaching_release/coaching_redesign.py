"""Broad, extractive English rehearsal coaching. CPU-only preview.

Signals are opportunities for a rehearsal experiment, not objective deficiencies.
No generated claims, no speaker-quality score, no inferred acoustic silence.
"""
from __future__ import annotations
import math
import re
from collections import Counter
from speaker_feedback.reporting.rehearsal import phrase, passages, choose_exercise
from speaker_feedback.reporting.multimodal_review import RULES, tokens

VERSION = "broad-extractive-coaching-preview-v1"
# Display budget, not a claim that every speaker needs this number of exercises.
MAX_SPEECH = 2
MAX_SCREEN = 1
GAP = .65  # reused historical rehearsal heuristic, not a validated ideal pause
MAX_CONTEXT = 300
Q = re.compile(r"(?<![\w.])(?:(?:about|approximately|roughly|almost|over|nearly|around|more than|less than|at least|at most|up to) )?[$€£]?\d+(?:,\d{3})*(?:\.\d+)?(?:%|\b(?: (?:hundred|thousand|million|billion|trillion|percent))?)(?![\w.])", re.I)
CONNECT = {
    "but":"contrast", "however":"contrast", "whereas":"contrast",
    "because":"reason", "therefore":"reason",
    "before":"sequence", "then":"sequence", "afterwards":"sequence",
}
CLAUSE = re.compile(r"^(?:I|we|they|it|you|he|she|this|that|these|those|there|the|a|an|our|their|my|[\w-]+)\b", re.I)
END = (".","?","!")
MEASURE = re.compile(r"\b(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?|people|participants|students|schools|dollars?|pounds?|euros?|images?|samples?|patients?|mosquitoes|percent|kilograms?|kilometers?|metres?|meters?)\b",re.I)

def finite(x):
    return type(x) in (int,float) and math.isfinite(x)

def validate(words):
    if not isinstance(words,list): raise ValueError("Expected ASR word list")
    last=-1
    for w in words:
        if not isinstance(w,dict): raise ValueError("Invalid ASR word")
        a,b,s=w.get("start"),w.get("end"),w.get("text")
        if not (finite(a) and finite(b) and 0<=a<=b and a>=last and isinstance(s,str) and s.strip()):
            raise ValueError("Invalid or nonmonotonic ASR word metadata")
        last=a

def quote(words):
    return dict(start=words[0]["start"],end=words[-1]["end"],text=phrase(words))

def complete(g):
    return bool(g and 5<=len(g)<=45 and phrase(g).endswith(END) and len(phrase(g))<=MAX_CONTEXT
                and all(b["start"]-a["end"]<=1.6 for a,b in zip(g,g[1:])))

def groups_of(words):
    # Original discourse-aware grouping, plus punctuation-bounded sentences.
    # This avoids losing a contrast because the legacy grouping split the sentence.
    old=list(passages(words))
    full=[]; g=[]
    for w in words:
        if g and (w["start"]-g[-1]["end"]>1.6 or len(g)>=45):
            g=[]
        g.append(w)
        if w["text"].rstrip().endswith(END):
            full.append(g);g=[]
    seen=set()
    for g in full+old:
        key=(g[0]["start"],g[-1]["end"],phrase(g))
        if key not in seen:
            seen.add(key);yield g

def amount_in(left):
    # Avoid isolated years and unqualified digits; keep the original qualifier.
    for m in Q.finditer(left):
        x=m.group()
        tail=left[m.end():].strip()
        if re.fullmatch(r"(?:19|20)\d{2}",x) and not MEASURE.match(tail): continue
        # Currency/percent/scale or an explicit following unit/noun phrase.
        if re.search(r"[$€£%]|\b(?:percent|hundred|thousand|million|billion|trillion)\b",x,re.I):
            if tail or re.search(r"[$€£%]|percent",x,re.I): return x
        else:
            unit=MEASURE.search(" ".join(tail.split()[:4]))
            if unit:
                # Preserve the unit and any intervening qualifier/adjective.
                return x+" "+" ".join(tail.split()[:4])[:unit.end()]
    return None

def possible_clause(right):
    # A connector followed by a substantive phrase; do not diagnose grammar.
    return len(tokens(right))>=4 and bool(CLAUSE.match(right))

def candidate(g, i, kind, marker, amount=None):
    if not (0<i<len(g)): return None
    a,b=g[i-1],g[i]
    gap=b["start"]-a["end"]
    # Word boundaries must be non-overlapping for the specific pause cue.
    if not (0<=gap<=1.6):return None
    l,r=quote(g[:i]),quote(g[i:])
    if not l["text"] or not r["text"] or len(phrase(g))>MAX_CONTEXT or not phrase(g).endswith(END):
        return None
    if kind!="question" and (len(tokens(l["text"]))<4 or len(tokens(r["text"]))<4):return None
    return dict(id=f"speech:{kind}:{a['end']:.6f}:{b['start']:.6f}",kind=kind,
                quote=quote(g),left=l,right=r,marker=marker,amount=amount,
                gap_sec=gap,left_boundary=dict(a),right_boundary=dict(b),
                opportunity="practice" if gap<GAP else "reinforce")

def speech_candidates(words):
    rows={}
    def add(c):
        if c:
            old=rows.get(c["id"])
            # Retain the more complete excerpt if both groupings expose this boundary.
            if not old or len(c["quote"]["text"])>len(old["quote"]["text"]): rows[c["id"]]=c
    for g in groups_of(words):
        if not complete(g):continue
        for i in range(4,len(g)-3):
            l,r=phrase(g[:i]),phrase(g[i:])
            marker=re.sub(r"[^a-z]","",g[i]["text"].lower())
            if marker in CONNECT and possible_clause(r):
                add(candidate(g,i,CONNECT[marker],marker))
            # Amount should be near a plausible clause boundary, not inside a noun list.
            if marker in ("and","but","before","because","then","so","while"):
                val=amount_in(l)
                if val and len(l.split())-len(l[:l.find(val)].split())<=10:
                    if marker=="and" and not re.match(r"and\s+(?:(?:then)\s+)?(?:I|we|they|it|you|he|she|let|found|saw|gave|made|took|[a-z]+ed)\b",r,re.I):
                        continue
                    add(candidate(g,i,"quantity",marker,val))
            # An embedded "for example" may be parenthetical, not an idea
            # boundary. Only consider examples at a sentence boundary below.
    # Use contiguous legacy groups for explicit questions and answers, or
    # standalone quantified statements followed by a referential explanation.
    legacy_groups=list(passages(words))
    for a,b in zip(legacy_groups,legacy_groups[1:]):
        l,r=phrase(a),phrase(b)
        if len(a)>=3 and len(a)<=18 and l.endswith("?") and complete(b):
            add(candidate(a+b,len(a),"question","?"))
        elif complete(a) and complete(b):
            if (val:=amount_in(l)) and re.match(r"^(?:this|that|these|those|it|they|and so|so)\b",r,re.I):
                add(candidate(a+b,len(a),"quantity","sentence boundary",val))
            if re.match(r"^(?:for example|for instance)\b",r,re.I):
                add(candidate(a+b,len(a),"example","example"))
    return list(rows.values())

def speech_card(c, priority=False):
    kind=c["kind"];l=c["left"]["text"];r=c["right"]["text"];gap=c["gap_sec"]
    anchor=l if len(l.split())<=6 else " ".join(l.split()[-6:])
    anchor=anchor.rstrip(",.;:") if kind!="question" else anchor
    base_title={
        "question":"Give the question room",
        "quantity":"Let the number sink in",
        "contrast":"Make the contrast clear",
        "reason":"Separate the claim from the explanation",
        "sequence":"Make the next step clear",
        "example":"Introduce the example clearly",
    }[kind]
    check={
        "question":"Can a listener answer your question in their own words?",
        "quantity":f"Can a listener recall {c['amount']} and explain what it measures?",
        "contrast":"Can a listener recall both points and explain how they differ?",
        "reason":"Can a listener explain the claim and the reason you give for it?",
        "sequence":"Can a listener repeat the steps in the correct order?",
        "example":"Can a listener state the main point and connect your example to it?",
    }[kind]
    # ASR estimate only; explicitly avoid calling it actual silence.
    why={
        "question":"Give the listener a moment to consider the question before hearing your answer.",
        "quantity":"Separate the figure from the context so both are easier to recall.",
        "contrast":"Let the listener register the first point before hearing its contrast.",
        "reason":"Make the connection between the main point and its explanation easy to follow.",
        "sequence":"Give the listener a clear boundary between consecutive steps.",
        "example":"Distinguish your main point from the example that illustrates it.",
    }[kind]
    detail=f"{why} ASR-estimated gap: {gap:.2f} s."
    if c["opportunity"]=="practice":
        action={
            "question":f"Try a brief beat after “{anchor}”, then give your answer unchanged.",
            "quantity":f"Emphasize “{c['amount']}”. Try a brief beat after “{anchor}” before continuing with the original wording.",
            "contrast":f"Try a brief beat after “{anchor}”. Stress “{c['marker']}” as you introduce the contrasting point; keep both points unchanged.",
            "reason":f"Try a brief beat after “{anchor}”. Deliver the reason beginning “{c['marker']}” as one thought.",
            "sequence":f"Try a brief beat after “{anchor}”. Make the next step distinct using your existing transition.",
            "example":f"Try a brief beat after “{anchor}”, then signal the example clearly. Keep the actual example unchanged.",
        }[kind]
        example=f"{l} [beat] {r}"
        title=base_title
        status="practice_opportunity"
        check="Compare the two takes: "+check
    else:
        title="Keep the "+{"question":"question and answer","quantity":"figure and context","contrast":"contrast","reason":"reasoning","sequence":"sequence","example":"example"}[kind]
        detail=f"The ASR timestamps already separate these parts by about {gap:.2f} s. Keep the original timing as a reference."
        if kind=="quantity":
            action=f"Keep “{c['amount']}” and what it refers to. Compare the original take with a version that emphasizes the complete figure; keep the facts and existing timing."
        else:
            action=f"Use the original as your comparison take. Keep the separation after “{anchor}”; do not add another pause automatically."
        example=None;status="reinforcement"
    return dict(start=c["quote"]["start"],end=c["quote"]["end"],title=title,source="Transcript",
                status=status,candidate_id=c["id"],evidence=c["quote"]["text"],detail=detail,
                action=action,example=example,check=check,priority=priority)

def screen_candidates(words,review):
    rows=[]; withheld=[]
    if review is None: return rows,withheld
    if review.get("rules")!=RULES or not isinstance(review.get("candidates"),list):
        return rows,[dict(kind="screen",reason="unrecognized_review_schema")]
    groups=[g for g in groups_of(words) if complete(g)]
    for s in review["candidates"]:
        if s.get("text_load")=="review":
            withheld.append(dict(kind="text_load",slide_id=s.get("slide_id"),reason="OCR count cannot establish readability or density"))
        if s.get("redundancy")!="review":continue
        a,b,t,conf,f=(s.get(k) for k in ("start_time","end_time","representative_time","ocr_confidence","overlap_fraction"))
        n,m=s.get("speech_tokens"),s.get("matched_speech_tokens")
        if not (all(finite(x) for x in (a,b,t,conf,f)) and 0<=a<=t<b
                and RULES["min_ocr_confidence"]<=conf<=1 and type(n) is int and type(m) is int
                and n>=RULES["min_speech_tokens"] and RULES["min_matched_speech_tokens"]<=m<=n
                and RULES["min_speech_overlap_fraction"]<=f<=1 and math.isclose(f,m/n,abs_tol=1e-9)
                and s.get("reason") is None):
            withheld.append(dict(kind="overlap",slide_id=s.get("slide_id"),reason="inconsistent review metadata"));continue
        actual=[w for w in words if a<=(w["start"]+w["end"])/2<b]
        spans=s.get("matched_spans")
        valid=sum(len(tokens(w["text"])) for w in actual)==n and isinstance(spans,list) and bool(spans)
        used=0; prev=a
        if valid:
            for p in spans:
                x,y,k,z=(p.get(j) for j in ("start","end","token_count","normalized_text"))
                if not (finite(x) and finite(y) and prev<=x<y<=b and type(k) is int and k>=RULES["phrase_tokens"] and isinstance(z,str) and len(z.split())==k):
                    valid=False;break
                ts=[v for w in actual if x<=w["start"] and w["end"]<=y for v in tokens(w["text"])]
                if not any(ts[i:i+k]==z.split() for i in range(len(ts)-k+1)):
                    valid=False;break
                used+=k;prev=y
        if not valid or used!=m:
            withheld.append(dict(kind="overlap",slide_id=s.get("slide_id"),reason="literal overlap not reproducible"));continue
        span=max(spans,key=lambda p:p["token_count"])
        # Expand from clipped n-gram to the full containing ASR thought.
        eligible=[g for g in groups if g[0]["start"]<=span["start"] and g[-1]["end"]>=span["end"]
                  and g[0]["start"]>=a and g[-1]["end"]<=b]
        if not eligible:
            withheld.append(dict(kind="overlap",slide_id=s.get("slide_id"),reason="no complete containing transcript passage within screen interval"));continue
        g=min(eligible,key=lambda g:len(phrase(g)))
        rows.append(dict(id=f"screen:{s['slide_id']}:{span['start']:.6f}",kind="literal_overlap",
                         quote=quote(g),slide_id=s["slide_id"],matched_span=span,
                         interval=[a,b],frame_time=t,matched=m,total=n,fraction=f,
                         ocr_confidence=conf))
    return rows,withheld

def screen_card(c):
    p=c["quote"]
    return dict(start=p["start"],end=p["end"],title="Use the screen to support your explanation",
                source="Slide + speech",status="review_opportunity",candidate_id=c["id"],priority=False,
                evidence=f"Transcript: {p['text']}",
                detail=f"Some wording also appears in the OCR text. Review the screen at {c['frame_time']:.1f}s; overlap may be intentional.",
                action="Replay the passage with the screen. If you are repeating the text without adding meaning, keep the main point and explain one detail or give an example in your own words. Otherwise keep the original.",
                check="Compare takes: can a listener explain the point and recall the supporting detail without seeing the screen?")

def overlap(a,b):
    return a["start"]<b["end"] and b["start"]<a["end"]

def build_plan(words, review=None):
    validate(words)
    old=choose_exercise(words) if words else None
    speech=speech_candidates(words)
    screens,withheld=screen_candidates(words,review)
    # The historical exercise is a ranking preference when the exact same
    # extractive evidence is eligible; never restore a generic fallback.
    def legacy(c):
        if not old or old.get("kind")!="Delivery cue": return False
        if not (c["quote"]["start"]<=old["start"] and c["quote"]["end"]>=old["end"]
                and old.get("text","") in c["quote"]["text"]): return False
        parts=(old.get("example") or "").split("  [pause]  ")
        return len(parts)==2 and c["left"]["text"].rstrip(",").endswith(parts[0].rstrip(",")) and c["right"]["text"].startswith(parts[1])
    order={"question":0,"quantity":1,"contrast":2,"reason":3,"sequence":4,"example":5}
    practice=sorted([c for c in speech if c["opportunity"]=="practice"],
                    key=lambda c:(not legacy(c),order[c["kind"]],c["gap_sec"],c["quote"]["start"],c["id"]))
    selected=[];entries=[]
    for c in practice:
        if len(selected)>=MAX_SPEECH:break
        if any(d["kind"]==c["kind"] or overlap(d["quote"],c["quote"]) for d in selected):continue
        selected.append(c);entries.append(speech_card(c,priority=not entries))
    # A useful speech reinforcement is independent of whether a screen review exists.
    if not selected:
        good=sorted([c for c in speech if c["opportunity"]=="reinforce"],
                    key=lambda c:(order[c["kind"]],c["quote"]["start"],c["id"]))
        if good:
            selected.append(good[0]);entries.append(speech_card(good[0]))
        else:
            for g in groups_of(words):
                if not complete(g) or not (val:=amount_in(phrase(g))): continue
                # A standalone figure in a complete statement, not an arbitrary
                # date or count, can be a reference take, not a diagnosis.
                q=quote(g)
                c=dict(id=f"speech:retain_quantity:{q['start']:.6f}",kind="retain_quantity",
                       quote=q,amount=val,opportunity="reinforce")
                speech.append(c);selected.append(c)
                entries.append(dict(start=q["start"],end=q["end"],title="Keep the concrete figure",
                    source="Transcript",status="reinforcement",priority=False,candidate_id=c["id"],
                    evidence=q["text"],detail="The transcript contains a measurable figure. Check the wording against the recording.",
                    action=f"Keep “{val}” and its context in the next take. Only clarify the explanation if the audience cannot tell what it measures.",
                    check=f"Can a listener recall {val} and what it refers to?"))
                break
    for c in sorted(screens,key=lambda c:(-c["fraction"],-c["matched"],c["quote"]["start"])):
        if any(overlap(d["quote"],c["quote"]) for d in selected):continue
        selected.append(c);entries.append(screen_card(c))
        break
    entries.sort(key=lambda e:(e["start"],e["end"]))
    return dict(version=VERSION,scope="Rehearsal experiments, not validated deficiencies; ASR/OCR evidence only",
                original_focus=old, candidates=speech+screens, selected_ids=[c["id"] for c in selected],
                entries=entries,withheld=withheld,
                candidate_kind_counts=dict(Counter(c["kind"] for c in speech+screens)))
