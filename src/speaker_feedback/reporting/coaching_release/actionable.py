"""Phase 15G coaching presentation layer over the byte-identical Phase 15F engine.

No model generation or automatic grammar correction. Exact source spans, conservative
connector-based rehearsal boundaries, and human-controlled comparison of takes.
The base evidence and detection decisions remain recoverable without modification.
"""
from __future__ import annotations
import copy
import re
from collections import defaultdict
from .comprehensive import build as build_base
from .final_coaching import exact_quote, words_for_quote, good_excerpt, reliable_word, overlap
from .coaching_redesign import groups_of, complete
from speaker_feedback.reporting.rehearsal import phrase

VERSION="prism-actionable-rehearsal-preview-v1"
MIN_BLOCK=4
MAX_BLOCKS=5
# Conservative routing, not a syntactic parser or a quality rating.
SUBJECTS={"i","we","you","they","he","she","it","this","that","these","those","there"}
DET={"our","their","my","your","his","her","the","this","these","those","that"}
FINITE={"am","is","are","was","were","has","have","had","do","does","did","can","could",
        "will","would","should","may","might","must","need","needs","want","wants",
        "use","uses","used","select","selected","choose","chose","compare","compared",
        "find","found","show","shows","showed","see","saw","observe","observed",
        "test","tested","measure","measured","include","includes","included",
        "make","made","take","took","get","got","keep","kept","start","started",
        "finish","finished","complete","completed","run","ran","apply","applied",
        "train","trained","evaluate","evaluated","produce","produced",
        "believe","think","expect","expected","know","understand"}
# Do not split quantifiers, ranges, named terms, noun lists or clauses at arbitrary word counts.
CONNECTORS={"and","but","now","then","next","however","therefore","because","whereas","afterwards"}
NEVER_LEFT={"a","an","the","of","for","to","from","with","without","between","not","no","only",
            "at","least","most","more","less","than","over","under","about","approximately",
            "and","or","but","either","neither","both","in","on","by","per","as","is","are",
            "was","were","be","been","being","have","has","had","would","will","can","could",
            "may","might","must","should","do","does","did","since","because","if","that"}

def low(w):
    return re.sub(r"^[^a-z]+|[^a-z]+$","",w["text"].lower())

def finite(t):
    # Explicit finite verbs only. No generic suffix guess: e.g., "red" could be an adjective.
    return t in FINITE

def plausible_subject_verb(g,i):
    t=[low(w) for w in g[i:i+6]]
    if len(t)<2:return False
    if t[0] in SUBJECTS and (finite(t[1]) or (len(t)>2 and t[1] in {"also","still","already","then","now","just"} and finite(t[2]))):return True
    # Determiner + short noun phrase + explicit finite verb, all tokens alphabetic.
    if t[0] in DET:
        for j in range(2,min(5,len(t))):
            if finite(t[j]) and all(x and x not in CONNECTORS|NEVER_LEFT for x in t[1:j]):return True
    return False

def safe_boundary(g,i):
    if not MIN_BLOCK<=i<=len(g)-MIN_BLOCK:return False
    if not all(reliable_word(w) for w in g[max(0,i-1):min(len(g),i+3)]):return False
    if low(g[i-1]) in NEVER_LEFT:return False
    if not -1e-7<=g[i]["start"]-g[i-1]["end"]<=1.6:return False
    # A split immediately after an explicit connector is forbidden (keep connector with next thought).
    if re.search(r"\d",g[i-1]["text"]) and low(g[i]) in ("and","or"):return False
    return True

def extra_boundaries(g):
    """Only explicit connector + plausible finite clause. Keep all source tokens."""
    out=[]
    for i in range(MIN_BLOCK,len(g)-MIN_BLOCK+1):
        if not safe_boundary(g,i):continue
        w=low(g[i])
        if w not in CONNECTORS:continue
        j=i+1
        if w=="and" and j<len(g) and low(g[j]) in ("then","now","next"):j+=1
        if plausible_subject_verb(g,j):out.append(i)
    return out

def outline(words,entry):
    """Partition one exact excerpt; never paraphrase or remove words."""
    q=entry.get("quote")
    g=words_for_quote(words,q) if q else []
    if not good_excerpt(g) or len(g)>65:return []
    if any(b["start"]-a["end"]>1.6 for a,b in zip(g,g[1:])):return []
    # The original Phase F cue is retained. If it begins with 'then', keep an
    # immediately preceding 'and' attached to the next block instead of stranding it.
    fixed=[]
    if entry.get("left") and entry.get("right"):
        l=words_for_quote(g,entry["left"]);r=words_for_quote(g,entry["right"])
        if l and r and len(l)+len(r)==len(g) and l+r==g:
            i=len(l)
            if i>MIN_BLOCK and low(g[i-1])=="and" and low(g[i]) in ("then","now","next") and safe_boundary(g,i-1):i-=1
            if MIN_BLOCK<=i<=len(g)-MIN_BLOCK:fixed=[i]
    # For question/quantity, the original grouping protects the question or amount.
    kind=entry["kind"]
    allowed=kind in ("delivery_sequence","delivery_contrast","delivery_reason","delivery_example","relative_pace","multipart_explanation")
    options=extra_boundaries(g) if allowed and len(g)>=16 else []
    cuts=fixed[:]
    for i in options:
        if len(cuts)>=MAX_BLOCKS-1:break
        edges=sorted([0,len(g),*cuts])
        if i in edges or min(abs(i-j) for j in edges)<MIN_BLOCK:continue
        left=max(j for j in edges if j<i);right=min(j for j in edges if j>i)
        if good_excerpt(g[left:i]) and good_excerpt(g[i:right]):cuts.append(i)
    edges=sorted([0,len(g),*cuts])
    if len(edges)<3:return []
    groups=[g[a:b] for a,b in zip(edges,edges[1:])]
    if not all(good_excerpt(x) for x in groups):return []
    parts=[exact_quote(x) for x in groups]
    if " ".join(x["text"] for x in parts)!=q["text"]:raise ValueError("Rehearsal partition altered source")
    if not all(words_for_quote(words,x) for x in parts):raise ValueError("Rehearsal partition not traceable")
    return parts

SKILLS={
    "delivery_contrast":("Contrast two claims","Make the difference between the two sides unmistakable."),
    "delivery_reason":("Connect claim and reason","State the point, then connect it explicitly to the explanation."),
    "delivery_sequence":("Organize an explanation","Deliver the thoughts in their original order, with a clear transition between them."),
    "multipart_explanation":("Organize an explanation","Deliver the thoughts in their original order, with a clear transition between them."),
    "delivery_question":("Use a question effectively","Let the listener consider the question before continuing."),
    "delivery_quantity":("Make figures meaningful","Keep the figure, unit and qualification together with what the figure refers to."),
    "delivery_example":("Connect an example to its point","Make the example's relationship to the preceding idea explicit."),
    "relative_pace":("Compare delivery pace","Compare clarity rather than aiming for a universal speed."),
    "screen_overlap":("Explain beyond slide wording","Check what the spoken explanation adds to the visible wording."),
}

def independent_outline(words,entries):
    """One additional specific exercise only when a complete long excerpt has
    >=3 independently routable blocks and does not overlap selected evidence.
    Skip when a selected exercise already provides a multi-block sequence example.
    This is not a finding of grammatical or structural failure.
    """
    if any(e["kind"]=="delivery_sequence" and len(outline(words,e))>=3 for e in entries):return None
    candidates=[]
    index={id(w):i for i,w in enumerate(words)}
    for g in groups_of(words):
        if not complete(g) or len(g)<30 or not good_excerpt(g):continue
        i=index.get(id(g[0]))
        if i is None or not g[0]["text"].strip() or not g[0]["text"].strip()[0].isupper():continue
        # Do not promote a clipped mid-sentence fragment into an explanation-level cue.
        if i and not words[i-1]["text"].rstrip().endswith((".","?","!")):continue
        q=exact_quote(g)
        if any(overlap(q,e) for e in entries):continue
        e=dict(kind="multipart_explanation",title="Rehearse this explanation as separate thoughts",
            quote=q,start=q["start"],end=q["end"],source="Timed ASR (explicit clause cues)",
            priority_score=37,observation="",action="",check="")
        parts=outline(words,e)
        if len(parts)<3:continue
        e["observation"]=f"The recognized passage contains {len(g)} word units and {len(parts)} connector-supported rehearsal blocks. This is a practice opportunity, not proof that the original explanation was unclear."
        candidates.append((len(parts),len(g),-q["start"],e))
    if not candidates:return None
    return max(candidates,key=lambda x:x[:3])[3]

def block_labels(parts):
    """Navigation labels from literal connectors, not generated semantic paraphrases."""
    labels=[]
    for i,p in enumerate(parts):
        t=p["text"].lower()
        if t.startswith(("and then ","then ","next ","afterwards ")):name="Next point"
        elif t.startswith(("but ","however","whereas ")):name="Contrast"
        elif t.startswith(("for example","for instance")):name="Example"
        elif t.startswith(("since ","if ","when ")) and i==0:name="Context or condition"
        elif t.startswith(("because ","therefore")):name="Connection"
        elif t.startswith(("now ","and now ")):name="Transition"
        elif t.startswith("and "):name="Continuation"
        else:name="Opening thought" if i==0 else "Following thought"
        labels.append(name)
    return labels

def build(words,review,slide_rows,start,duration,db=None,screen_available=True):
    base=build_base(words,review,slide_rows,start,duration,db,screen_available)
    return enhance(base,words)

def enhance(base,words):
    """Return a fresh plan. Preserve base evidence and classifications; map chronological IDs."""
    plan=copy.deepcopy(base)
    entries=plan["entries"]
    plan["base_evidence_version"]=base["version"]
    plan["coaching_version"]=VERSION
    plan["base_entry_count"]=len(entries)
    new=independent_outline(words,entries)
    for e in entries:e["base_entry_id"]=e["id"]
    if new:
        new["id"]=max((e["id"] for e in entries),default=0)+1
        new["priority"]=False
        new["additional_coaching_cue"]=True
        new["base_entry_id"]=None
        entries.append(new)
    entries.sort(key=lambda e:(e["start"],e["end"],e["id"]))
    mapping={e["id"]:i for i,e in enumerate(entries,1)}
    for e in entries:
        old=e["id"];e["id"]=mapping[old]
        if e.get("repeat_of"):e["repeat_of"]=mapping[e["repeat_of"]]
    for note in plan["strength_notes"]:note["item_id"]=mapping[note["item_id"]]
    for sec in plan["sections"]:
        sec["finding_ids"]=[e["id"] for e in entries if e["start"]<sec["end"] and sec["start"]<e["end"]]
    groups=defaultdict(list)
    source_ids=[];keep_ids=[]
    for e in entries:
        kind=e["kind"]
        if kind=="source_comparison":
            e["coaching_role"]="verification"
            source_ids.append(e["id"])
            continue
        if kind.startswith("retain_"):
            e["coaching_role"]="retain"
            keep_ids.append(e["id"])
            continue
        name,goal=SKILLS[kind]
        e["skill"]=name
        e["skill_goal"]=goal
        e["practice_blocks"]=outline(words,e)
        e["practice_labels"]=block_labels(e["practice_blocks"])
        n=len(e["practice_blocks"])
        e["coaching_role"]="practice"
        # Source excerpts remain exact and explicitly recognized, not corrected speech.
        if kind=="delivery_sequence" or kind=="multipart_explanation":
            if n>=3:
                e["action"]=f"Use the {n} numbered source blocks as speaking notes. Finish each idea before introducing the next. Use your own verified wording and retain every condition, step and technical name. Record a second take without reading the transcript."
                e["check"]=f"Ask a listener to repeat the {n} ideas in order and explain how they connect. Compare with the original take."
            elif n==2:
                e["action"]="Use the two quoted blocks as speaking notes. Explain each separately in your own verified wording, then connect the steps. Keep the original order and technical terms."
                e["check"]="Ask a listener to repeat the steps in order and explain how they connect."
        elif kind=="delivery_contrast":
            e["action"]="Explain the first side, make the existing contrast audible, then explain the other side. Rehearse from the numbered source notes rather than reading them; do not drop the contrast, qualifications or negations."
            e["check"]="Ask a listener to describe the two different claims and explain how they contrast."
        elif kind=="delivery_reason":
            e["action"]="Rehearse the source blocks as a point followed by its explanation. Make the relationship explicit in your own verified words, without turning a possible reason into a proven cause."
            e["check"]="Ask a listener what the point is and what explanation you gave for it."
        elif kind=="relative_pace":
            e["action"]=("Rehearse the highlighted source passage first and then the entire faster interval. " if e.get("quote") else
                "Listen to this window; no reliable sentence was selected for a scripted rehearsal. ")
            e["action"]+="Use one complete thought at a time. Keep the time budget, meaningful details and qualifications. Compare the original and second take; keep the clearer version even if that is the original."
        groups[name].append(e)
    # Select the strongest *example* per skill, not the earliest; no arbitrary per-video cap.
    for name,items in groups.items():
        main=max(items,key=lambda e:(not e.get("aggregate",{}).get("borderline",False),
            bool(e.get("quote")),e.get("priority_score",0),len(e.get("practice_blocks",[])),-e["start"]))
        for e in items:
            if e is main:
                e["skill_role"]="main"
                e.pop("practice_with",None)
            else:
                e["skill_role"]="follow_up"
                e["practice_with"]=main["id"]
                if e.get("aggregate",{}).get("borderline"):
                    e["coaching_role"]="optional_follow_up"
                # One skill-specific instruction, rather than repeated boilerplate.
                e["action"]=f"Apply the exercise from item #{main['id']} to this passage. Use the evidence above and compare the two takes."
                e["check"]=f"Use the same listener check as item #{main['id']}."
        if main.get("aggregate",{}).get("borderline"):
            main["coaching_role"]="optional_follow_up";main["skill_role"]="optional"
    # Separate verification from practice priorities. Preserve exact findings,
    # not an arbitrary fixed count of improvement opportunities.
    ranked=sorted([e for e in entries if e["coaching_role"]=="practice" and e.get("skill_role")=="main"],
        key=lambda e:(-e.get("priority_score",0),e["start"]))
    practice_ids=[e["id"] for e in ranked[:3]]
    # Low-priority wording verification remains a check, not a coaching priority.
    for e in entries:e["priority"]=e["id"] in practice_ids
    plan["base_priority_ids"]=list(base["priority_ids"])
    plan["priority_ids"]=practice_ids
    plan["verification_ids"]=source_ids
    plan["retention_ids"]=keep_ids
    plan["skill_groups"]=[dict(skill=name,main_id=next(e["id"] for e in items if e["skill_role"] in ("main","optional")),
                               item_ids=[e["id"] for e in items]) for name,items in groups.items()]
    plan["coaching_policy"]=dict(extractive_blocks=True,source_claims_rewritten=False,
        additional_multipart_limit=1,optional_pace_rule="Previously defined borderline cluster; optional comparison only.",
        scope="Heuristic practice opportunities. No assessment of semantic correctness, actual listener comprehension, or opening/closing quality.")
    return plan

def verify_previous(previous,plan):
    """Compare rebuilt source evidence with the saved Phase F plan.
    Presentation-only fields, priority IDs and additional coaching are allowed to differ.
    """
    fields=("duration_sec","presenter_start_sec","recognized_units","overall_units_per_min",
            "rate_window_median","rate_windows","screen_candidates","screen_available",
            "screen_ledger","source_diagnostics","rules","unselected")
    if previous.get("version")!=plan.get("base_evidence_version"):
        raise ValueError("Previous evidence version mismatch")
    if any(previous.get(k)!=plan.get(k) for k in fields):raise ValueError("Previous evidence changed")
    old={e["id"]:e for e in previous["entries"]}
    kept={e["base_entry_id"]:e for e in plan["entries"] if e.get("base_entry_id") is not None}
    if len(kept)!=plan["base_entry_count"] or set(old)!=set(kept):raise ValueError("Previous finding set changed")
    # Exact source values and times, never inferred or rewritten by the coaching layer.
    for i,b in old.items():
        e=kept[i]
        for k in ("kind","start","end","source","quote","comparisons","left","right","follow","match",
                  "frame_time","slide_id","image_path","energy","boundary_sec","aggregate","window","observation"):
            if b.get(k)!=e.get(k):raise ValueError("Previous finding evidence changed")
    return True
