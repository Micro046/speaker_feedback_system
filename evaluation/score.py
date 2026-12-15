"""Evaluate the three recorded talks. Load only trusted, locally generated stage files."""

import csv
import json
import pickle
import re
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REFERENCES = HERE / "references"
RUNS = HERE.parent / "data/outputs/validated"


def edit(x, y):
    row = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        cur = [i]
        for j, b in enumerate(y, 1):
            cur.append(min(cur[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = cur
    return row[-1]


def match(ref, hyp, tol):
    """Ordered one-to-one pairs, maximizing count then minimizing total time error."""

    def key(pairs):
        return len(pairs), -sum(abs(a - b) for a, b in pairs)

    row = [[] for _ in range(len(hyp) + 1)]
    for a in ref:
        cur = [[]]
        for j, b in enumerate(hyp, 1):
            choices = [row[j], cur[j - 1]]
            if abs(a - b) <= tol:
                choices.append(row[j - 1] + [(a, b)])
            cur.append(max(choices, key=key))
        row = cur
    hits = row[-1]
    return dict(
        matches=len(hits),
        predicted=len(hyp),
        reference=len(ref),
        precision=len(hits) / len(hyp) if hyp else None,
        recall=len(hits) / len(ref) if ref else None,
        f1=2 * len(hits) / (len(ref) + len(hyp)) if ref or hyp else None,
        mae_sec=mean(abs(a - b) for a, b in hits) if hits else None,
        missed=[a for a in ref if a not in {x for x, _ in hits}],
        extra=[b for b in hyp if b not in {y for _, y in hits}],
    )


def norm(s):
    return " ".join(re.findall(r"[^\W_]+", s.casefold()))


def ocr(slides):
    details = []
    for t, source in json.loads((REFERENCES / "ocr.json").read_text()).items():
        candidate = next((s for s in slides if s["start_time"] <= float(t) < s["end_time"]), None)
        a = norm(source)
        b = norm(candidate["ocr_text"] if candidate else "")
        details.append(
            dict(
                second=int(t),
                chars=len(a),
                words=len(a.split()),
                char_errors=edit(a, b),
                word_errors=edit(a.split(), b.split()),
                covered=candidate is not None,
            )
        )

    def total(k):
        return sum(r[k] for r in details)

    return dict(
        cer=total("char_errors") / total("chars"),
        wer=total("word_errors") / total("words"),
        words=total("words"),
        chars=total("chars"),
        details=details,
    )


def evaluate(name, folder):
    def stage(key):
        with (folder / (key + ".pkl")).open("rb") as f:
            return pickle.load(f)

    extraction = stage("slide_extraction_tool")
    slides = extraction["segments"]
    ss = extraction["ssim"]
    speech = stage("analyze_speech_tool")
    words = [
        w
        for seg in speech["segments_raw"]
        for w in seg["words"]
        if w.get("text") and w["text"] != "[*]"
    ]
    if name == "emily":
        assert min(w["start"] for w in words) >= 24.64
    payload = json.loads((folder / "content-payload.json").read_text())
    if name == "erik-hanberg":
        ref = [(0, "none")]
    else:
        file = "screens.csv" if name == "schoolwiki" else "emily.csv"
        with (REFERENCES / file).open() as f:
            ref = [(float(r["start"]), r["screen"]) for r in csv.DictReader(f)]

    def at(t):
        return next(label for start, label in reversed(ref) if t >= start)

    def crop_label(s):
        # A reported branding card is a false slide, never a correct abstention.
        label = at(s["ocr_best_time"])
        return "other" if label == "none" else label

    expected = {s["slide_id"]: [] for s in slides}
    outside = []
    correct = visible = right_visible = assigned = 0
    for w in words:
        t = (w["start"] + w["end"]) / 2
        actual = at(t)
        s = next((s for s in slides if s["start_time"] <= t < s["end_time"]), None)
        predicted = crop_label(s) if s else "none"
        (expected[s["slide_id"]] if s else outside).append(w["text"].strip())
        assigned += bool(s)
        correct += actual == predicted
        visible += actual != "none"
        right_visible += actual != "none" and actual == predicted
    assert [w["text"].strip() for w in payload["unassigned_speech"]] == outside
    assert len(payload["slides"]) == len(slides)
    for s in payload["slides"]:
        assert s["speech"]["speech_text"] == " ".join(expected[s["slide_id"]])
    result = dict(
        duration_sec=ss["video"]["duration"],
        intervals=len(slides),
        assignment=dict(
            words=len(words),
            assigned=assigned,
            correct_including_offscreen=correct,
            visible_words=visible,
            correct_visible=right_visible,
            precision=right_visible / assigned if assigned else None,
            recall=right_visible / visible if visible else None,
            accuracy_including_offscreen=correct / len(words),
        ),
    )
    starts = [a for a, _ in ref[1:]]
    if name == "schoolwiki":
        result["ocr"] = ocr(slides)
        events = ss["transitions"]
        result["raw_changes"] = {str(t): match(starts, events, t) for t in (0.5, 1, 2)}
        # The first interval is initial acquisition, not a transition.
        new = [s["start_time"] for s in slides[1:]]
        result["reported_changes"] = {str(t): match(starts, new, t) for t in (0.5, 1, 2)}
        ends = starts[1:] + [ss["video"]["duration"]]
        result["by_incoming_duration"] = {}
        for key, short in [("under_2s", True), ("at_least_2s", False)]:
            times = [a for a, b in zip(starts, ends) if (b - a < 2) == short]
            result["by_incoming_duration"][key] = dict(
                total=len(times),
                matched=sum(t not in result["reported_changes"]["1"]["missed"] for t in times),
            )
    elif name == "emily":
        edges = sorted({s[k] for s in slides for k in ("start_time", "end_time")})
        result["visibility_edges"] = {str(t): match(starts, edges, t) for t in (0.5, 1, 2)}
    else:
        result["false_slide_intervals"] = len(slides)
        result["raw_changes"] = len(ss["transitions"])
    return result


if __name__ == "__main__":
    for name in ["emily", "erik-hanberg", "schoolwiki"]:
        folder = RUNS / name
        results = evaluate(name, folder)
        (HERE / "results" / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")
        print(name, results["assignment"])

    for name, previous in [
        ("emily", "corrected-video"),
        ("schoolwiki", "pilot/schoolwiki"),
        ("erik-hanberg", "pilot/erik-hanberg"),
    ]:
        prior = RUNS.parent / previous
        if not prior.exists():
            continue
        result = evaluate(name, prior)

        def timed_words(path):
            with (path / "analyze_speech_tool.pkl").open("rb") as stream:
                d = pickle.load(stream)
            return [
                (w["text"], w["start"], w["end"])
                for s in d["segments_raw"]
                for w in s["words"]
                if w.get("text") and w["text"] != "[*]"
            ]

        result["identical_words_and_times_to_fresh_run"] = timed_words(prior) == timed_words(
            RUNS / name
        )
        (HERE / "results" / f"{name}_prior.json").write_text(json.dumps(result, indent=2) + "\n")
