"""Verify optimized runs without modifying the archived evaluation."""

import csv
import json
import pickle
import sys
from collections import Counter

from score import HERE, REFERENCES, RUNS, evaluate
from verify_runs import verify

from speaker_feedback.reporting.evidence import prepare


def read_json(folder, key):
    return json.loads((folder / (key + ".json")).read_text())


def timed_words(folder):
    with (folder / "analyze_speech_tool.pkl").open("rb") as f:
        speech = pickle.load(f)
    return [
        (w["text"], w["start"], w["end"])
        for s in speech["segments_raw"]
        for w in s["words"]
        if w.get("text") and w["text"] != "[*]"
    ]


def compare(name):
    folder = RUNS.parent / "optimized" / name
    timings = verify(folder)
    with (folder / "slide_extraction_tool.pkl").open("rb") as f:
        extraction = pickle.load(f)
    content = read_json(folder, "content-payload")
    report = read_json(folder, "content-report")["slides"]
    outcomes = Counter()
    for s, r in zip(prepare(content), report, strict=True):
        state = r.get("verification", "withheld")
        outcomes[state] += 1
        if state == "accepted":
            # Both displayed anchors must be literal excerpts of their respective source.
            evidence = r["evidence"][0]
            pair = (
                evidence.removeprefix("Slide text “").removesuffix("”.").split("” and transcript “")
            )
            assert (
                len(pair) == 2
                and pair[0] in " ".join(s["ocr_text"].split())
                and pair[1] in " ".join(s["speech"]["speech_text"].split())
            )
        if state == "withheld":
            assert s["review_reason"]
    result = dict(
        timings=timings,
        verifier=dict(outcomes),
        detector_calls=len(extraction["ssim"]["samples"]),
        ocr_backend=dict(Counter(s.get("ocr_backend") for s in extraction["segments"])),
        vlm_calls=(folder / "run.log").read_text().count("MLX OCR crop:"),
        transcript_words=len(timed_words(folder)),
    )
    if name in ["schoolwiki", "emily", "erik-hanberg"]:
        result.update(evaluate(name, folder))
        result["same_words_and_timestamps"] = timed_words(folder) == timed_words(RUNS / name)
        result["speedup"] = (
            read_json(HERE / "results", "runtime")[name]["elapsed_sec"] / timings["elapsed_sec"]
        )
    else:
        ref = list(csv.DictReader((REFERENCES / (name + ".csv")).open()))
        slides = extraction["segments"]
        covered = [
            any(s["start_time"] <= float(x["second"]) < s["end_time"] for s in slides) for x in ref
        ]
        result.update(
            duration_sec=extraction["ssim"]["video"]["duration"],
            samples=len(ref),
            positive_samples=sum(int(x["visible"]) for x in ref),
            covered_positives=sum(c and x["visible"] == "1" for x, c in zip(ref, covered)),
            false_positives=sum(c and x["visible"] == "0" for x, c in zip(ref, covered)),
            uncovered_seconds=[
                x["second"] for x, c in zip(ref, covered) if not c and x["visible"] == "1"
            ],
            assigned_words=result["transcript_words"] - len(content["unassigned_speech"]),
        )
    out = HERE / "results" / "adaptive"
    out.mkdir(exist_ok=True)
    (out / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(name, timings["elapsed_sec"], result["verifier"], result.get("speedup"))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        compare(name)
