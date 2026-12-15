"""Post-hoc filter replay on trusted, frozen extraction results. No timing claims."""

import csv
import json
import pickle

from score import HERE, REFERENCES, RUNS

from speaker_feedback.slide_analysis.stability import filter_repeated_backdrop


def replay(name):
    folder = RUNS.parent / "optimized" / name
    with (folder / "slide_extraction_tool.pkl").open("rb") as f:
        original = pickle.load(f)["segments"]
    kept = filter_repeated_backdrop(original)
    row = dict(original=len(original), retained=len(kept), unchanged=kept == original)
    if name == "wikimania-age-verification":
        with (REFERENCES / (name + ".csv")).open() as f:
            samples = [float(r["second"]) for r in csv.DictReader(f) if r["visible"] == "0"]
        for key, slides in [("before", original), ("after", kept)]:
            row[key] = [
                t for t in samples if any(s["start_time"] <= t < s["end_time"] for s in slides)
            ]
    return row


if __name__ == "__main__":
    names = [
        "emily",
        "erik-hanberg",
        "schoolwiki",
        "entity-explosion",
        "wikimania-age-verification",
    ]
    result = {name: replay(name) for name in names}
    (HERE / "results/adaptive/backdrop_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
