"""Verify full-run logs, evidence attribution and no-cost recommendation responses."""

import json
import re
import sys
from pathlib import Path

from speaker_feedback.reporting.evidence import prepare


def verify(folder):
    def read(key):
        return json.loads((folder / (key + ".json")).read_text())

    log = (folder / "run.log").read_text()
    assert "reusing this run" not in log
    assert (folder / "presentation_feedback_report.pdf").read_bytes().startswith(b"%PDF")
    timings = {key: float(t) for key, t in re.findall(r"(\w+): completed in ([\d.]+)s", log)}
    finished = float(re.findall(r"([\d.]+)s \[.*?\] Step 7/7: Done", log)[-1])
    report_start = float(re.findall(r"([\d.]+)s \[.*?\] Step 6/7:", log)[-1])
    reqs = folder / "openrouter-requests.jsonl"
    records = [json.loads(line) for line in reqs.read_text().splitlines()] if reqs.exists() else []
    success = [r for r in records if r["http_status"] == 200]
    costs = [r["usage"].get("cost") for r in success]
    assert all(c == 0 for c in costs), costs
    payload = read("content-payload")
    response = read("content-report")["slides"]
    holds, failures, suggestions = 0, [], 0
    for s, r in zip(prepare(payload), response, strict=True):
        assert s["slide_id"] == r["slide_id"]
        if s["review_reason"]:
            assert not r["recommendations"] and r["alignment_assessment"] == "unavailable"
            holds += 1
        elif r.get("alignment_assessment") == "unavailable" and r.get("verification") not in (
            "rejected",
            "abstained",
        ):
            failures.append(s["slide_id"])
        suggestions += len(r.get("recommendations", []))
        for field, source in [
            ("ocr_excerpt", s["ocr_text"]),
            ("speech_excerpt", s["speech"]["speech_text"]),
        ]:
            excerpt = r[field].rstrip("…").removesuffix("...").strip()
            assert " ".join(excerpt.split()) in " ".join(source.split()), (field, excerpt)
    return dict(
        elapsed_sec=finished,
        stages_sec=timings,
        report_sec=round(finished - report_start, 1),
        intervals=len(response),
        withheld=holds,
        content_failures=failures,
        content_suggestions=suggestions,
        visual_failures=[
            r["slide_id"]
            for r in read("visual-report")["slides"]
            if r.get("status") == "Analysis Failed"
        ],
        requests=len(records),
        http_successes=len(success),
        reported_usd=sum(costs),
    )


if __name__ == "__main__":
    runs = Path("data/outputs/validated")
    results = {
        n: verify(runs / n) for n in (sys.argv[1:] or ["emily", "erik-hanberg", "schoolwiki"])
    }
    print(json.dumps(results, indent=2))
    if len(results) == 3:
        Path("evaluation/results/runtime.json").write_text(json.dumps(results, indent=2) + "\n")
