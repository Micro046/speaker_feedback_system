"""Regenerate presenter guides from trusted local runs, without model calls."""

import json
import pickle
import sys
from pathlib import Path

from speaker_feedback.reporting.combined_recommendations import (
    _merge_visual_slide_data,
    _visual_summary,
)
from speaker_feedback.reporting.rehearsal import render_guide, words_from_speech

TITLES = {
    "emily": "Emily Johnston   /   Mosquito research",
    "erik-hanberg": "Erik Hanberg   /   Board candidacy",
    "schoolwiki": "Schoolwiki   /   Student work in Kerala",
    "entity-explosion": "Toby Hudson   /   Entity Explosion",
    "wikimania-age-verification": "Wikimania   /   Age verification",
}


def render(folder):
    def read(key):
        return json.loads((folder / (key + ".json")).read_text())

    payload = read("visual-payload")
    allowed = {str(s["slide_id"]) for s in _merge_visual_slide_data(payload)}
    safe = [s for s in read("visual-report")["slides"] if str(s["slide_id"]) in allowed]
    reviewed = {"summary": _visual_summary(payload), "slides": safe}
    with (folder / "analyze_speech_tool.pkl").open("rb") as f:
        words = words_from_speech(pickle.load(f))
    args = read("content-report"), reviewed, words, TITLES.get(folder.name, folder.name)
    print(render_guide(folder / "automatic.pdf", *args))
    if (folder / "editor-notes.json").is_file():
        print(render_guide(folder / "reviewed.pdf", *args, notes=read("editor-notes")))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        render(Path("data/outputs/optimized") / name)
