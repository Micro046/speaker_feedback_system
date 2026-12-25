"""UI samples use real rehearsal rules and escape all text before display."""

import gradio_app as ui
from speaker_feedback.reporting.rehearsal import choose_exercise


def test_sample_cycle_has_distinct_exercises():
    cards = [ui.sample_card(i) for i in range(len(ui.SAMPLES))]
    assert len(set(cards)) == len(cards)
    assert ui.next_example(len(cards) - 1) == (0, cards[0])
    assert all("Sample coaching" in card and "Original sentence" in card for card in cards)


def test_private_transcript_is_escaped():
    focus = choose_exercise(
        [
            {"text": word, "start": 2 + i * 0.3, "end": 2 + (i + 1) * 0.3}
            for i, word in enumerate(
                "Please check this <script>bad()</script> before moving to the next step.".split()
            )
        ]
    )
    card = ui.coaching_card(focus)
    assert "<script>" not in card and "&lt;script&gt;" in card
    assert "00:02 - 00:05" in card


def test_missing_key_keeps_local_mode(monkeypatch):
    monkeypatch.delenv("OPEN_ROUTER", raising=False)
    assert not ui.full_available()
    assert "No account" in ui.mode_info(ui.SPEECH)


def test_preview_and_pdf_select_same_passage(monkeypatch, tmp_path):
    from speaker_feedback import pipeline
    from speaker_feedback.reporting.coaching_release import adapter
    import numpy as np
    import json

    words = [dict(text=t, start=i, end=i + 1,confidence=.95) for i, t in enumerate(ui.SAMPLES[0].split())]
    duration=float(len(words)+1)
    monkeypatch.setattr(adapter,"audio_levels",lambda *a:(np.zeros(int(duration*50)),duration))
    monkeypatch.setattr(pipeline, "analyze_speech_tool", lambda **kw: {"video_duration_sec":duration,"segments_raw": [{"words": words}]})
    monkeypatch.setattr(pipeline, "_new_run_directory", lambda: tmp_path)
    status, _, card, _, guide, technical, diagnostics = list(ui.analyze("talk.mp4", 0, ui.SPEECH))[-1]
    p=json.loads((tmp_path/"coaching_evidence.json").read_text())
    assert "Guide ready" in status and card==ui.coaching_card(adapter.focus_from_plan(p))
    assert guide["visible"] and diagnostics["visible"] and not technical["visible"]
