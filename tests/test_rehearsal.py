import pytest

from speaker_feedback.reporting.rehearsal import (
    choose_exercise,
    find_excerpt,
    render_guide,
    replay_items,
    words_from_speech,
)


def timed(text):
    return [dict(start=i, end=i + 0.8, text=t) for i, t in enumerate(text.split())]


def test_pause_is_grounded_without_slides():
    words = timed("We visited 120 schools in winter and returned to each one in spring.")
    exercise = choose_exercise(words)
    assert exercise["text"] == " ".join(w["text"] for w in words)
    assert "winter  [pause]  and returned" in exercise["example"]
    assert "number" in exercise["check"]
    assert exercise["start"] == 0 and exercise["end"] == words[-1]["end"]


def test_edited_notes_require_literal_quote_and_derive_times():
    words = timed("It cost money.")
    words[1]["text"] = "cost real"
    assert find_excerpt(words, "real money.") == dict(start=1, end=2.8, text="real money.")
    with pytest.raises(ValueError):
        find_excerpt(words, "cost nothing.")


def test_speech_filtered_once():
    assert words_from_speech({"segments_raw": [{"words": timed("hello [*]")}]}) == timed("hello")


def test_skip_greeting_and_avoid_reusing_focus():
    words = timed(
        "Hello and welcome to my short talk. Here is the problem we need to solve. "
        "We counted 125 objects and found five different colours. "
        "Please take the survey and share your findings tomorrow."
    )
    focus = choose_exercise(words)
    items = replay_items(words, focus, {}, {})
    assert [item["title"] for item in items] == ["Test the opening", "Test the takeaway"]
    assert items[0]["text"].startswith("Here")
    assert items[0]["end"] <= focus["start"] < focus["end"] <= items[-1]["start"]


@pytest.mark.parametrize("transcript", ["", "A < B & C.", "One very long word " + "x" * 500])
def test_pdf_handles_missing_and_unusual_text(tmp_path, transcript):
    out = render_guide(tmp_path / "report.pdf", {}, {}, timed(transcript), "<test>" * 100)
    assert out.read_bytes().startswith(b"%PDF")


def test_grounded_list_and_question():
    from speaker_feedback.reporting.rehearsal import screen_example

    words = timed("We collect creative works like stories, poems, paintings and illustrations.")
    slide = dict(
        start_time=0, end_time=11, verification="accepted", ocr_excerpt="Student creative works"
    )
    assert "stories" in screen_example(words, {"slides": [slide]})["example"]
    assert screen_example(words, {"slides": [dict(slide, verification="rejected")]}) is None
    qa = timed("Why does it matter? It helps people find the nearest school.")
    assert "matter?  [pause]" in choose_exercise(qa)["example"]
    qa[4]["start"] += 20
    assert "matter?  [pause]" not in choose_exercise(qa)["example"]
