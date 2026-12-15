from speaker_feedback.reporting.evidence import verify_coaching, verify_visual


def test_guard_and_anchored_exercise():
    slide = dict(
        ocr_text="Creative works",
        start_time=1,
        end_time=10,
        speech=dict(speech_text="We collect creative works here"),
    )
    fake = dict(
        action="point",
        slide_quote="Creative works",
        speech_quote="right",
        recommendations=["Remove the info box"],
        evidence=["Three fillers"],
    )
    assert not verify_coaching(slide, fake)["recommendations"]
    checked = verify_coaching(slide, dict(fake, speech_quote="collect creative works"))
    assert checked["verification"] == "accepted" and "info box" not in str(checked)
    assert "collect creative works" in checked["recommendations"][0]


def test_counts_need_timestamps_and_transcript():
    slide = dict(
        ocr_text="One",
        start_time=1,
        end_time=10,
        speech=dict(
            speech_text="um yes um here",
            filler_occurrences={"words": [{"text": "um", "start": 2}, {"text": "um", "start": 10}]},
        ),
    )
    assert not verify_coaching(slide, {})["recommendations"]
    slide["speech"]["filler_occurrences"]["words"][1]["start"] = 7
    assert "7.00" in verify_coaching(slide, {})["evidence"][0]


def test_visual_guard():
    data = dict(slide_id=1, gaze={"distribution": {}}, gesture={})
    assert verify_visual(data, {"action": "gaze"})["status"] == "Unavailable"


def test_optional_semantic_cue(tmp_path):
    from pathlib import Path

    import pytest

    from speaker_feedback.reporting.semantic import similarity

    assert similarity("a", "b", tmp_path) is None
    folder = Path("data/models/minilm")
    related = similarity(
        "Student drawings and poems", "The pupils created artwork and poetry", folder
    )
    if related is None:
        pytest.skip("Optional MiniLM snapshot unavailable")
    assert related > similarity(
        "Student drawings and poems", "Heavy equipment at a construction site", folder
    )


def test_static_pose_without_reliable_gaze_is_withheld():
    from speaker_feedback.reporting.combined_recommendations import (
        _merge_visual_slide_data,
        _visual_summary,
    )

    data = {
        "events": {
            "gesture_by_slide": {"1": {"pose_coverage": 1, "data_quality": {"is_reliable": True}}}
        }
    }
    assert not _merge_visual_slide_data(data)
    assert not _visual_summary(data)["gaze_available"]
