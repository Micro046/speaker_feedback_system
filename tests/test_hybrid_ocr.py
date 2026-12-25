import sys
from unittest.mock import Mock

import pytest

from speaker_feedback.slide_analysis.hybrid_ocr import (
    HybridOCR, Worker, fallback_reason, route_english,
)
from speaker_feedback.slide_analysis.local_ocr import format_lines


def test_reliable_primary_does_not_call_fallback():
    fallback = Mock(side_effect=AssertionError("Must not call fallback"))
    result = route_english({"text": "Three ordinary words", "confidence": 0.88}, fallback)
    assert result["source"] == "primary"
    fallback.assert_not_called()


@pytest.mark.parametrize("text,confidence,expected", [
    ("Three ordinary words", 0.87, "low_confidence"),
    ("Only two", 0.99, "insufficient_tokens"),
    ("Three words abcdefghijklmnopqrstuvwxyz", 0.99, "possible_fused_word"),
])
def test_frozen_routing_conditions(text, confidence, expected):
    assert fallback_reason(text, confidence) == expected


def test_fallback_preserves_primary_evidence():
    primary = {"text": "Noisy extracted text", "confidence": 0.7}
    fallback = Mock(return_value={"text": "Corrected text"})
    result = route_english(primary, fallback)
    assert result["source"] == "qwen3.5"
    assert result["text"] == "Corrected text"
    assert result["primary"] == primary
    fallback.assert_called_once_with()


@pytest.mark.parametrize("fallback", [
    {"text": "NO_SLIDE"},
    {"text": ""},
    {"text": "Partial", "generation_limit_reached": True},
])
def test_unresolved_fallback_retains_evidence(fallback):
    primary = {"text": "Uncertain extracted text", "confidence": 0.6}
    result = route_english(primary, lambda: fallback)
    assert result["status"] == "unresolved"
    assert result["text"] == ""
    assert result["primary"] == primary
    assert result["fallback"] == fallback


def test_invalid_confidence_rejected():
    with pytest.raises(ValueError):
        fallback_reason("Three words here", float("nan"))


def test_non_english_not_silently_routed(tmp_path):
    with pytest.raises(ValueError):
        HybridOCR("python", "python", ".", ".", tmp_path, language="ru")


def test_original_reading_order_helper():
    class Frame:
        shape = (100, 100, 3)
    rows = [
        ([[0, 50]] * 4, "body", 0.9),
        ([[0, 5]] * 4, "title", 0.9),
        ([[0, 60]] * 4, "filtered", 0.7),
    ]
    text, confidence = format_lines(Frame(), rows)
    assert text == "title body"
    assert confidence == pytest.approx(2.5 / 3)


def test_persistent_worker_roundtrip(tmp_path):
    code = (
        "import sys,json\n"
        "for line in sys.stdin:\n"
        " d=json.loads(line); print(json.dumps({'ok':True,'result':d}),flush=True)\n"
    )
    worker = Worker([sys.executable, "-u", "-c", code], tmp_path / "worker.log")
    try:
        assert worker.request("first") == {"image": "first"}
        pid = worker.process.pid
        assert worker.request("second") == {"image": "second"}
        assert worker.process.pid == pid
    finally:
        worker.close()
    assert worker.process is None
