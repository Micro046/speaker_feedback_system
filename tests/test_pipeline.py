"""Exercise the public application workflow without weights or network requests."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from speaker_feedback.speech_analysis.audio_processing import read_whisper_audio


def test_pcm_normalization(tmp_path):
    path = tmp_path / "speech.wav"
    samples = np.array([-32768, -16384, 0, 16384, 32767], dtype=np.int16)
    wavfile.write(path, 16000, samples)
    result = read_whisper_audio(path)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, [-1, -0.5, 0, 0.5, 32767 / 32768])


@pytest.mark.parametrize("rate,shape", [(8000, (16,)), (16000, (16, 2))])
def test_unexpected_audio_format_is_rejected(tmp_path, rate, shape):
    path = tmp_path / "unexpected.wav"
    wavfile.write(path, rate, np.zeros(shape, dtype=np.int16))
    with pytest.raises(ValueError, match="16 kHz mono"):
        read_whisper_audio(path)


def test_full_workflow_writes_both_downloads(monkeypatch, tmp_path):
    from speaker_feedback import pipeline, visual_stages
    from speaker_feedback.reporting import combined_recommendations as reporting

    speech = {
        "segments_raw": [
            {
                "words": [
                    {"text": "First", "start": 0, "end": 1},
                    {"text": "example", "start": 1, "end": 2},
                ]
            }
        ]
    }
    slides = {"segments": [dict(slide_id=1, start_time=1, end_time=2, ocr_text="Example")]}

    def delivery(video, start, result, thresholds, log):
        assert result == slides
        yield log("Checking delivery"), None
        return {}, {}, {}

    monkeypatch.setattr(pipeline, "_new_run_directory", lambda: tmp_path)
    monkeypatch.setattr(pipeline, "analyze_speech_tool", lambda **kwargs: speech)
    monkeypatch.setattr(visual_stages, "extract_slides", lambda *args: slides)
    monkeypatch.setattr(visual_stages, "analyze_delivery", delivery)
    monkeypatch.setattr(reporting, "_load_open_router_model", lambda *args: None)
    monkeypatch.setattr(reporting, "_build_content_agent", lambda model: object())
    monkeypatch.setattr(reporting, "_build_visual_agent", lambda model: object())

    async def offline(*args, **kwargs):
        return {"slides": []}

    monkeypatch.setattr(reporting, "generate_content_report", offline)
    monkeypatch.setattr(reporting, "generate_visual_report", offline)
    log, guide, technical = list(pipeline.report_downloads("presentation.mp4", 0))[-1]
    assert "Checking delivery" in log
    assert guide != technical
    assert all(Path(path).read_bytes().startswith(b"%PDF") for path in (guide, technical))
    content = json.loads((tmp_path / "content_report_payload.json").read_text())
    assert content["slides"][0]["speech"]["speech_text"] == "example"
    assert content["unassigned_speech"][0]["text"] == "First"
    assert (tmp_path / "visual_report_payload.json").is_file()
