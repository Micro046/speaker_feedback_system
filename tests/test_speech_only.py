def test_speech_only_needs_no_detector_or_remote_coach(monkeypatch, tmp_path):
    from speaker_feedback import pipeline as app
    from speaker_feedback.config import runtime

    def fail(*args, **kwargs):
        raise AssertionError("Unexpected full pipeline call")

    monkeypatch.setattr(runtime, "resolve_path", fail)
    monkeypatch.setattr(app, "_new_run_directory", lambda: tmp_path)
    from speaker_feedback.reporting.coaching_release import adapter
    import numpy as np
    monkeypatch.setattr(adapter,"audio_levels",lambda *a:(np.zeros(300),6.))
    monkeypatch.setattr(
        app,
        "analyze_speech_tool",
        lambda **kw: {"video_duration_sec":6., "segments_raw": [{"words": [{"text": "Welcome.", "start": 4, "end": 5}]}]},
    )
    outputs = list(app.report_downloads("talk.mp4", 4, True))
    _, path, technical = outputs[-1]
    assert technical is None and path == str(tmp_path / "presentation_feedback_report.pdf")
    assert (tmp_path / "presentation_feedback_report.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "coaching_diagnostics.pdf").read_bytes().startswith(b"%PDF")
