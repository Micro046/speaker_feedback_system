def test_speech_only_needs_no_detector_or_remote_coach(monkeypatch, tmp_path):
    import gradio_app as app

    def fail(*args, **kwargs):
        raise AssertionError("Unexpected full pipeline call")

    monkeypatch.setattr(app, "_resolve_path", fail)
    monkeypatch.setattr(app, "run_combined_recommendations", fail)
    monkeypatch.setattr(app, "_new_run_directory", lambda: tmp_path)
    monkeypatch.setattr(app, "analyze_speech_tool", lambda **kw: {
        "segments_raw": [{"words": [{"text": "Welcome.", "start": 4, "end": 5}]}]})
    outputs = list(app.report_downloads("talk.mp4", 4, True))
    _, path, technical = outputs[-1]
    assert technical is None and path == str(tmp_path/"presentation_feedback_report.pdf")
    assert (tmp_path/"presentation_feedback_report.pdf").read_bytes().startswith(b"%PDF")
