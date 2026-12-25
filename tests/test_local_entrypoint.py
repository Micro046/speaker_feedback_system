"""Run the new UI path without touching remote or visual models."""
from pathlib import Path
import gradio_app as ui
from speaker_feedback import pipeline,local_pipeline

def test_local_mode_is_default_legacy_and_no_remote(monkeypatch,tmp_path):
    monkeypatch.delenv("OPEN_ROUTER",raising=False)
    monkeypatch.setattr(ui,"local_available",lambda:True)
    monkeypatch.setattr(pipeline,"_new_run_directory",lambda:tmp_path)
    speech={"segments_raw":[{"words":[dict(text="Welcome",start=0,end=1)]}]}
    def speech_stage(**kw):
        assert kw["language"]=="en"
        assert kw["whisper_model_size"]=="small"
        return speech
    monkeypatch.setattr(pipeline,"analyze_speech_tool",speech_stage)
    def fake(video,start,output,speech_cb,config,focus,log,input_mode,ocr_mode,region_text):
        assert speech_cb()==speech
        assert input_mode=="camera_or_mixed" and ocr_mode=="legacy"
        for name in ("presentation_feedback_report.pdf","technical_report.pdf","coaching_diagnostics.pdf"):
            (output/name).write_bytes(b"%PDF-1.4")
        if focus: focus(None)
        yield log("Local test"),str(output/"presentation_feedback_report.pdf")
    monkeypatch.setattr(local_pipeline,"run_local_report",fake)
    outcome=list(ui.analyze("test.mp4",0,ui.LOCAL))[-1]
    assert outcome[4]["visible"] and outcome[5]["visible"] and outcome[6]["visible"]
    assert not ui.full_available()

def test_local_interface_builds_without_key(monkeypatch):
    monkeypatch.setattr(ui,"local_available",lambda:True)
    monkeypatch.setattr(ui,"full_available",lambda:False)
    app=ui.build_app()
    config=app.get_config_file()
    assert any(c["type"]=="radio" and "legacy" in str(c["props"].get("choices")) for c in config["components"])
