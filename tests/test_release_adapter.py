import copy
import json
from pathlib import Path
import numpy as np
import pytest
from speaker_feedback.reporting.coaching_release import adapter
from speaker_feedback.reporting.coaching_release.actionable import build
from speaker_feedback.reporting.multimodal_review import RULES

def words(text,start=1):
    return [dict(text=t,start=start+i*.4,end=start+i*.4+.35,confidence=.95) for i,t in enumerate(text.split())]

def test_adapter_exact_plan(monkeypatch,tmp_path):
    w=words("The reference method worked in the laboratory but it requires further evaluation in the field.")
    db=np.tile(np.array([-20.,-21.,-19.,-50.]),500)
    monkeypatch.setattr(adapter,"audio_levels",lambda video,duration:(db,40.))
    before=copy.deepcopy(w);selected=[]
    g,d,p,_=adapter.write_coaching(tmp_path,"fake.mp4",w,0,40,on_focus=selected.append)
    assert p==build(w,dict(rules=RULES,candidates=[]),[],0,40,db,screen_available=False)
    assert p==json.loads((tmp_path/"coaching_evidence.json").read_text())
    assert w==before and all(x.read_bytes().startswith(b"%PDF") for x in (g,d))
    assert selected==[adapter.focus_from_plan(p)]
    assert not p["screen_available"]

def test_empty_and_invalid_rejected_before_decode(monkeypatch,tmp_path):
    monkeypatch.setattr(adapter,"audio_levels",lambda *a:pytest.fail("Unexpected decode"))
    with pytest.raises(ValueError):adapter.write_coaching(tmp_path,"fake.mp4",[],0,40)
    with pytest.raises(ValueError):adapter.write_coaching(tmp_path,"fake.mp4",words("A statement."),41,40)
    assert not list(tmp_path.iterdir())

def test_release_focus_escapes_source():
    import gradio_app as ui
    p=dict(entries=[dict(id=1,coaching_role="practice",title="Check <script>",start=1,end=4,
        action="Compare this claim <script>",check="Check & preserve",quote=dict(text="<script>"))],
        priority_ids=[1],verification_ids=[],retention_ids=[])
    html=ui.coaching_card(adapter.focus_from_plan(p))
    assert "<script>" not in html and "&lt;script&gt;" in html and "Item #1" in html
    assert "No specific rehearsal cue selected" in ui.coaching_card(adapter.focus_from_plan(dict(entries=[],priority_ids=[],verification_ids=[],retention_ids=[])))

def test_download_triple_compatible_and_fourth_optional(monkeypatch,tmp_path):
    from speaker_feedback import pipeline
    g=tmp_path/"presentation_feedback_report.pdf";g.touch()
    (tmp_path/"coaching_diagnostics.pdf").touch()
    monkeypatch.setattr(pipeline,"generate_report_pdf_from_video",lambda *a,**k:iter([("start",None),("done",str(g))]))
    a=list(pipeline.report_downloads("fake",0,True))
    b=list(pipeline.report_downloads("fake",0,True,include_diagnostics=True))
    assert len(a[-1])==3 and len(b[-1])==4
    assert b[0][1:]==(None,None,None)
    assert b[-1][3]==str(tmp_path/"coaching_diagnostics.pdf")

def test_ui_reset_clears_three_downloads():
    import gradio_app as ui
    values=ui.reset_guide(0)
    assert len(values)==7
    assert all(x["visible"] is False and x["value"] is None for x in values[-3:])


def test_live_numeric_scalars_match_persisted_evidence(monkeypatch,tmp_path):
    from speaker_feedback.reporting.coaching_release.coaching_redesign import validate
    w=words("The reference method worked in the laboratory but it requires further evaluation in the field.")
    live=[dict(x,start=np.float64(x["start"]),end=np.float64(x["end"]),
              confidence=np.float64(x["confidence"])) for x in w]
    # The previous live adapter would reject these scalars, although they
    # are valid in saved evidence after JSON serialization.
    with pytest.raises(ValueError,match="Invalid or nonmonotonic"):
        validate(live)
    assert json.loads(json.dumps(live,allow_nan=False))==w
    db=np.tile(np.array([-20.,-21.,-19.,-50.]),500)
    monkeypatch.setattr(adapter,"audio_levels",lambda *a:(db,40.))
    _,_,p,_=adapter.write_coaching(tmp_path,"fake.mp4",live,0,40)
    assert p==build(w,dict(rules=RULES,candidates=[]),[],0,40,db,screen_available=False)
    assert all(type(x["start"]) is np.float64 for x in live)

@pytest.mark.parametrize("bad",[-1.,float("nan"),float("inf"),True,"1.0"])
def test_json_boundary_does_not_repair_invalid_timestamps(monkeypatch,tmp_path,bad):
    w=words("The reference method requires evaluation.")
    w[0]["start"]=bad
    monkeypatch.setattr(adapter,"audio_levels",lambda *a:(np.zeros(2000),40.))
    with pytest.raises((ValueError,TypeError)):
        adapter.write_coaching(tmp_path,"fake.mp4",w,0,40)
    assert not list(tmp_path.iterdir())

def test_json_boundary_preserves_nonmonotonic_rejection(monkeypatch,tmp_path):
    w=words("The reference method requires evaluation.")
    w[1]["start"]=.5
    monkeypatch.setattr(adapter,"audio_levels",lambda *a:(np.zeros(2000),40.))
    with pytest.raises(ValueError,match="Invalid or nonmonotonic"):
        adapter.write_coaching(tmp_path,"fake.mp4",w,0,40)
    assert not list(tmp_path.iterdir())
