import pytest
from speaker_feedback.slide_analysis.screen_semantic_gate import route_margin,select_candidates,THRESHOLD,POSITIVE,NEGATIVE
from speaker_feedback.agents.tools import slide_ocr_tool as tool

@pytest.mark.parametrize('m,status',[(1.,'accepted'),(0.,'uncertain_forward_to_ocr'),(-1.,'uncertain_forward_to_ocr'),(THRESHOLD,'rejected'),(-3.,'rejected')])
def test_routing(m,status):assert route_margin(m)==status

def decision(seg,margin):
    return dict(segment=seg,margin=margin,status=route_margin(margin),scores={**{k:margin for k in POSITIVE},**{k:0. for k in NEGATIVE}})

def test_selection_keeps_uncertain_and_preserves_ids():
    segs=[dict(slide_id=i,start_time=i,end_time=i+1) for i in (1,2,3)]
    result=select_candidates(segs,[decision(s,m) for s,m in zip(segs,[1.,-1.,-3.])])
    assert [r['slide_id'] for r in result]==[1,2]
    assert result[1]['semantic_screen_status']=='uncertain_forward_to_ocr'
    assert 'semantic_screen_status' not in segs[0]

def test_incomplete_gate_fails_loudly():
    with pytest.raises(ValueError,match='Incomplete'): select_candidates([{'slide_id':1}],[])
    with pytest.raises(ValueError,match='Nonfinite'):route_margin(float('nan'))

def test_pipeline_rejects_before_ocr(monkeypatch,tmp_path):
    raw=[dict(slide_id=1,start_time=0.,end_time=1.,bbox_xyxy=[0,0,1,1])]
    monkeypatch.setattr(tool,'build_predictor',lambda *a,**k:object())
    monkeypatch.setattr(tool,'detect_transitions_and_segments',lambda **k:dict(segments=raw))
    class Gate:
        def verify(self,video,segs):return [decision(segs[0],-3.)]
    def refine(video,segs,*a,**k):
        assert segs==[]
        return []
    monkeypatch.setattr('speaker_feedback.slide_analysis.hybrid_slide_refinement.refine_hybrid_candidates',refine)
    r=tool.slide_extraction_tool('unused','unused','unused',adaptive=True,hybrid_backend=object(),hybrid_output_dir=tmp_path/'out',hybrid_screen_verifier=Gate())
    assert r['raw_count']==1 and r['semantically_forwarded_count']==0 and r['final_count']==0
    assert len(r['screen_semantic_decisions'])==1
