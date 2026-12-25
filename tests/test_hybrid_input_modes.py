import cv2
import numpy as np
import pytest
from speaker_feedback.slide_analysis.hybrid_slide_refinement import refine_hybrid_candidates
from speaker_feedback.agents.tools.slide_ocr_tool import slide_extraction_tool

@pytest.fixture
def video(tmp_path):
    p=tmp_path/'synthetic.mp4'
    w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),10,(80,60))
    assert w.isOpened()
    for i in range(20):
        w.write(np.full((60,80,3),40+i,np.uint8))
    w.release()
    return p

class Backend:
    def __init__(self, fail_first=False):
        self.shapes=[]
        self.fail_first=fail_first
    def recognize(self, frame):
        self.shapes.append(frame.shape)
        if self.fail_first and len(self.shapes)==1:
            return dict(text='',status='unresolved',source='qwen3.5')
        return dict(text='Visible slide text',status='produced',source='primary')

def test_full_frame_midpoint(video,tmp_path):
    b=Backend()
    seg=dict(slide_id=1,start_time=0.,end_time=2.,bbox_xyxy=[20,0,50,60])
    row=refine_hybrid_candidates(video,[seg],b,tmp_path/'full',input_mode='slide_only')[0]
    assert b.shapes==[(60,80,3)]
    assert row['ocr_frame_index']==10
    assert row['bbox_xyxy']==[20,0,50,60]
    assert row['ocr_input_bbox_xyxy']==[0,0,80,60]
    assert row['ocr_frame_selection']=='midpoint_first'

def test_mixed_default_uses_crop(video,tmp_path):
    b=Backend()
    seg=dict(slide_id=1,start_time=0.,end_time=2.,bbox_xyxy=[20,0,50,60])
    row=refine_hybrid_candidates(video,[seg],b,tmp_path/'crop')[0]
    assert b.shapes==[(60,30,3)]
    assert row['ocr_frame_selection']=='sharpness_first'

def test_midpoint_retry_remains_inside_interval(video,tmp_path):
    b=Backend(fail_first=True)
    seg=dict(slide_id=1,start_time=.1,end_time=1.9,bbox_xyxy=[20,0,50,60])
    row=refine_hybrid_candidates(video,[seg],b,tmp_path/'retry',input_mode='slide_only')[0]
    assert len(row['ocr_attempts'])==2 and row['ocr_status']=='produced'
    assert row['ocr_attempts'][0]['frame_index']==10
    assert all(.1 <= a['time_sec'] < 1.9 for a in row['ocr_attempts'])
    assert b.shapes==[(60,80,3),(60,80,3)]

def test_invalid_input_modes(tmp_path):
    with pytest.raises(ValueError,match='Unknown hybrid input mode'):
        refine_hybrid_candidates('unused',[],Backend(),tmp_path/'invalid',input_mode='unknown')
    with pytest.raises(ValueError,match='requires the hybrid backend'):
        slide_extraction_tool('unused','unused','unused',hybrid_input_mode='slide_only')
