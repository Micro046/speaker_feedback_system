"""Local-mode logic, guardrails, and evidence regressions (no model downloads)."""
import os
import tempfile
import unittest
from pathlib import Path

from speaker_feedback.slide_analysis.fixed_region import parse_region,pixel_box
from speaker_feedback.reporting.local_evidence import assemble_records,outside_passages
from speaker_feedback.reporting.offline_pdf import description_status,write_evidence_pdf
from speaker_feedback.alignment import _assign_speech

class LocalDemoTests(unittest.TestCase):
    def test_region_parser(self):
        self.assertEqual(pixel_box(parse_region("10, 5, 75, 90"),200,100),[20,5,150,90])
        for s in ("0,0,101,90","nan,0,100,100","10,0,5,100","0,0,50","", "1,2,3,4,5"):
            with self.assertRaises(ValueError):
                parse_region(s)

    def test_outside_separated(self):
        words=[dict(text="First",start=0,end=1),dict(text="Later",start=4,end=5),
               dict(text="Last",start=8,end=9)]
        segments=[dict(start_time=2,end_time=3),dict(start_time=6,end_time=7)]
        groups=outside_passages(words,segments)
        self.assertEqual([x["text"] for x in groups],["First","Later","Last"])
        self.assertEqual([x["units"] for x in groups],[1,1,1])

    def test_duplicate_and_truncated_descriptions(self):
        self.assertEqual(description_status("Title",False,"title","Speech"),("","withheld_duplicate_source"))
        self.assertEqual(description_status("A heading",True,"title","Speech"),("","unavailable"))
        self.assertEqual(description_status("A diagram",False,"title","Speech"),("A diagram","generated_unverified"))

    def test_assignment_sources_and_pdf(self):
        words=[dict(text="Welcome",start=0,end=.5),
               dict(text="Example",start=2,end=2.5),
               dict(text="Additional",start=4,end=4.5)]
        speech={"segments_raw":[{"words":words}]}
        seg=dict(slide_id=1,start_time=1,end_time=3,ocr_text="Visual title",ocr_status="produced",
                 ocr_backend="legacy_rapidocr",image_path=None,ocr_best_time=None)
        actual,rows,gaps=assemble_records(speech,{"segments":[seg]},
            {1:dict(raw_description="A diagram",limit_reached=False)},_assign_speech)
        self.assertEqual(actual,words)
        self.assertEqual(rows[0]["speech_text"],"Example")
        self.assertEqual(rows[0]["ocr_text"],"Visual title")
        self.assertEqual(rows[0]["description"],"A diagram")
        self.assertEqual([p["text"] for p in gaps],["Welcome","Additional"])
        self.assertEqual(sum(r["assigned_word_units"] for r in rows)+sum(p["units"] for p in gaps),3)
        with tempfile.TemporaryDirectory() as tmp:
            write_evidence_pdf(Path(tmp)/"report.pdf",rows,dict(title="Test <A> & B",duration_sec=5,
              presenter_start_sec=0,raw_count=1,forwarded_count=1,recognized_units=3,assigned_units=1,
              unassigned_units=2,outside_passages=gaps,localization_note="User selected",ocr_backend="Legacy"))
            self.assertTrue((Path(tmp)/"report.pdf").read_bytes().startswith(b"%PDF"))

    def test_no_slide_and_empty_speech(self):
        words,rows,outside=assemble_records({"segments":[dict(text="old",start=0,end=1)]},
                                            {"segments":[]},{},_assign_speech)
        self.assertEqual((words,rows,outside),([],[],[]))

    def test_fixed_region_ignores_changing_side_pane(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV unavailable")
        import numpy as np
        from speaker_feedback.slide_analysis.fixed_region import fixed_region_candidates
        from speaker_feedback.slide_analysis.hybrid_slide_refinement import refine_hybrid_candidates
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.mp4"
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),8,(128,64))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(48):
                    f=np.zeros((64,128,3),np.uint8)
                    f[:,:80]=30 if i<24 else 220
                    f[:,80:]=30 if (i//4)%2 else 220
                    writer.write(f)
            finally: writer.release()
            r=fixed_region_candidates(path,parse_region("0,0,62.5,100"))
            self.assertEqual(len(r["transitions"]),1)
            self.assertAlmostEqual(r["transitions"][0],3,delta=.5)
            self.assertEqual(r["segments"][0]["bbox_xyxy"],[0,0,80,64])
            class Backend:
                def recognize(self,frame):
                    if frame.shape!=(64,80,3): raise AssertionError(frame.shape)
                    return dict(text="Test",status="produced",source="legacy_rapidocr")
            rows=refine_hybrid_candidates(path,r["segments"],Backend(),Path(tmp)/"images",input_mode="fixed_region")
            self.assertTrue(all(x["ocr_backend"]=="legacy_rapidocr" for x in rows))
            self.assertTrue(all(x["ocr_frame_selection"]=="midpoint_first" for x in rows))

if __name__=="__main__":
    unittest.main()
