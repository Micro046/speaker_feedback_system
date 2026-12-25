"""Synthetic checks: no model inference, no presentation-specific thresholds."""
import tempfile
import unittest
from pathlib import Path
from speaker_feedback.reporting.multimodal_review import analyze_multimodal, selected_prompts, tokens
from speaker_feedback.reporting.rehearsal import render_guide
from speaker_feedback.reporting.offline_pdf import write_evidence_pdf

LONG = ("Automatic translation reduces language barriers for international readers "
        "community volunteers create informative articles and explain complex concepts "
        "without repeating every sentence that appears in the visual material")
EXTRA = ("The next section describes practical examples and explains the experiment. "
         "Several observations support a wider discussion of language technologies and access.")
def make_case(ocr=LONG, speech=LONG, conf=.97, screen="accepted", start=0):
    words = [dict(text=w,start=i*.2,end=i*.2+.15) for i,w in enumerate(speech.split())]
    row=dict(slide_id=1, start_time=0., end_time=120., ocr_text=ocr, ocr_status="produced",
             ocr_backend="legacy_rapidocr", ocr_best_time=1., image_path="representative.png",
             assigned_word_units=len(words), description="A slide",description_status="generated_unverified",
             speech_text=speech,local_review="Inspect the frame.")
    seg=dict(row,semantic_screen_status=screen,ocr_frame_index=25,ocr_attempts=[
        dict(frame_index=25,result=dict(source="legacy_rapidocr",status="produced",text=ocr,confidence=conf))])
    return row,seg,words

class MultimodalReviewTests(unittest.TestCase):
    def analyze(self, *args, **kwargs):
        row,seg,words=make_case(*args,**kwargs)
        result=analyze_multimodal([row],{"segments":[seg]},words,0.)
        return result,result["candidates"][0]

    def test_verbatim_overlap_counted_once(self):
        review,row=self.analyze()
        self.assertEqual(row["matched_speech_tokens"],row["speech_tokens"])
        self.assertEqual(row["overlap_fraction"],1)
        self.assertEqual(row["redundancy"],"review")
        self.assertEqual(len(selected_prompts(review)),1)

    def test_distinct_unrelated_speech(self):
        review,row=self.analyze(speech=EXTRA)
        self.assertEqual(row["matched_speech_tokens"],0)
        self.assertEqual(row["redundancy"],"not_triggered")
        self.assertEqual(selected_prompts(review),[])

    def test_topic_word_overlap_is_not_phrase_match(self):
        _,row=self.analyze(speech=" ".join(reversed(LONG.split())))
        self.assertEqual(row["matched_speech_tokens"],0)

    def test_low_or_unknown_confidence(self):
        for conf in (.5,None,float("nan")):
            _,row=self.analyze(conf=conf)
            self.assertEqual(row["reason"],"unknown_or_low_ocr_confidence")
            self.assertIsNone(row["overlap_fraction"])
            self.assertEqual(row["text_load"],"withheld")

    def test_uncertain_screen(self):
        _,row=self.analyze(screen="uncertain_forward_to_ocr")
        self.assertEqual(row["reason"],"uncertain_screen_candidate")

    def test_no_presenter_speech(self):
        _,row=self.analyze(speech="")
        self.assertEqual(row["reason"],"no_presenter_speech")

    def test_brief_speech(self):
        _,row=self.analyze(speech="Automatic translation reduces language barriers")
        self.assertEqual(row["redundancy"],"withheld")
        self.assertEqual(row["reason"],"too_little_speech_for_overlap")

    def test_pre_presenter_filter(self):
        r,s,w=make_case()
        row=analyze_multimodal([r],{"segments":[s]},w,120)["candidates"][0]
        self.assertEqual(row["reason"],"no_presenter_speech")

    def test_repeated_ocr_alone_not_density_flag(self):
        _,row=self.analyze(ocr="example title "*50)
        self.assertEqual(row["text_load"],"not_triggered")

    def test_text_load_and_overlapping_phrase(self):
        # Synthetic diverse text, not a real slide or a learned threshold.
        text=LONG+" "+EXTRA+" "+" ".join("concept"+str(x) for x in range(40))
        review,row=self.analyze(ocr=text)
        self.assertEqual(row["text_load"],"review")
        self.assertEqual(len(selected_prompts(review)),2)

    def test_mismatched_candidate_raises(self):
        r,s,w=make_case()
        with self.assertRaises(ValueError):
            analyze_multimodal([r],{"segments":[dict(s,ocr_text="wrong")]},w,0)
        with self.assertRaises(ValueError):
            analyze_multimodal([dict(r,assigned_word_units=0)],{"segments":[s]},w,0)

    def test_vlm_without_score_and_wrong_frame(self):
        r,s,w=make_case()
        for mutation in (dict(s,ocr_frame_index=99),
                         dict(s,ocr_attempts=[dict(frame_index=25,result=dict(status="produced",source="qwen3.5",text=LONG,confidence=.99))])):
            row=analyze_multimodal([r],{"segments":[mutation]},w,0)["candidates"][0]
            self.assertEqual(row["reason"],"unknown_or_low_ocr_confidence")

    def test_phrase_never_crosses_long_gaps(self):
        r,s,w=make_case()
        for i,v in enumerate(w):v.update(start=i*3.,end=i*3.+.2)
        row=analyze_multimodal([r],{"segments":[s]},w,0)["candidates"][0]
        self.assertEqual(row["matched_speech_tokens"],0)

    def test_pdf_smoke_and_unchanged_speech_focus(self):
        r,s,w=make_case(ocr=LONG+" "+EXTRA+" "+" ".join("concept"+str(x) for x in range(40)))
        review=analyze_multimodal([r],{"segments":[s]},w,0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            focuses=[]
            render_guide(tmp/"old.pdf",{}, {},w,on_focus=focuses.append)
            render_guide(tmp/"new.pdf",{}, {},w,on_focus=focuses.append,multimodal_review=review)
            self.assertEqual(focuses[0],focuses[1])
            self.assertGreater((tmp/"new.pdf").stat().st_size,(tmp/"old.pdf").stat().st_size)
            write_evidence_pdf(tmp/"tech.pdf",[dict(r,image_path=None)],dict(title="Synthetic", duration_sec=120,
                               presenter_start_sec=0,raw_count=1,forwarded_count=1,recognized_units=len(w),
                               assigned_units=len(w),unassigned_units=0,localization_note="Synthetic",ocr_backend="Legacy"),
                               multimodal_review=review)
            self.assertTrue((tmp/"tech.pdf").read_bytes().startswith(b"%PDF"))

if __name__=="__main__":
    unittest.main()
