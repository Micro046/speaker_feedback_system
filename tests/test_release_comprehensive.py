import unittest, copy, tempfile
from pathlib import Path
from decimal import Decimal
import numpy as np
from speaker_feedback.reporting.coaching_release.comprehensive import (build,labeled_values,numeric_differences,near_terms,contiguous,
    all_rate_windows,scene_check,one_edit)
from test_release_final import timed,synth_screen,EMPTY
from speaker_feedback.reporting.coaching_release.final_coaching import words_for_quote
from speaker_feedback.reporting.coaching_release.render_comprehensive import render

class ComprehensiveTests(unittest.TestCase):
    def test_numbers_labeled_and_ordinal(self):
        words=timed("We have these labelled groups with 17th training and 17th testing samples for the experiment.")
        review,rows=synth_screen(words,"Dataset. 15 for Training 15 for Testing",0,20,3)
        p=build(words,review,rows,0,20)
        e=next(e for e in p["entries"] if e["kind"]=="source_comparison")
        self.assertEqual({x["role"] for x in e["comparisons"] if x["type"]=="labeled_number"},{"training","testing"})
        self.assertTrue(all(x["ordinal"] for x in e["comparisons"]))
        self.assertIn("recognition",e["observation"])
        self.assertTrue(all(words_for_quote(words,x["quote"]) for x in e["comparisons"]))
    def test_metrics(self):
        values=labeled_values("Accuracy: 91.2% Recall is 87 percent")
        self.assertEqual([(v["role"],Decimal(v["value"]),v["unit"]) for v in values],
                        [("accuracy",Decimal("91.2"),"percent"),("recall",Decimal("87"),"percent")])
    def test_equal_no_mismatch(self):
        w=timed("We observed the accuracy is 91 percent within the experiment.")
        self.assertFalse(numeric_differences("Accuracy: 91%",[w]))
    def test_different_unit_no_mismatch(self):
        w=timed("The pilot data uses 30 samples for training during the evaluation.")
        self.assertFalse(numeric_differences("20 for Training",[w]))
    def test_qualified_no_mismatch(self):
        w=timed("The pilot data uses about 30 for training during the evaluation.")
        self.assertFalse(numeric_differences("20 for Training",[w]))
    def test_roles_not_confused(self):
        w=timed("The pilot data uses 30 for testing during the evaluation.")
        self.assertFalse(numeric_differences("20 for Training",[w]))
    def test_ambiguous_repeated(self):
        w=timed("We use 30 for training and then 40 for training in a different experiment.")
        self.assertFalse(numeric_differences("20 for Training",[w]))
    def test_avoid_count_role_as_adjective(self):
        self.assertFalse(labeled_values("20 training epochs"))
        self.assertFalse(labeled_values("accuracy is 0.9"))
        self.assertFalse(labeled_values("5-10 for testing"))
        self.assertFalse(labeled_values("-10 for testing"))
    def test_no_generic_unaligned_numbers(self):
        w=timed("The first participant gave 30 responses on the questionnaire in our experiment.")
        self.assertFalse(numeric_differences("20 for Training",[w]))
    def test_technical_term(self):
        w=timed("Our system performs cortical neural signal filtering before analysis.")
        self.assertTrue(one_edit("neural","neutral"))
        r=near_terms("System performs cortical neutral signal filtering before analysis.",[w])
        self.assertTrue(any(x["asr_term"]=="neural" and x["screen_term"]=="neutral" for x in r))
        self.assertFalse(near_terms("neutral language translation", [w]))
        self.assertFalse(near_terms("cortical neural signals filtering", [w]))
    def test_no_weak_crop(self):
        w=timed("We use 30 for training during this study.")
        r,s=synth_screen(w,"20 for training",0,20,2)
        r["candidates"][0]["reason"]="uncertain_screen_candidate"
        self.assertIsNone(scene_check(w,r["candidates"][0],s[0]))
    def test_sparse_no_forced_item(self):
        w=timed("Thank you.")
        p=build(w,EMPTY,[],0,15)
        self.assertEqual([],p["entries"])
        self.assertEqual(1,len(p["rate_windows"]))
        self.assertEqual("partial_window",p["rate_windows"][0]["reason"])
    def test_complete_coverage_late_item(self):
        w=timed("The pilot data uses 30 for training during the evaluation.",start=325)
        r,s=synth_screen(w,"20 for Training",320,350,330)
        p=build(w,r,s,0,361)
        self.assertEqual(0,p["screen_ledger"][0]["start"])
        self.assertEqual(361,p["screen_ledger"][-1]["end"])
        self.assertEqual(361,sum(v["end"]-v["start"] for v in p["screen_ledger"]))
        self.assertEqual(361,sum(v["end"]-v["start"] for v in p["rate_windows"]))
        self.assertGreater(p["entries"][0]["start"],320)
        self.assertEqual([1],p["sections"][2]["finding_ids"])
    def test_multiple_pace_runs(self):
        w=[]
        for i,n in enumerate([22,22,45,22,22,45,22]):
            w+=timed(("word "*n).strip(),start=i*30+.1,step=28/n,duration=.1)
        p=build(w,EMPTY,[],0,214)
        self.assertEqual([60,150],[v["start"] for v in p["entries"] if v["kind"]=="relative_pace"])
        self.assertEqual(8,len(p["rate_windows"]))
    def test_deterministic_and_conservation(self):
        w=timed("We compared 32 for testing against the existing approach during the pilot.")
        r,s=synth_screen(w,"20 for Testing",0,10,3)
        old=copy.deepcopy((w,r,s))
        p=build(w,r,s,0,13)
        self.assertEqual(p,build(w,r,s,0,13))
        self.assertEqual(old,(w,r,s))
        self.assertEqual(len(w),sum(z["word_units"] for z in p["sections"]))
        self.assertEqual(len(w),sum(z["units"] for z in p["rate_windows"]))
    def test_more_than_three_items(self):
        words=[];cs=[];rows=[]
        for i in range(5):
            w=timed("We use 30 for training during the experiment as described.",start=60*i+2)
            words+=w;r,s=synth_screen(w,"20 for training",60*i,60*i+25,60*i+2)
            r["candidates"][0]["slide_id"]=i+1;s[0]["slide_id"]=i+1
            cs+=r["candidates"];rows+=s
        p=build(words,dict(rules=EMPTY["rules"],candidates=cs),rows,0,300)
        self.assertEqual(5,len(p["entries"]))
        self.assertEqual(3,len(p["priority_ids"]))
        self.assertEqual(sorted(e["start"] for e in p["entries"]),[e["start"] for e in p["entries"]])
    def test_retention_question_not_forced(self):
        w=timed("What does this measure?",start=1)
        w+=timed("The instrument records the current across the circuit.",start=3.2)
        p=build(w,EMPTY,[],0,12,screen_available=False)
        self.assertEqual(["retain_question"],[e["kind"] for e in p["entries"]])
        self.assertFalse(p["priority_ids"])
    def test_retention_figure_only_speech_mode(self):
        w=timed("Our pilot measured over 20 samples across three different sites.")
        mixed=build(w,EMPTY,[],0,12)
        speech=build(w,EMPTY,[],0,12,screen_available=False)
        self.assertFalse(mixed["entries"])
        self.assertTrue(any(e["kind"]=="retain_context" for e in speech["entries"]))
    def test_partial_comparison(self):
        w=[]
        for i,n in enumerate([22,22,22,41]):
            w+=timed(("word "*n).strip(),start=i*30+.1,step=(28 if i<3 else 23)/n,duration=.1)
        p=build(w,EMPTY,[],0,115)
        self.assertTrue(p["rate_windows"][-1]["partial"])
        self.assertTrue(p["rate_windows"][-1]["faster"])
    def test_render(self):
        w=timed("The dataset has 30 for training and the rest for testing in our experiment.")
        r,s=synth_screen(w,"20 for training",0,20,3)
        p=build(w,r,s,0,65)
        with tempfile.TemporaryDirectory() as tmp:
            pdf=Path(tmp)/"test.pdf";render(pdf,p,tmp)
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF-"))

if __name__=="__main__":unittest.main()
