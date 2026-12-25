"""Additional phase F synthetic tests; no private examples."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from speaker_feedback.reporting.coaching_release.comprehensive import build, numeric_differences, near_terms, pace_cards
from speaker_feedback.reporting.coaching_release.final_coaching import words_for_quote
from test_release_final import timed, synth_screen, EMPTY
from speaker_feedback.reporting.coaching_release.render_comprehensive import render

class RefinedTests(unittest.TestCase):
    def test_audit_missing_role(self):
        w=timed("We used 17 for training and 19 for testing in the experiment.")
        audit={}
        result=numeric_differences("16 for Training",[w],audit)
        self.assertEqual(["training"],[x["role"] for x in result])
        self.assertEqual({"testing":"missing_explicit_ocr_role_value","training":"verify_recognition"},
                         {x["role"]:x["status"] for x in audit["numeric_roles"]})
    def test_missing_spoken_role(self):
        audit={}
        self.assertFalse(numeric_differences("16 for Testing",[timed("The evaluation was on the separate dataset.")],audit))
        self.assertEqual(audit["numeric_roles"][0]["status"],"missing_explicit_asr_role_value")
    def test_all_roles_exact(self):
        w=timed("The split in our experiment used 17th training and 19th testing samples.")
        for x in w:
            if x["text"]=="17th":x["confidence"]=.2
        r=numeric_differences("16 for Training 20 for Testing",[w])
        self.assertEqual({x["role"] for x in r},{"training","testing"})
        self.assertTrue(all(words_for_quote(w,x["spoken"]["quote"]) for x in r))
        self.assertTrue(next(x for x in r if x["role"]=="training")["spoken"]["low_confidence"])
    def test_ordinal_equal_is_ambiguous(self):
        w=timed("We used 16th training in the experiment.")
        self.assertTrue(numeric_differences("16 for Training",[w])[0]["spoken"]["ordinal"])
    def test_noisy_conflicting_roles_withheld(self):
        w=timed("We used 17 for training across all the groups.")
        v=timed("Then 19 for training in the other group.",start=10)
        for x in v:x["confidence"]=.1
        audit={}
        self.assertFalse(numeric_differences("16 for Training",[w,v],audit))
        self.assertEqual(audit["numeric_roles"][0]["status"],"ambiguous_role_values")
    def test_term_low_confidence_with_context(self):
        w=timed("The instrument measures cortical neural signal filtering before analysis.")
        for x in w:
            if x["text"]=="neural":x["confidence"]=.2
        r=near_terms("cortical neutral signal filtering before analysis",[w])
        self.assertEqual(1,len(r))
        self.assertTrue(r[0]["low_confidence"])
        self.assertTrue(words_for_quote(w,r[0]["quote"]))
    def test_repeated_term_no_ambiguity(self):
        w=timed("We use cortical neural signal filtering and compare cortical neural signal filtering.")
        r=near_terms("cortical neutral signal filtering; cortical neutral signal filtering",[w])
        self.assertEqual(1,len(r))
    def test_ambiguous_term(self):
        w=timed("We apply cortical neural signal filtering before analysis.")
        self.assertFalse(near_terms("cortical neutral signal filtering; cortical neurax signal filtering",[w]))
    def test_reversed_anchor_context(self):
        w=timed("The two conditions were outside and inside of neutral.")
        self.assertFalse(near_terms("outside neural then inside", [w]))
    def test_aggregate_pace_and_missing_quote(self):
        wins=[dict(start=0,end=30,units=73,wpm=146,faster=True),
              dict(start=30,end=60,units=71,wpm=142,faster=True)]
        card=pace_cards([],wins,108)[0]
        self.assertEqual(card["aggregate"]["units"],144)
        self.assertEqual(card["aggregate"]["units_per_min"],144)
        self.assertIn("144 recognized word units in 60s",card["observation"])
        self.assertIn("no reliable complete sentence",card["action"])
        self.assertIsNone(card["quote"])
    def test_marginal_lower_priority(self):
        w=pace_cards([], [dict(start=0,end=30,units=65,wpm=130,faster=True)],108)[0]
        self.assertTrue(w["aggregate"]["borderline"])
        self.assertLess(w["priority_score"],46)
    def test_strength_is_source_feature_and_repeat_reference(self):
        w=timed("Our method improves the efficiency of the process but the estimate still needs further validation.")
        w+=timed("The second experiment produced useful preliminary results but the sample remains quite small.",start=126)
        db=np.tile(np.array([-20.,-21.,-19.,-50.]),1850)
        p=build(w,EMPTY,[],0,148,db)
        e=[x for x in p["entries"] if x["kind"]=="delivery_contrast"]
        self.assertEqual(len(e),2)
        self.assertEqual(e[1]["repeat_of"],e[0]["id"])
        self.assertEqual(2,len(p["strength_notes"]))
        self.assertTrue(all(words_for_quote(w,x[k]) for x in p["strength_notes"] for k in ("left","right")))
        self.assertTrue(all("Keep" in x["note"] for x in p["strength_notes"]))
    def test_no_unsubstantiated_strength(self):
        p=build(timed("Thank you."),EMPTY,[],0,15)
        self.assertFalse(p["strength_notes"])
    def test_screen_audit_withheld(self):
        w=timed("We have 18 for training in this experiment.")
        r,s=synth_screen(w,"16 for training",0,20,2)
        r["candidates"][0]["reason"]="uncertain_screen_candidate"
        p=build(w,r,s,0,20)
        self.assertFalse(p["source_diagnostics"][0]["eligible"])
        self.assertEqual([],p["source_diagnostics"][0]["numeric_roles"])
    def test_render_no_quote_pace(self):
        w=[]
        for i,n in enumerate([22,22,45,45,22,22]):
            w+=timed(("word "*n).strip(),start=i*30+.1,step=28/n,duration=.1)
        p=build(w,EMPTY,[],0,180,screen_available=False)
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/"report.pdf"
            render(f,p,t)
            self.assertTrue(f.read_bytes().startswith(b"%PDF-"))
if __name__=="__main__":
    unittest.main()
