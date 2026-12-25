"""Synthetic tests, no private transcript or model calls."""
import copy
import unittest
import tempfile
from pathlib import Path
from speaker_feedback.reporting.coaching_release.final_coaching import exact_quote, words_for_quote
from speaker_feedback.reporting.coaching_release.comprehensive import build as base_build
from speaker_feedback.reporting.coaching_release.actionable import build, enhance, outline, independent_outline, extra_boundaries, block_labels, verify_previous
from test_release_final import timed, synth_screen, EMPTY
from speaker_feedback.reporting.coaching_release.render_comprehensive import render

class ActionableTests(unittest.TestCase):
    def entry(self,w,kind="delivery_sequence",split=None):
        e=dict(kind=kind,quote=exact_quote(w),start=w[0]["start"],end=w[-1]["end"])
        if split:e.update(left=exact_quote(w[:split]),right=exact_quote(w[split:]))
        return e
    def test_multipart_exact_and_order(self):
        w=timed("Since the initial measurements are complete now our samples are ready for analysis and we have selected four comparisons for the pilot and then we will evaluate them using the same criteria.")
        split=next(i for i,x in enumerate(w) if x["text"]=="then")
        e=self.entry(w,split=split)
        blocks=outline(w,e)
        self.assertGreaterEqual(len(blocks),3)
        self.assertEqual(" ".join(b["text"] for b in blocks),e["quote"]["text"])
        self.assertTrue(all(words_for_quote(w,b) for b in blocks))
        self.assertTrue(any(b["text"].startswith("and then") for b in blocks))
        self.assertTrue(all(a["end"]<=b["start"] for a,b in zip(blocks,blocks[1:])))
    def test_qualifier_figure_and_negation_preserved(self):
        w=timed("We collected only 12 samples and we did not measure the long term outcomes but we will test that idea in a separate pilot.")
        e=self.entry(w,"delivery_contrast",next(i for i,x in enumerate(w) if x["text"]=="but"))
        b=outline(w,e)
        self.assertEqual(" ".join(x["text"] for x in b),e["quote"]["text"])
        self.assertIn("only 12 samples"," ".join(x["text"] for x in b))
        self.assertIn("did not measure"," ".join(x["text"] for x in b))
    def test_no_split_noun_list(self):
        w=timed("We examined the temperature and pressure of the system with a carefully calibrated reference and a separate sensor.")
        self.assertFalse(extra_boundaries(w))
    def test_no_split_number_range(self):
        w=timed("The study included between 20 and 30 participants and several independent reviewers in the final pilot study.")
        self.assertFalse(extra_boundaries(w))
    def test_unreliable_boundary_withheld(self):
        w=timed("We completed the initial experiment and we produced a second result in the pilot.")
        w[5]["confidence"]=.1
        self.assertFalse(extra_boundaries(w))
    def test_unreliable_excerpt_withheld(self):
        w=timed("We completed the initial experiment and we produced a second result in the pilot.")
        for x in w:x["confidence"]=.1
        self.assertEqual([],outline(w,self.entry(w,split=5)))
    def test_long_gap_withheld(self):
        w=timed("We completed the initial experiment")
        w+=timed("and we produced a second result in the pilot.",start=10)
        self.assertEqual([],outline(w,self.entry(w,split=5)))
    def test_no_quote_no_script(self):
        self.assertEqual([],outline([],dict(kind="relative_pace",quote=None)))
    def test_untraceable_quote_no_script(self):
        w=timed("We tested the samples and we completed the pilot.")
        e=self.entry(w,split=4);e["quote"]["text"]+=" Invented conclusion"
        self.assertEqual([],outline(w,e))
    def test_independent_multipart(self):
        w=timed("We completed the first set of measurements in the lab and we selected a separate group for the next experiment and we compared the results with an independent reference in the pilot.")
        e=independent_outline(w,[])
        self.assertIsNotNone(e)
        self.assertGreaterEqual(len(outline(w,e)),3)
        self.assertIsNone(independent_outline(w,[dict(start=0,end=100,kind="relative_pace")]))
    def test_block_labels_anchored(self):
        w=timed("Since initial sampling is complete now our samples are ready for analysis and we will evaluate them with the same criteria.")
        b=outline(w,self.entry(w,split=next(i for i,x in enumerate(w) if x["text"]=="now")))
        labels=block_labels(b)
        self.assertEqual("Context or condition",labels[0])
        self.assertEqual("Transition",labels[1])
        self.assertEqual(len(b),len(labels))
    def test_no_new_for_simple_utterance(self):
        w=timed("This is the introduction to our study.")
        self.assertIsNone(independent_outline(w,[]))
    def test_numeric_source_unchanged_and_not_practice(self):
        w=timed("The study included 17 for training in the experiment.")
        r,rows=synth_screen(w,"16 for training",0,20,2)
        base=base_build(w,r,rows,0,20)
        old=copy.deepcopy(base);p=enhance(base,w)
        self.assertEqual(old,base)
        old_source=next(e for e in base["entries"] if e["kind"]=="source_comparison")
        new_source=next(e for e in p["entries"] if e["kind"]=="source_comparison")
        self.assertEqual(old_source["comparisons"],new_source["comparisons"])
        self.assertEqual(new_source["coaching_role"],"verification")
        self.assertNotIn(new_source["id"],p["priority_ids"])
        self.assertEqual(new_source["id"],p["verification_ids"][0])
        for k in ("rate_windows","screen_ledger","source_diagnostics","recognized_units","duration_sec"):
            self.assertEqual(base[k],p[k])
    def test_optional_pace_no_priority(self):
        w=[]
        # Median 100; the last rate is exactly 120, hence borderline.
        for i,n in enumerate([50,50,50,60,50]):
            w+=timed(("word "*n).strip(),start=i*30+.2,step=28/n,duration=.1)
        p=build(w,EMPTY,[],0,150,screen_available=False)
        pace=next(e for e in p["entries"] if e["kind"]=="relative_pace")
        self.assertEqual("optional_follow_up",pace["coaching_role"])
        self.assertFalse(pace["priority"])
    def test_related_pace_main_is_strong(self):
        w=[]
        for i,n in enumerate([50,60,50,50,75,75,50,50,50]):
            w+=timed(("word "*n).strip(),start=i*30+.2,step=28/n,duration=.1)
        p=build(w,EMPTY,[],0,270,screen_available=False)
        es=[e for e in p["entries"] if e["kind"]=="relative_pace"]
        self.assertEqual(2,len(es))
        self.assertEqual("optional_follow_up",es[0]["coaching_role"])
        self.assertEqual(es[1]["id"],es[0]["practice_with"])
        self.assertEqual("main",es[1]["skill_role"])
    def test_deterministic_and_index_integrity(self):
        w=timed("We completed the first set of measurements in the lab and we selected a separate group for the next experiment and we compared the results with an independent reference in the pilot.")
        p=build(w,EMPTY,[],0,35,screen_available=False)
        self.assertEqual(p,build(w,EMPTY,[],0,35,screen_available=False))
        self.assertEqual(1,len(p["entries"]))
        self.assertIsNone(p["entries"][0]["base_entry_id"])
        self.assertEqual([1],p["sections"][0]["finding_ids"])
        self.assertEqual(3,len(p["entries"][0]["practice_blocks"]))
    def test_phasef_parity_and_tamper_guard(self):
        w=timed("The study included 17 for training in the experiment.")
        r,rows=synth_screen(w,"16 for training",0,20,2)
        base=base_build(w,r,rows,0,20)
        new=enhance(base,w)
        self.assertTrue(verify_previous(base,new))
        tampered=copy.deepcopy(new)
        tampered["entries"][0]["comparisons"][0]["asr"]="invented"
        with self.assertRaises(ValueError):verify_previous(base,tampered)
    def test_render_upgraded(self):
        w=timed("We completed the first set of measurements in the lab and we selected a separate group for the next experiment and we compared the results with an independent reference in the pilot.")
        p=build(w,EMPTY,[],0,35,screen_available=False)
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/"guide.pdf";render(f,p,t)
            self.assertTrue(f.read_bytes().startswith(b"%PDF"))
if __name__=="__main__":unittest.main()
