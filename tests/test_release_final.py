import unittest
import copy
import numpy as np
from speaker_feedback.reporting.coaching_release.final_coaching import build, decode_level, local_energy, rate_windows, words_for_quote, choose_screen
from speaker_feedback.reporting.multimodal_review import RULES, tokens, analyze_multimodal
from speaker_feedback.reporting.rehearsal import phrase

def timed(s,start=1.,step=.32,duration=.28):
    return [dict(text=t,start=round(start+i*step,6),end=round(start+i*step+duration,6),confidence=.95)
            for i,t in enumerate(s.split())]

EMPTY={"rules":RULES,"candidates":[]}
def synth_screen(words,text,start,end,frame):
    seg=dict(slide_id=1,start_time=start,end_time=end,ocr_text=text,ocr_status="produced",
            ocr_best_time=frame,image_path="/local/screen.png",ocr_frame_index=10,semantic_screen_status="accepted",
            ocr_attempts=[dict(frame_index=10,result=dict(status="produced",text=text,source="legacy_rapidocr",confidence=.97))])
    row=dict(seg,assigned_word_units=sum(start<=(w["start"]+w["end"])/2<end for w in words))
    return analyze_multimodal([row],{"segments":[seg]},words,0),[row]

class Tests(unittest.TestCase):
    def test_energy(self):
        d=np.tile(np.array([-20.,-21.,-19.,-50.]),100)
        r=local_energy(d,0,4)
        self.assertEqual(r["longest_low_energy_sec"],.02)
        self.assertIsNone(local_energy(np.full(500,-20.),0,4))
    def test_no_false_silence(self):
        r=local_energy(np.r_[np.full(100,-20.),np.full(100,-50.),np.full(100,-20.)],0,6)
        self.assertIn("not speech/silence classification",r["scope"])
    def test_exact(self):
        w=timed("Our pilot covered only 20 schools.")
        q=dict(start=w[0]["start"],end=w[-1]["end"],text=phrase(w))
        self.assertEqual(words_for_quote(w,q),w)
        self.assertEqual(words_for_quote(w,dict(q,text="Our pilot covered 200 schools.")),[])
    def test_no_forced_cue(self):
        p=build(timed("Thank you."),EMPTY,[],0,15,np.full(750,-20.))
        self.assertFalse(p["entries"])
    def test_preserve_qualifier(self):
        w=timed("Our pilot included only over 20,000 samples across several distinct sites.")
        p=build(w,EMPTY,[],0,15,np.full(750,-20.))
        self.assertTrue(p["entries"])
        self.assertIn("over 20,000",p["entries"][0]["evidence"])
    def test_screen_exact(self):
        g=timed("The collected samples include several difficult edge cases. We will explain these points in detail during this discussion. Now we compare the results with another method.",start=10)
        review,rows=synth_screen(g,"The collected samples include several difficult edge cases. We will explain these points in detail during this discussion.",9.,30.,12.)
        c,_=choose_screen(g,review,rows)
        self.assertIsNotNone(c)
        self.assertIn(c["match"]," ".join(tokens(rows[0]["ocr_text"])))
        self.assertIn("does not prove slide reading",c["observation"])
        c,_=choose_screen(g,review,[dict(rows[0],ocr_text="unrelated content")])
        self.assertIsNone(c)
    def test_unreliable_excerpt(self):
        w=timed("We measured over 20,000 samples during this experiment.")
        for x in w:x["confidence"]=.1
        self.assertFalse(build(w,EMPTY,[],0,15,np.full(750,-20.))["entries"])
    def test_rate(self):
        w=[]
        s="This is a complete phrase for our rate measurement test. "
        for i,n in enumerate([3,3,6,3]):
            w+=timed(s*n,start=i*30+.5,step=29/(10*n),duration=.1)
        p=build(w,EMPTY,[],0,120,np.tile(np.array([-20.,-21.,-19.,-50.]),1500))
        self.assertTrue(any(e["kind"]=="relative_pace" for e in p["entries"]))
        self.assertEqual(len(rate_windows(w,0,120)),4)
    def test_no_fast_diagnosis_when_consistent(self):
        w=[]
        for i in range(4):w+=timed("We demonstrate a complete thought in this short recording. "*4,start=i*30+.2,step=.6,duration=.2)
        p=build(w,EMPTY,[],0,120,np.tile(np.array([-20.,-21.,-19.,-50.]),1500))
        self.assertFalse(any(e["kind"]=="relative_pace" for e in p["entries"]))
    def test_no_mutation(self):
        w=timed("We measured over 20,000 samples in the pilot only.")
        initial=copy.deepcopy(w)
        a=build(w,EMPTY,[],0,15,np.full(750,-20.))
        b=build(w,EMPTY,[],0,15,np.full(750,-20.))
        self.assertEqual(a,b);self.assertEqual(w,initial)
    def test_question_not_followed_by_answer(self):
        w=timed("What does this measure? Why is this important to our team?")
        r=build(w,EMPTY,[],0,15,np.tile(np.array([-20.,-21.,-19.,-50.]),200))
        self.assertFalse(any(e["kind"]=="delivery_practice" for e in r["entries"]))
