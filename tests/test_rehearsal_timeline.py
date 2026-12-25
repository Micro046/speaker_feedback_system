"""Layout-only regressions; preserve actual selection and evidence."""
import tempfile
import unittest
from pathlib import Path
from speaker_feedback.reporting.rehearsal_timeline import timeline_entries,write_timeline_pdf,_time
from speaker_feedback.reporting.rehearsal import render_guide,choose_exercise

def focus():
    return dict(start=163.76,end=177.78,headline="Give the question room",text="A transcript?",
                why="An explanation follows.",keep="Keep the question.",cue="Wait one beat.",
                example="A transcript? [pause]",kind="Delivery cue",check="Compare both takes.")
def replay(a,b,title):
    return dict(start=a,end=b,title=title,text="A literal excerpt.",cue="Check the excerpt.")
def review():
    return dict(candidates=[
        dict(slide_id=10,start_time=257.75,end_time=272.75,representative_time=265.,
             redundancy="review",text_load="not_triggered",overlap_fraction=.677419,
             matched_speech_tokens=21,speech_tokens=31,
             matched_spans=[dict(start=261.02,end=268.94,token_count=21,normalized_text="a matching phrase")]),
        dict(slide_id=3,start_time=52.75,end_time=79.25,representative_time=55.4,
             redundancy="not_triggered",text_load="review",ocr_tokens=64,ocr_distinct_tokens=45)])
class TimelineTests(unittest.TestCase):
    def test_global_order_preserves_priority_and_evidence(self):
        f=focus()
        rows=timeline_entries(f,[replay(328,332,"Test the takeaway"),replay(45,52,"Test the opening")],review())
        self.assertEqual([r["start"] for r in rows],[45,52.75,163.76,261.02,328])
        self.assertEqual([r["priority"] for r in rows],[False,False,True,False,False])
        self.assertEqual(rows[2]["action"],f["cue"])
        self.assertEqual(rows[2]["keep"],f["keep"])
        self.assertEqual(rows[2]["check"],f["check"])
        self.assertIn("21/31",rows[3]["evidence"])
        self.assertIn("64 word tokens",rows[1]["evidence"])

    def test_rounding_and_minute_carry(self):
        self.assertEqual(_time(59.99),"01:00.0")
        self.assertEqual(_time(261.02),"04:21.0")

    def test_bad_interval(self):
        for a,b in [(5,4),(float("nan"),5),(-3,1)]:
            with self.assertRaises(ValueError):
                timeline_entries(None,[replay(a,b,"invalid")])

    def test_empty_and_no_trigger(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"empty.pdf"
            write_timeline_pdf(p,"No evidence",[],has_screen_review=True)
            self.assertTrue(p.read_bytes().startswith(b"%PDF"))

    def test_long_title_and_text(self):
        r=replay(1,4,"TITLE"*500);r["text"]="a"*2000;r["cue"]="b"*2000
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"long.pdf"
            write_timeline_pdf(p,"Title"*500,timeline_entries(None,[r]))
            self.assertTrue(p.read_bytes().startswith(b"%PDF"))

    def test_speech_only_focus_preserved(self):
        words=[dict(text=x,start=i,end=i+.2) for i,x in enumerate(
            "Why does it matter? It helps people find the nearest school.".split())]
        selected=[]
        with tempfile.TemporaryDirectory() as d:
            render_guide(Path(d)/"speech.pdf",{}, {},words,"Test",on_focus=selected.append)
        self.assertEqual(selected[0],choose_exercise(words))

if __name__=="__main__":unittest.main()
