"""Renderer-only regression on synthetic evidence."""
import copy,re,tempfile,unittest
from pathlib import Path
import numpy as np
from test_release_final import timed,EMPTY,synth_screen
from speaker_feedback.reporting.coaching_release.comprehensive import build as build_base
from speaker_feedback.reporting.coaching_release.actionable import build,enhance
from speaker_feedback.reporting.coaching_release.render_polished import render

def pdf_pages(p):
    data=p.read_bytes()
    assert data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]
    return len(re.findall(rb"/Type\s*/Page\b",data))

def long_plan():
    sentences={
        1:"The reference system consumes less power in the laboratory but its behavior outside the laboratory still requires evaluation.",
        5:"We allocated 18 for training and 25 for testing in the initial experiment.",
        8:"Since our sampling is complete now our data is ready for analysis and we have selected three instruments to evaluate and then we will compare the measurements with a separate reference.",
        13:"We expect the new instrument to improve the stability of our measurements but the current test does not establish how it behaves in the field."
    }
    words=[]
    for i in range(22):
        n=75 if i in (6,7) else 62 if i==18 else 50
        sentence=sentences.get(i,"The laboratory team examined the records from the latest measurement session.")
        remaining=n-len(sentence.split())
        extra=" ".join(["sample"]*(remaining-1)+["record."])
        words+=timed(sentence+" "+extra,start=i*30+.2,step=27/n,duration=27/n-.015)
    review,rows=synth_screen(words,"20 for training 25 for testing",150,180,157)
    db=np.tile(np.array([-20.,-21.,-19.,-50.]),10000)
    base=build_base(words,review,rows,0.,660.,db)
    return base,enhance(base,words)


class PolishTests(unittest.TestCase):
    def test_layout_only(self):
        _,p=long_plan();old=copy.deepcopy(p)
        with tempfile.TemporaryDirectory() as d:
            q=Path(d);render(q/"g.pdf",p,q);render(q/"d.pdf",p,q,report_kind="diagnostics")
            self.assertGreater(pdf_pages(q/"g.pdf"),0)
            self.assertLessEqual(pdf_pages(q/"g.pdf"),4)
            self.assertGreater(pdf_pages(q/"d.pdf"),0)
            self.assertEqual(p,old)
    def test_long_ledger_layout_only(self):
        _,p=long_plan()
        # Synthetic presentation ledger, not a real recording or measurement.
        template=p["screen_ledger"][0]
        p["screen_ledger"]=[dict(template,start=i*30,end=(i+1)*30,slide_id=i+1) for i in range(22)]
        p["screen_candidates"]=22;old=copy.deepcopy(p)
        with tempfile.TemporaryDirectory() as d:
            q=Path(d);render(q/"d.pdf",p,q,report_kind="diagnostics")
            self.assertGreaterEqual(pdf_pages(q/"d.pdf"),2)
            self.assertEqual(p,old)
    def test_no_forced_content(self):
        p=build(timed("Thank you."),EMPTY,[],0,20,None,screen_available=False)
        self.assertFalse(p["entries"])
        with tempfile.TemporaryDirectory() as d:
            q=Path(d);render(q/"guide.pdf",p,q)
            self.assertEqual(1,pdf_pages(q/"guide.pdf"))
    def test_invalid_mode_rejected(self):
        _,p=long_plan()
        with tempfile.TemporaryDirectory() as d:
            q=Path(d)
            with self.assertRaises(ValueError):render(q/"bad.pdf",p,q,report_kind="invalid")
            self.assertFalse((q/"bad.pdf").exists())
if __name__=="__main__":unittest.main()
