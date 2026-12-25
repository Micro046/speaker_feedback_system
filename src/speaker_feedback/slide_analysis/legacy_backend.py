"""Preserve the original fast OCR backend in its isolated CPU environment."""
import base64
from pathlib import Path
from .hybrid_ocr import Worker

class LegacyOCR:
    name="legacy_rapidocr_only"

    def __init__(self, python, logdir):
        path=Path(logdir)
        path.mkdir(parents=True,exist_ok=True)
        self.worker=Worker([python,"-u",Path(__file__).with_name("legacy_worker.py")],
                           path/"legacy_ocr.log",cpu=True)

    def recognize(self, frame):
        import cv2
        ok,encoded=cv2.imencode(".png",frame)
        if not ok: raise ValueError("Cannot encode OCR input")
        return self.worker.request(base64.b64encode(encoded.tobytes()).decode("ascii"))

    def __enter__(self): return self
    def __exit__(self,*_): self.worker.close()
