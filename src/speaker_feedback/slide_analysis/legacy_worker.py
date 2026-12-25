"""Isolated CPU worker using the original RapidOCR recognizer, without VLM fallback."""
import base64
import contextlib
import importlib.metadata as md
import json
import math
import sys
import traceback

def main():
    wire=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import cv2
        import numpy as np
        from local_ocr import recognize
        for name,version in (("rapidocr-onnxruntime","1.4.4"),("onnxruntime","1.20.1")):
            if md.version(name)!=version:
                raise RuntimeError(f"Unexpected {name} version")
        for line in sys.stdin:
            try:
                data=base64.b64decode(json.loads(line)["image"],validate=True)
                frame=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
                if frame is None: raise ValueError("Image decode failed")
                text,confidence=recognize(frame)
                if not math.isfinite(confidence): raise ValueError("Nonfinite OCR confidence")
                response={"ok":True,"result":{"text":text,"confidence":float(confidence),
                    "status":"produced" if text.strip() else "unresolved","source":"legacy_rapidocr"}}
                wire.write(json.dumps(response,ensure_ascii=False,allow_nan=False)+"\n");wire.flush()
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                wire.write(json.dumps({"ok":False,"error":str(exc)})+"\n");wire.flush()
                return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())
