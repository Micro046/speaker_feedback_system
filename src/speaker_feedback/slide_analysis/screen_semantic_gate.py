"""Opt-in, frozen development screen-candidate verifier. Not calibrated."""
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

POSITIVE = [
    'a presentation slide containing informative text, diagrams or images',
    'a projected presentation slide containing content for an audience',
    'a computer screen showing a website or software demonstration',
]
NEGATIVE = [
    'a speaker standing on a stage in front of a decorative conference backdrop',
    'a talking head or close-up of a person speaking without presentation slides',
    'an event branding card containing only a conference logo',
]
MODEL_ID='google/siglip2-base-patch16-224'
REVISION='75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'
THRESHOLD=-1.401395320892334


def validate_config(cfg):
    expected={'positive_labels':POSITIVE,'negative_labels':NEGATIVE,'rejection_threshold':THRESHOLD,
              'batch_size':8,'processor_use_fast':True,'representative_frame':'interval midpoint, full frame',
              'status':'development_tuned_not_independently_validated',
              'source_commit':'0adf4d5573aa1d1bf136e0d690b2478abbf23ef5',
              'decision_rule':'max_positive_logit > max_negative_logit',
              'routing_rule':{'margin_above_zero':'accepted','margin_above_threshold_to_zero':'uncertain_forward_to_ocr','margin_at_or_below_threshold':'rejected'}}
    for k,v in expected.items():
        if cfg.get(k)!=v: raise ValueError(f'Frozen configuration mismatch: {k}')
    model=cfg['model']
    for k,v in {'model_id':MODEL_ID,'revision':REVISION,'torch':'2.9.1+cu128','transformers':'5.3.0','device':'cuda'}.items():
        if model.get(k)!=v: raise ValueError(f'Frozen model mismatch: {k}')
    return cfg


def route_margin(margin):
    if not math.isfinite(margin): raise ValueError('Nonfinite semantic margin')
    if margin > 0: return 'accepted'
    if margin > THRESHOLD: return 'uncertain_forward_to_ocr'
    return 'rejected'


def select_candidates(segments, decisions):
    """Preserve original intervals/identity and distinguish uncertain from rejected."""
    if len(segments)!=len(decisions): raise ValueError('Incomplete gate decisions')
    forwarded=[]
    for seg,d in zip(segments,decisions):
        if d['segment']!=seg: raise ValueError('Gate candidate mismatch')
        scores=d['scores']
        if set(scores)!=set(POSITIVE+NEGATIVE): raise ValueError('Missing gate scores')
        if not all(math.isfinite(v) for v in scores.values()): raise ValueError('Nonfinite gate score')
        margin=max(scores[k] for k in POSITIVE)-max(scores[k] for k in NEGATIVE)
        status=route_margin(margin)
        if margin!=d['margin'] or status!=d['status']: raise ValueError('Invalid gate decision')
        if status!='rejected':
            forwarded.append(dict(seg, semantic_screen_status=status,semantic_screen_margin=margin))
    return forwarded


class SiglipScreenVerifier:
    """Run isolated modern model interpreter with one batched call per video."""
    def __init__(self, python, config_path, logdir):
        self.python=str(python)
        self.config_path=Path(config_path).resolve()
        self.config=validate_config(json.loads(self.config_path.read_text()))
        self.config_sha256=hashlib.sha256(self.config_path.read_bytes()).hexdigest()
        self.logdir=Path(logdir);self.logdir.mkdir(parents=True,exist_ok=True)
        self.calls=0

    def verify(self, video_path, segments):
        if not segments:return []
        self.calls+=1
        worker=Path(__file__).with_name('screen_semantic_worker.py')
        env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
        request={'video_path':str(Path(video_path).resolve()),'segments':segments,'config_sha256':self.config_sha256}
        started=time.perf_counter()
        proc=subprocess.run([self.python,'-u',str(worker),str(self.config_path)],input=json.dumps(request,allow_nan=False),text=True,capture_output=True,env=env,timeout=240)
        elapsed=time.perf_counter()-started
        prefix=self.logdir/f'call_{self.calls:03d}'
        prefix.with_suffix('.stderr.log').write_text(proc.stderr)
        if proc.returncode!=0: raise RuntimeError(f'Semantic worker failed: {prefix}.stderr.log')
        payload=json.loads(proc.stdout)
        decisions=payload['decisions']; select_candidates(segments,decisions)
        prefix.with_suffix('.json').write_text(json.dumps(dict(payload,elapsed_sec_including_startup=elapsed),indent=2,allow_nan=False))
        return decisions
