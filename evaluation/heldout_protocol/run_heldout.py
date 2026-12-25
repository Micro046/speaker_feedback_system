#!/usr/bin/env python3
"""PRISM 0.12D: frozen hold-out visual and word-timing evaluation.
No refitting, OCR, remote service, or source changes.
"""
from pathlib import Path
import argparse
import csv
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter

PACKAGE = Path(__file__).resolve().parent
REFS = PACKAGE / 'references'
LOCK_SHA = '398390fe852d343d99c665bc86065f38ca28fbe9f5d1ad8e833308f7e8ffef53'
SHA = '0adf4d5573aa1d1bf136e0d690b2478abbf23ef5'
SCORE_SHA = '867833e951abc11d4d78b8c74e1a7278e01a05e61560642e4ab3398ca2bddd27'
WEIGHT_SHA = 'f5277a9c9cb630aca614dd14ea26c177827ac0340aaaff7712e6542b7601df23'
CONFIG_SHA = 'cdc7a60d9b40bf74cf1103d4482350fd5cc9820087fbea6b08070c2434701caf'
WHISPER_SHA = '9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794'
LANGS = {'english':'en','russian':'ru'}
TOLERANCES = (0.5,1,2)
DETECTOR_SETTINGS = dict(adaptive=True,sample_every_sec=1.0,ssim_thresh=0.90,min_segment_sec=2.0,score_thresh=0.95)

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def verify_refs():
    require(sha(REFS/'reference_lock.json')==LOCK_SHA,'Frozen reference lock mismatch')
    lock=load(REFS/'reference_lock.json')
    for name,h in lock['files_sha256'].items():
        require(sha(REFS/name)==h,f'Frozen reference changed: {name}')
    manifest=load(REFS/'source_manifest.json')
    require(manifest['source_commit']==SHA,'Unexpected source revision')
    for name in LANGS:
        rows=read_csv(REFS/name/'ocr_references.csv')
        require(len(rows)==12 and all(r['human_verified']=='YES' for r in rows),'Incomplete OCR record')
        rows=read_csv(REFS/name/'screen_intervals.csv')
        require(len(rows)==lock['recordings'][name]['intervals'],'Interval count mismatch')
    return manifest,lock

def reference_intervals(name):
    return [dict(slide_id=r['screen_id'],start_time=float(r['start_sec']),end_time=float(r['end_sec'])) for r in read_csv(REFS/name/'screen_intervals.csv')]

def validate_intervals(rows,duration,allowance=0.0):
    prev=0.0
    ids=set()
    for row in rows:
        a,b=float(row['start_time']),float(row['end_time'])
        require(math.isfinite(a) and math.isfinite(b) and 0<=a<b<=duration+allowance,'Invalid interval')
        require(a>=prev-1e-8,'Unexpected overlapping intervals')
        require(row['slide_id'] not in ids,'Duplicate interval ID')
        prev=b;ids.add(row['slide_id'])

def union(rows,duration):
    spans=[]
    for s in sorted(rows,key=lambda r:r['start_time']):
        a=max(0.,min(duration,float(s['start_time'])))
        b=max(0.,min(duration,float(s['end_time'])))
        if b<=a:continue
        if spans and a<=spans[-1][1]+1e-8:
            spans[-1][1]=max(spans[-1][1],b)
        else:spans.append([a,b])
    return spans

def total(spans):return sum(b-a for a,b in spans)
def div(a,b):return a/b if b else None

def visibility(ref,hyp,duration):
    r,h=union(ref,duration),union(hyp,duration)
    tp=sum(max(0.,min(b,d)-max(a,c)) for a,b in r for c,d in h)
    pos=total(r);pred=total(h)
    fp=max(0.,pred-tp);fn=max(0.,pos-tp);tn=max(0.,duration-pos-fp)
    return dict(reference_visible_sec=pos,predicted_visible_sec=pred,
        true_positive_sec=tp,false_positive_sec=fp,false_negative_sec=fn,true_negative_sec=tn,
        precision=div(tp,pred),recall=div(tp,pos),f1=div(2*tp,pos+pred),
        iou=div(tp,tp+fp+fn),specificity=div(tn,tn+fp))

def at(rows,t):
    return next((s['slide_id'] for s in rows if s['start_time']<=t<s['end_time']),None)

def boundary_metrics(ref,hyp,duration,match):
    # Count each subsequent candidate onset, even after a gap; not a
    # semantic slide-identity detector. Visibility is assessed independently.
    r=[float(s['start_time']) for s in ref[1:]]
    h=[float(s['start_time']) for s in hyp[1:]]
    ru,hu=union(ref,duration),union(hyp,duration)
    return dict(
      subsequent_candidate_starts={str(t):match(r,h,t) for t in TOLERANCES},
      visibility_onsets={str(t):match([a for a,b in ru],[a for a,b in hu],t) for t in TOLERANCES},
      visibility_offsets={str(t):match([b for a,b in ru],[b for a,b in hu],t) for t in TOLERANCES})

def score_alignment(speech,ref,hyp,assign,words_from_speech):
    # Use actual production assignment, independent human screen reference,
    # and ASR midpoints. Map each candidate to the reference label at its
    # midpoint; this is temporal proxy, not validated semantic slide identity.
    words=words_from_speech(speech)
    require(bool(words),'ASR produced no timestamped units')
    require(all(math.isfinite(float(w['start'])) and math.isfinite(float(w['end'])) and float(w['start'])<=float(w['end']) for w in words),'Invalid ASR timestamps')
    buckets,unassigned=assign(speech,hyp)
    positions={id(w):i for i,w in enumerate(words)}
    assigned_labels={}
    map_to_ref={s['slide_id']:at(ref,(s['start_time']+s['end_time'])/2) for s in hyp}
    for k,ws in buckets.items():
        for w in ws:
            i=positions[id(w)]
            require(i not in assigned_labels,'Duplicated ASR word')
            assigned_labels[i]=map_to_ref[k]
    outside=[positions[id(w)] for w in unassigned]
    require(sorted(list(assigned_labels)+outside)==list(range(len(words))),'ASR units lost or duplicated')
    total_words=len(words);visible=correct_visible=correct=0
    for i,w in enumerate(words):
        t=(float(w['start'])+float(w['end']))/2
        r=at(ref,t);visible+=r is not None
        if i in assigned_labels:
            # Assigned to a candidate located offscreen is never correct
            same=r is not None and r==assigned_labels[i]
            correct_visible+=same;correct+=same
        else:correct+=r is None
    n=len(assigned_labels)
    return dict(recognized_word_units=total_words,assigned=n,unassigned=len(outside),
        visible_words=visible,correct_visible=correct_visible,correct_including_offscreen=correct,
        precision=div(correct_visible,n),recall=div(correct_visible,visible),
        accuracy_including_offscreen=div(correct,total_words),conservation_verified=True)

def self_test():
    manifest,lock=verify_refs()
    for n in LANGS:validate_intervals(reference_intervals(n),manifest['recordings'][n]['duration_sec'])
    r=[dict(slide_id='r',start_time=2.,end_time=8.)]
    h=[dict(slide_id=1,start_time=0.,end_time=5.),dict(slide_id=2,start_time=6.,end_time=10.)]
    v=visibility(r,h,10.)
    require(v['true_positive_sec']==5 and v['false_positive_sec']==4 and v['false_negative_sec']==1 and v['true_negative_sec']==0,'Visibility test failed')
    w=[dict(text='x',start=1.,end=1.2),dict(text='y',start=3.,end=3.2),dict(text='z',start=5.4,end=5.6)]
    def mock_assign(s,slides):
        # x,y assigned to candidate 1; z remains outside
        return {1:w[:2],2:[]},w[2:]
    a=score_alignment({},r,h,mock_assign,lambda s:w)
    require(a['recognized_word_units']==3 and a['assigned']==2 and a['correct_visible']==1 and a['correct_including_offscreen']==1,'Assignment test failed')
    print('Frozen reference integrity / interval / score self-checks: PASSED',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    self_test()
    if args.self_test:return
    root=Path.home()/'prism';repo=root/'repo';dev=root/'repo-enhanced'
    py=root/'PRISM/bin/python';modern=root/'PRISM_MODELS/bin/python'
    require(Path(sys.prefix).resolve()==(root/'PRISM').resolve(),'Use PRISM/bin/python, not a shared environment')
    require(modern.is_file(),'PRISM_MODELS missing')
    manifest,lock=verify_refs()
    require(subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==SHA,'Baseline commit changed')
    require(subprocess.check_output(['git','-C',str(dev),'rev-parse','HEAD'],text=True).strip()==SHA,'Enhanced base revision changed')
    require(subprocess.check_output(['git','-C',str(dev),'branch','--show-current'],text=True).strip()=='prism-enhancement-local','Unexpected development branch')
    subprocess.run(['git','-C',str(repo),'diff','--quiet',SHA,'--','src','evaluation/score.py'],check=True)
    require(sha(repo/'evaluation/score.py')==SCORE_SHA,'Baseline scoring code changed')
    hashes=manifest['enhanced_source_and_test_sha256']
    for f,h in hashes.items():require(sha(dev/f)==h,f'Frozen source changed: {f}')
    actual_files={str(p.relative_to(dev)) for folder in ('src','tests') for p in (dev/folder).rglob('*.py')}
    require(actual_files==set(hashes),'Unexpected Python files in frozen worktree')
    for f in ('src/speaker_feedback/slide_analysis/slide_transition_ssim.py','src/speaker_feedback/slide_analysis/stability.py','src/speaker_feedback/alignment.py','src/speaker_feedback/speech_analysis/audio_processing.py'):
        require(sha(repo/f)==hashes[f],f'Baseline/enhanced common module differs: {f}')
    weights=repo/'data/models/model_best.pth';cfg=repo/'data/models/my_custom_config.yaml'
    require(sha(weights)==WEIGHT_SHA and sha(cfg)==CONFIG_SHA,'Detector checkpoint/config mismatch')
    videos={}
    for lang in LANGS:
        r=manifest['recordings'][lang]
        p=repo/'data/inputs/heldout'/r['analysis_file']
        require(sha(p)==r['analysis_sha256'],f'Video hash mismatch: {lang}')
        videos[lang]=p
    gate_config=root/'evidence/phase0_10a_7b2UAUUa/frozen_gate_config.json'
    # No remote coaching or downloads. The semantic worker also checks local files.
    os.environ.update(XDG_CACHE_HOME=str(repo/'data/cache/model_cache'),
        HF_HOME=str(root/'.hf-cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        GRADIO_ANALYTICS_ENABLED='False',SF_OFFLINE_MODE='1',MPLBACKEND='Agg')
    os.environ.pop('OPEN_ROUTER',None)
    sys.dont_write_bytecode=True
    # Ensure correct import paths even outside the repo.
    sys.path[:0]=[str(dev/'src'),str(repo/'evaluation')]
    os.chdir(repo)
    whisper_path=Path(os.environ['XDG_CACHE_HOME'])/'whisper/small.pt'
    require(sha(whisper_path)==WHISPER_SHA,'Whisper checkpoint missing or altered; no download attempted')
    print('=== PHASE 0.12D: HELD-OUT VISUAL AND TEMPORAL ALIGNMENT ===',flush=True)
    run=Path(tempfile.mkdtemp(prefix='phase0_12d_',dir=root/'evidence'))
    print('Evidence:',run,flush=True)
    shutil.copytree(REFS,run/'references')
    shutil.copyfile(__file__,run/'run_heldout.py')
    shutil.copyfile(gate_config,run/'frozen_gate_config.json')
    for env,interp in [('PRISM',py),('PRISM_MODELS',modern)]:
        with (run/(env+'_freeze.txt')).open('w') as f:
            subprocess.run(['uv','pip','freeze','--python',str(interp)],stdout=f,check=True)
    from speaker_feedback.slide_analysis.slide_transition_ssim import build_predictor,detect_transitions_and_segments
    from speaker_feedback.slide_analysis.screen_semantic_gate import SiglipScreenVerifier,select_candidates
    from speaker_feedback.agents.tools.speech_analysis_tool import analyze_speech_tool
    from speaker_feedback.speech_analysis.audio_processing import get_whisper_model
    from speaker_feedback.alignment import _assign_speech
    from speaker_feedback.reporting.rehearsal import words_from_speech
    from score import match
    import torch
    import cv2
    require(torch.__version__=='2.2.2+cu121','Baseline runtime changed')
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=6*2**30,'Wait for at least 6 GiB free CUDA memory')
    print('GPU:',torch.cuda.get_device_name(0),'Free GiB:',round(torch.cuda.mem_get_info()[0]/2**30,2))
    gate=SiglipScreenVerifier(str(modern),run/'frozen_gate_config.json',run/'gate_workers')
    print('Frozen reference, source, assets, and gate config: VERIFIED',flush=True)

    # Run all visual inference before scoring. Save artifacts for later OCR;
    # do not tune any parameters in response to the held-out results.
    predictions={}
    for name,video in videos.items():
        print('\n=== VISUAL INFERENCE:',name.upper(),'===',flush=True)
        dur=manifest['recordings'][name]['duration_sec']
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        t0=time.monotonic()
        predictor=build_predictor(str(weights),str(cfg),score_thresh=0.95)
        raw=detect_transitions_and_segments(video_path=str(video),model_path=str(weights),config_path=str(cfg),predictor=predictor,**DETECTOR_SETTINGS)
        torch.cuda.synchronize()
        detector_sec=time.monotonic()-t0
        peak=torch.cuda.max_memory_allocated()/2**20
        del predictor;gc.collect();torch.cuda.empty_cache()
        require(abs(float(raw['video']['duration'])-dur)<=0.5,f'Unexpected decoded duration: {name} {raw["video"]["duration"]} vs {dur}')
        validate_intervals(raw['segments'],dur,allowance=0.5)
        save(run/(name+'_raw.json'),raw)
        print('Raw candidates:',len(raw['segments']),'Detector seconds:',round(detector_sec,3),flush=True)
        t0=time.monotonic()
        decisions=gate.verify(str(video),raw['segments'])
        forwarded=select_candidates(raw['segments'],decisions)
        gate_sec=time.monotonic()-t0
        validate_intervals(forwarded,dur,allowance=0.5)
        save(run/(name+'_semantic_decisions.json'),decisions)
        save(run/(name+'_forwarded.json'),forwarded)
        predictions[name]=dict(raw=raw,forwarded=forwarded,gate_status=dict(Counter(d['status'] for d in decisions)),detector_sec=detector_sec,gate_sec=gate_sec,peak_detector_torch_mib=peak)
        print('Forwarded:',len(forwarded),'Gate seconds:',round(gate_sec,3),'Statuses:',predictions[name]['gate_status'],flush=True)

    speeches={}
    for name,video in videos.items():
        print('\n=== SPEECH INFERENCE:',name.upper(),'===',flush=True)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        t0=time.monotonic()
        speech=analyze_speech_tool(str(video),language=LANGS[name],whisper_model_size='small',intelligibility_segment_len=10,presenter_start_sec=0.0)
        torch.cuda.synchronize()
        sec=time.monotonic()-t0
        require(next(get_whisper_model('small').parameters()).device.type=='cuda','Whisper did not use GPU')
        # Persist only timestamps/text and compact segments; delivery scores
        # (especially legacy English-only word-count/filler logic) are not validated here.
        speech={k:speech[k] for k in ('transcription','segments','segments_raw')}
        save(run/(name+'_speech.json'),speech)
        speeches[name]=(speech,sec,torch.cuda.max_memory_allocated()/2**20)
        print('Recognized units:',len(words_from_speech(speech)),'ASR seconds:',round(sec,3),flush=True)

    # Score only after the predictions have been written for both inputs.
    summary={'reference_lock_sha256':LOCK_SHA,'source_commit':SHA,
      'scope':'Two held-out recordings. Same unchanged detector; evaluate raw candidates vs frozen semantic gate. No OCR, semantic slide identity or ASR WER evaluation. Assignment uses same ASR timestamps and candidate midpoint reference label. All recording speech, including possible host introduction. Runtime is component wall time, not full report latency.',
      'hardware':{'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,'opencv':cv2.__version__},
      'detector_settings':DETECTOR_SETTINGS,'recordings':{}}
    for name in LANGS:
        ref=reference_intervals(name);dur=manifest['recordings'][name]['duration_sec']
        p=predictions[name];raw=p['raw'];fwd=p['forwarded']
        speech,asr_sec,asr_mib=speeches[name]
        score={}
        for key,segs in [('raw',raw['segments']),('semantic_gate',fwd)]:
            score[key]=dict(candidates=len(segs),visibility=visibility(ref,segs,dur),
               boundary=boundary_metrics(ref,segs,dur,match),
               assignment=score_alignment(speech,ref,segs,_assign_speech,words_from_speech))
        score['raw_scene_changes']={str(t):match([s['start_time'] for s in ref[1:]],list(raw['transitions']),t) for t in TOLERANCES}
        score['gate_status_counts']=p['gate_status']
        score['duration_sec']=dur
        score['runtime']={'detector_sec_including_load':p['detector_sec'],'semantic_gate_sec_including_worker_startup':p['gate_sec'],'speech_sec':asr_sec,'peak_detector_torch_mib':p['peak_detector_torch_mib'],'peak_asr_torch_mib':asr_mib}
        summary['recordings'][name]=score
        print('\n===',name.upper(),'HELD-OUT SCORES ===')
        for key in ('raw','semantic_gate'):
            s=score[key];v=s['visibility'];b=s['boundary']['subsequent_candidate_starts']['1'];a=s['assignment']
            print(key,json.dumps({'candidate_intervals':s['candidates'],'visibility_precision':v['precision'],'visibility_recall':v['recall'],'visibility_f1':v['f1'],'start_f1_1s':b['f1'],'start_precision_1s':b['precision'],'start_recall_1s':b['recall'],'assignment_precision':a['precision'],'assignment_recall':a['recall'],'assignment_accuracy_including_offscreen':a['accuracy_including_offscreen'],'recognized_word_units':a['recognized_word_units']}),flush=True)
        print('Runtime:',json.dumps(score['runtime']),flush=True)
    save(run/'summary.json',summary)
    print('=== PHASE 0.12D COMPLETE ===')
    print('Evidence:',run)

if __name__=='__main__':main()
