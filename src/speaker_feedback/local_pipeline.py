"""English local slide-and-speech report. No remote coaching or body analysis."""
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

def save(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")

def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def run_local_report(video_path,start,run_dir,speech_stage,slides_cfg,on_focus,log,
                     input_mode="camera_or_mixed",ocr_mode="legacy",region_text=""):
    from .config.offline import read_offline_config
    from .slide_analysis.fixed_region import parse_region
    cfg=read_offline_config()
    if input_mode not in ("camera_or_mixed","slide_only","fixed_region"):
        raise ValueError("Unknown slide input mode")
    if ocr_mode not in ("legacy","experimental_hybrid"):
        raise ValueError("Unknown OCR backend")
    if ocr_mode=="experimental_hybrid" and "modern_ocr_python" not in cfg:
        raise ValueError("Experimental OCR is not configured.")
    region=parse_region(region_text) if input_mode=="fixed_region" else None
    # The launcher sets these before import; refuse implicit remote/model downloads.
    if os.environ.get("HF_HUB_OFFLINE")!="1" or os.environ.get("TRANSFORMERS_OFFLINE")!="1":
        raise RuntimeError("Start PRISM with offline model settings.")
    if Path(os.environ.get("HF_HOME","")).resolve()!=cfg["hf_home"].resolve() or Path(os.environ.get("XDG_CACHE_HOME","")).resolve()!=cfg["whisper_cache"].resolve():
        raise RuntimeError("Start using the configured local model cache paths.")
    import torch
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<12*2**30:
        raise RuntimeError("Offline slide analysis needs a GPU and at least 12 GiB free; wait for other jobs.")
    from .agents.tools.slide_ocr_tool import slide_extraction_tool
    from .slide_analysis.legacy_backend import LegacyOCR
    from .slide_analysis.hybrid_ocr import HybridOCR
    from .slide_analysis.screen_semantic_gate import SiglipScreenVerifier
    from .slide_analysis.fixed_region import fixed_region_candidates
    from .slide_analysis.hybrid_slide_refinement import refine_hybrid_candidates
    from .alignment import _assign_speech
    from .reporting.local_evidence import assemble_records
    from .reporting.offline_pdf import write_evidence_pdf
    from .reporting.coaching_release.adapter import write_coaching
    from .reporting.multimodal_review import analyze_multimodal
    t0=time.perf_counter()
    yield log("Local slide candidates and OCR"),None
    worker_dir=run_dir/"ocr_workers"
    if ocr_mode=="legacy":
        engine=LegacyOCR(str(cfg["legacy_python"]),worker_dir)
        backend_name="Original RapidOCR (fast backend only; no automatic VLM fallback)"
    else:
        engine=HybridOCR(str(cfg["modern_ocr_python"]),str(cfg["models_python"]),
                         cfg["modern_ocr_dir"],cfg["qwen_dir"],worker_dir)
        backend_name="Experimental PP-OCRv6 + selective Qwen3.5"
    gate=None
    if input_mode=="camera_or_mixed":
        gate=SiglipScreenVerifier(str(cfg["models_python"]),cfg["gate_config"],run_dir/"gate_workers")
    t=time.perf_counter()
    with engine as backend:
        if input_mode=="fixed_region":
            ssim=fixed_region_candidates(video_path,region,step=min(.25,slides_cfg["sample_every_sec"]),
                                         threshold=slides_cfg["ssim_thresh"])
            rows=refine_hybrid_candidates(video_path,ssim["segments"],backend,run_dir/"slide_images",
                sample_count=slides_cfg["ocr_sample_count"],top_k=slides_cfg["top_k_ocr_frames"],input_mode="fixed_region")
            extraction=dict(raw_count=len(ssim["segments"]),final_count=len(rows),segments=rows,ssim=ssim,
                            semantically_forwarded_count=len(rows),screen_semantic_decisions=None)
        else:
            extraction=slide_extraction_tool(video_path,str(cfg["detector_weights"]),str(cfg["detector_config"]),
                adaptive=True,sample_every_sec=slides_cfg["sample_every_sec"],
                ssim_thresh=slides_cfg["ssim_thresh"],min_segment_sec=slides_cfg["min_segment_sec"],
                ocr_sample_count=slides_cfg["ocr_sample_count"],top_k_ocr_frames=slides_cfg["top_k_ocr_frames"],
                hybrid_backend=backend,hybrid_output_dir=run_dir/"slide_images",
                hybrid_input_mode=input_mode,hybrid_screen_verifier=gate)
    slide_sec=time.perf_counter()-t
    save(run_dir/"slide_extraction.json",extraction)
    gc.collect();torch.cuda.empty_cache()
    images=[dict(slide_id=s["slide_id"],image_path=s["image_path"]) for s in extraction["segments"] if s.get("image_path")]
    descriptions={}
    yield log(f"Generating independent visual descriptions for {len(images)} candidate images"),None
    t=time.perf_counter()
    if images:
        requests=run_dir/"description_requests.json";output=run_dir/"descriptions_raw.json"
        save(requests,images)
        script=Path(__file__).with_name("reporting")/"local_description_worker.py"
        with (run_dir/"description_worker.log").open("w") as worker_log:
            subprocess.run([str(cfg["models_python"]),"-u",str(script),str(cfg["qwen_dir"]),str(requests),str(output)],
                           stdout=worker_log,stderr=subprocess.STDOUT,check=True,timeout=max(300,180*len(images)))
        descriptions={r["slide_id"]:r for r in json.loads(output.read_text())}
        if len(descriptions)!=len(images): raise RuntimeError("Incomplete visual descriptions")
        for item in images:
            if sha(item["image_path"])!=descriptions[item["slide_id"]]["image_sha256"]:
                raise RuntimeError("Description source-image mismatch")
    desc_sec=time.perf_counter()-t
    yield log("Transcribing speech locally"),None
    t=time.perf_counter();speech=speech_stage();asr_sec=time.perf_counter()-t
    words,rows,outside=assemble_records(speech,extraction,descriptions,_assign_speech)
    outside_count=sum(p["units"] for p in outside)
    if sum(r["assigned_word_units"] for r in rows)+outside_count!=len(words):
        raise RuntimeError("Speech conservation failure")
    title=Path(video_path).stem.replace("_"," ")
    notes={
        "camera_or_mixed":"Automatic candidate localization + experimental semantic screen gate; region accuracy is not guaranteed.",
        "slide_only":"User-declared slide-only video; full-frame OCR, automatic candidate detection, no semantic gate.",
        "fixed_region":"User-selected fixed viewport; scene changes measured inside it; assumes slides are visible throughout. Not automatic localization."
    }
    overview=dict(title=title,duration_sec=extraction["ssim"]["video"]["duration"],
        presenter_start_sec=start,raw_count=extraction["raw_count"],forwarded_count=len(rows),
        recognized_units=len(words),assigned_units=len(words)-outside_count,unassigned_units=outside_count,
        outside_passages=outside,localization_note=notes[input_mode],ocr_backend=backend_name)
    review=analyze_multimodal(rows,extraction,words,start)
    save(run_dir/"multimodal_review.json",review)
    save(run_dir/"report_evidence.json",dict(overview=overview,slides=rows,multimodal_review=review))
    save(run_dir/"speech_words.json",words)
    t=time.perf_counter()
    yield log("Preparing evidence-led rehearsal exercises and diagnostics"),None
    guide,diagnostics,plan,audio_duration=write_coaching(run_dir,video_path,words,start,overview["duration_sec"],review,rows,title,on_focus)
    write_evidence_pdf(run_dir/"technical_report.pdf",rows,overview,multimodal_review=review)
    save(run_dir/"summary.json",dict(scope="English local application; no facial expression, gaze or gesture inference",
        input_mode=input_mode,region_fraction=region,ocr_mode=ocr_mode,
        raw_count=overview["raw_count"],forwarded_count=len(rows),
        recognized_word_units=len(words),assigned=overview["assigned_units"],unassigned=outside_count,
        word_conservation=True,ocr_available=sum(bool(s["ocr_text"]) for s in rows),
        descriptions_generated=sum(s["description_status"]=="generated_unverified" for s in rows),
        video_duration_sec=overview["duration_sec"],
        presenter_start_sec=start,coaching_version=plan["coaching_version"],coaching_items=len(plan["entries"]),
        priority_ids=plan["priority_ids"],audio_duration_sec=audio_duration,
        seconds=dict(slides_including_ocr=slide_sec,description_including_worker=desc_sec,asr=asr_sec,
            pdf=time.perf_counter()-t,total=time.perf_counter()-t0),
        files={f:sha(run_dir/f) for f in ("presentation_feedback_report.pdf","technical_report.pdf","report_evidence.json","multimodal_review.json","coaching_diagnostics.pdf","coaching_evidence.json")}))
    yield log("Local rehearsal guide and slide evidence ready"),str(guide)
