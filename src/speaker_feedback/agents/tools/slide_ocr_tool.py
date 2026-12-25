from speaker_feedback.slide_analysis.slide_transition_ssim import (
    detect_transitions_and_segments,
    build_predictor,
)
import gc
import torch

from typing import Any, Dict


def detect_and_ocr_slides(
    video_path: str,
    model_path_detectron: str,
    config_path_detectron: str,
    ocr_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    sample_every_sec: float = 1.0,
    ocr_sample_count: int = 3,
    top_k_ocr_frames: int = 2,
    sharpness_weight: float = 0.15,
) -> Dict[str, Any]:
    from speaker_feedback.slide_analysis.slide_refine_ocr import SlideOCRRefiner, OCRRefineConfig

    print("--- Step 1: Running Visual Analysis (SSIM) ---")
    ssim_results = detect_transitions_and_segments(
        video_path=video_path,
        model_path=model_path_detectron,
        config_path=config_path_detectron,
        sample_every_sec=sample_every_sec,
        ssim_thresh=0.85,
        min_segment_sec=10.0,
    )

    raw_segments = ssim_results["segments"]
    print(f"SSIM detected {len(raw_segments)} candidate segments.")

    print("--- Step 2: Running Semantic Analysis (OCR) ---")
    predictor = build_predictor(model_path_detectron, config_path_detectron, score_thresh=0.95)

    cfg = OCRRefineConfig(
        ocr_model_id=ocr_model_id,
        ocr_sample_count=ocr_sample_count,
        top_k_ocr_frames=top_k_ocr_frames,
        sharpness_weight=sharpness_weight,
    )
    refiner = SlideOCRRefiner(predictor=predictor, config=cfg)

    final_segments = refiner.refine_segments(video_path, raw_segments)
    refiner.unload()

    print(f"Refinement complete. Merged into {len(final_segments)} final slides.")

    return {
        "video_path": video_path,
        "raw_count": len(raw_segments),
        "final_count": len(final_segments),
        "raw_ssim_count": len(raw_segments),
        "final_slide_count": len(final_segments),
        "segments": final_segments,
        "full_text_content": "\n".join(
            [f"[Slide {s['slide_id']}]: {s['ocr_text']}" for s in final_segments]
        ),
    }


def slide_extraction_tool(
    video_path: str,
    model_path: str,
    config_path: str,
    *,
    sample_every_sec: float = 1.0,
    ssim_thresh: float = 0.82,
    min_segment_sec: float = 2.0,
    similarity_threshold: float = 0.78,
    min_word_count_for_slide: int = 15,
    ocr_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    ocr_sample_count: int = 3,
    top_k_ocr_frames: int = 2,
    sharpness_weight: float = 0.15,
    adaptive: bool = False,
    hybrid_backend=None,
    hybrid_output_dir=None,
    hybrid_input_mode="camera_or_mixed",
    hybrid_screen_verifier=None,
):
    if hybrid_screen_verifier is not None and hybrid_backend is None:
        raise ValueError("Semantic screen verification requires hybrid mode")
    if hybrid_input_mode not in ("camera_or_mixed", "slide_only"):
        raise ValueError("Unknown hybrid input mode")
    if hybrid_input_mode != "camera_or_mixed" and hybrid_backend is None:
        raise ValueError("Slide-only mode requires the hybrid backend")
    if hybrid_backend is not None and (not adaptive or hybrid_output_dir is None):
        raise ValueError("Hybrid mode requires adaptive candidates and a run output directory")
    predictor = build_predictor(model_path, config_path, score_thresh=0.95)
    ssim_res = detect_transitions_and_segments(
        video_path=video_path,
        model_path=model_path,
        config_path=config_path,
        sample_every_sec=sample_every_sec,
        ssim_thresh=ssim_thresh,
        min_segment_sec=min_segment_sec,
        predictor=predictor,
        adaptive=adaptive,
    )

    raw_segments = ssim_res["segments"]

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if hybrid_backend is not None:
        from speaker_feedback.slide_analysis.hybrid_slide_refinement import refine_hybrid_candidates

        # The caller owns the persistent worker lifecycle. No old VLM is loaded.
        # Detector candidates are preserved; visibility/identity verification
        # and rich descriptions remain separate stages.
        try:
            decisions = None
            forwarded = raw_segments
            if hybrid_screen_verifier is not None:
                from speaker_feedback.slide_analysis.screen_semantic_gate import select_candidates
                decisions = hybrid_screen_verifier.verify(video_path, raw_segments)
                forwarded = select_candidates(raw_segments, decisions)
            final_segments = refine_hybrid_candidates(
                video_path, forwarded, hybrid_backend, hybrid_output_dir,
                sample_count=ocr_sample_count, top_k=top_k_ocr_frames,
                input_mode=hybrid_input_mode,
            )
        finally:
            del predictor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {
            "raw_count": len(raw_segments),
            "final_count": len(final_segments),
            "semantically_forwarded_count": len(forwarded),
            "screen_semantic_decisions": decisions,
            "segments": final_segments,
            "ssim": ssim_res,
            "params": {
                "adaptive": True,
                "sample_every_sec": sample_every_sec,
                "ssim_thresh": ssim_thresh,
                "requested_min_segment_sec": min_segment_sec,
                "ocr_backend": getattr(hybrid_backend,"name","ppocrv6-plus-selective-qwen3.5"),
                "ocr_sample_count": ocr_sample_count,
                "top_k_ocr_frames": top_k_ocr_frames,
                "hybrid_input_mode": hybrid_input_mode,
                "identity_merge": False,
                "rich_description": False,
                "screen_semantic_gate": hybrid_screen_verifier is not None,
            },
        }

    from speaker_feedback.slide_analysis.slide_refine_ocr import SlideOCRRefiner, OCRRefineConfig

    refine_cfg = OCRRefineConfig(
        adaptive=adaptive,
        ocr_model_id=ocr_model_id,
        similarity_threshold=similarity_threshold,
        min_word_count_for_slide=min_word_count_for_slide,
        ocr_sample_count=ocr_sample_count,
        top_k_ocr_frames=top_k_ocr_frames,
        sharpness_weight=sharpness_weight,
    )
    refiner = SlideOCRRefiner(predictor=predictor, config=refine_cfg)

    try:
        final_segments = refiner.refine_segments(video_path, raw_segments)
        if adaptive:
            from speaker_feedback.slide_analysis.stability import (
                remove_branding_bookends,
                filter_repeated_backdrop,
            )

            final_segments = remove_branding_bookends(final_segments, ssim_res["video"]["duration"])
            final_segments = filter_repeated_backdrop(final_segments)
    finally:
        refiner.unload()
        del refiner
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "raw_count": len(raw_segments),
        "final_count": len(final_segments),
        "segments": final_segments,
        "ssim": ssim_res,
        "params": {
            "sample_every_sec": sample_every_sec,
            "ssim_thresh": ssim_thresh,
            "min_segment_sec": min_segment_sec,
            "similarity_threshold": similarity_threshold,
            "min_word_count_for_slide": min_word_count_for_slide,
            "ocr_model_id": ocr_model_id,
            "ocr_sample_count": ocr_sample_count,
            "top_k_ocr_frames": top_k_ocr_frames,
            "sharpness_weight": sharpness_weight,
        },
    }
