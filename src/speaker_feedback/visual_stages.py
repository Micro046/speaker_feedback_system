"""Full-mode model adapters. Imported only when visual analysis is requested."""

import os

import torch
from emotiefflib.facial_analysis import EmotiEffLibRecognizer, get_model_list

from speaker_feedback.agents.tools.emotion_tool import emotion_analysis_tool
from speaker_feedback.agents.tools.face_cache_tools import build_face_cache_tool
from speaker_feedback.agents.tools.gaze_tool import gaze_analysis_tool
from speaker_feedback.agents.tools.slide_ocr_tool import slide_extraction_tool
from speaker_feedback.video_analysis.gaze_analysis import GazeHeuristics, MediaPipeGazeDirection
from speaker_feedback.video_analysis.gesture_analysis import (
    GestureHeuristics,
    Gestures,
    gesture_analysis_tool,
)

from .config.runtime import (
    DEFAULT_DETECTRON_CONFIG_PATH,
    DEFAULT_DETECTRON_MODEL_PATH,
    DEFAULT_OCR_MODEL_ID,
    resolve_path,
)


def extract_slides(video_path, slides_cfg):
    # The pinned Mac build of PyTorch predates the public compiler alias.
    if not hasattr(torch.compiler, "is_compiling"):
        from torch._dynamo import is_compiling

        torch.compiler.is_compiling = is_compiling
    ocr_model_id = os.getenv("OCR_MODEL_ID", DEFAULT_OCR_MODEL_ID)
    detectron_model_path = resolve_path("DETECTRON_MODEL_PATH", DEFAULT_DETECTRON_MODEL_PATH)
    detectron_config_path = resolve_path("DETECTRON_CONFIG_PATH", DEFAULT_DETECTRON_CONFIG_PATH)
    return slide_extraction_tool(
        video_path=video_path,
        model_path=detectron_model_path,
        config_path=detectron_config_path,
        adaptive=slides_cfg.get("adaptive", False),
        sample_every_sec=slides_cfg["sample_every_sec"],
        ssim_thresh=slides_cfg["ssim_thresh"],
        min_segment_sec=slides_cfg["min_segment_sec"],
        similarity_threshold=slides_cfg["similarity_threshold"],
        min_word_count_for_slide=slides_cfg["min_word_count_for_slide"],
        ocr_sample_count=slides_cfg["ocr_sample_count"],
        top_k_ocr_frames=slides_cfg["top_k_ocr_frames"],
        sharpness_weight=slides_cfg["sharpness_weight"],
        ocr_model_id=ocr_model_id,
    )


def analyze_delivery(video_path, presenter_start_sec, slide_result, thresholds, log):
    """Yield progress and return the three delivery measurements."""
    face_cache_cfg = thresholds["face_cache"]
    gaze_cfg = thresholds["gaze"]
    emotion_cfg = thresholds["emotion"]
    gesture_cfg = thresholds["gesture"]

    logs_text = log("Step 3/7: Face cache")
    yield logs_text, None
    visual_segments = [
        {**segment, "start_time": max(float(segment["start_time"]), presenter_start_sec)}
        for segment in slide_result.get("segments", [])
        if float(segment["end_time"]) > presenter_start_sec
    ]
    face_cache_out = build_face_cache_tool(
        video_path=video_path,
        segments=visual_segments,
        per_slide_frames=face_cache_cfg["per_slide_frames"],
        batch_size=face_cache_cfg["face_batch_size"],
    )

    idx_to_slide = {
        int(s.get("slide_id")): {
            "slide_content": s.get("ocr_text", ""),
            "start_time": s.get("start_time"),
            "end_time": s.get("end_time"),
        }
        for s in visual_segments
    }

    logs_text = log("Step 4/7: Gaze analysis")
    yield logs_text, None
    gaze_heuristics = GazeHeuristics(
        pitch_down_thresh=gaze_cfg["pitch_down_thresh"],
        yaw_side_thresh=gaze_cfg["yaw_side_thresh"],
        pitch_center_thresh=gaze_cfg["pitch_center_thresh"],
        pitch_offset=gaze_cfg.get("pitch_offset", 0.0),
        yaw_center_thresh=gaze_cfg["yaw_center_thresh"],
    )
    gaze_estimator = MediaPipeGazeDirection(heuristics=gaze_heuristics)
    gaze_result = gaze_analysis_tool(
        video_path=video_path,
        slide_frame_mapping=face_cache_out.get("slide_frame_mapping", {}),
        face_crops_cache=face_cache_out.get("face_crops_cache", {}),
        gaze_estimator=gaze_estimator,
        idx_to_slide=idx_to_slide,
        frames_per_slide_max=gaze_cfg["frames_per_slide_max"],
        min_face_conf=gaze_cfg["min_face_conf"],
        min_gaze_conf=gaze_cfg["min_gaze_conf"],
        min_valid_frames_per_slide=gaze_cfg["min_valid_frames_per_slide"],
        min_coverage_ratio=gaze_cfg["min_coverage_ratio"],
        min_overall_valid_ratio=gaze_cfg["min_overall_valid_ratio"],
        expand_scale=gaze_cfg["expand_scale"],
        min_face_size=gaze_cfg["min_face_size"],
    )
    gaze_estimator.close()

    logs_text = log("Step 4/7: Emotion analysis")
    yield logs_text, None
    emotion_device = "cuda" if torch.cuda.is_available() else "cpu"
    emotion_model_name = get_model_list()[0]
    fer = EmotiEffLibRecognizer(engine="onnx", model_name=emotion_model_name, device=emotion_device)
    emotion_result = emotion_analysis_tool(
        video_path=video_path,
        slide_frame_mapping=face_cache_out.get("slide_frame_mapping", {}),
        face_crops_cache=face_cache_out.get("face_crops_cache", {}),
        fer=fer,
        idx_to_slide=idx_to_slide,
        frames_per_slide_max=emotion_cfg["frames_per_slide_max"],
        min_face_conf=emotion_cfg["min_face_conf"],
        min_valid_frames_per_slide=emotion_cfg["min_valid_frames_per_slide"],
        expand_scale=emotion_cfg["expand_scale"],
        min_face_size=emotion_cfg["min_face_size"],
        batch_size=emotion_cfg["batch_size"],
    )
    del fer

    logs_text = log("Step 4/7: Gesture analysis")
    yield logs_text, None
    gesture_heuristics = GestureHeuristics(
        hand_to_face_ratio=gesture_cfg["hand_to_face_ratio"],
        arms_crossed_wrist_ratio=gesture_cfg["arms_crossed_wrist_ratio"],
        arms_crossed_chest_y_ratio=gesture_cfg["arms_crossed_chest_y_ratio"],
        open_palms_ratio=gesture_cfg["open_palms_ratio"],
    )
    gesture_detector = Gestures(
        model_path=gesture_cfg["model_path"],
        conf=gesture_cfg["conf"],
        kp_conf=gesture_cfg["kp_conf"],
        heuristics=gesture_heuristics,
    )
    gesture_result = gesture_analysis_tool(
        video_path=video_path,
        slide_frame_mapping=face_cache_out.get("slide_frame_mapping", {}),
        gesture_detector=gesture_detector,
        idx_to_slide=idx_to_slide,
        frames_per_slide_max=gesture_cfg["frames_per_slide_max"],
        resize_w=gesture_cfg["resize_w"],
        max_total_frames=gesture_cfg["max_total_frames"],
        min_event_frames=gesture_cfg["min_event_frames"],
        min_pose_coverage_ratio=gesture_cfg["min_pose_coverage_ratio"],
        top_evidence_frames=gesture_cfg["top_evidence_frames"],
    )

    return gaze_result, emotion_result, gesture_result
