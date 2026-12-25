"""User-specified stable screen-share viewport, not automatic spatial detection."""
import math

def parse_region(value):
    """Parse left, top, right, bottom as percentages of original frame."""
    try:
        x1,y1,x2,y2=(float(v.strip()) for v in str(value).split(","))
    except (ValueError,TypeError):
        raise ValueError("Enter four percentages: left, top, right, bottom (e.g. 10, 5, 75, 90)") from None
    if not all(math.isfinite(x) for x in (x1,y1,x2,y2)) or not (0<=x1<x2<=100 and 0<=y1<y2<=100):
        raise ValueError("Region must have positive size inside 0–100 percent.")
    return (x1/100,y1/100,x2/100,y2/100)

def pixel_box(region,width,height):
    x1,y1,x2,y2=region
    rect=[math.floor(x1*width),math.floor(y1*height),math.ceil(x2*width),math.ceil(y2*height)]
    if not (0<=rect[0]<rect[2]<=width and 0<=rect[1]<rect[3]<=height):
        raise ValueError("Region outside frame")
    return rect

def fixed_region_candidates(video, region, step=.25, threshold=.90):
    """Apply the existing scene-change probe to only the selected viewport.

    Assumes the selected viewport contains slide material throughout the video.
    Does not detect slide absence or adjust for camera/layout changes.
    """
    import cv2
    from .stability import thumbnail,confirmed_cuts
    from pathlib import Path
    cap=cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened(): raise ValueError("Unreadable video")
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps<=0 or min(count,w,h)<=0 or step<=0:
            raise ValueError("Invalid video metadata")
        bbox=pixel_box(region,w,h)
        x1,y1,x2,y2=bbox
        duration=count/fps
        def frames():
            sampled=idx=0
            while cap.grab():
                if idx>=round(sampled*step*fps):
                    ok,frame=cap.retrieve()
                    if not ok: raise RuntimeError(f"Cannot decode frame {idx}")
                    yield thumbnail(frame[y1:y2,x1:x2])
                    sampled+=1
                idx+=1
        cuts=[i*step for i in confirmed_cuts(frames(),threshold) if i*step<duration]
    finally:
        cap.release()
    edges=[0.,*cuts,duration]
    segments=[dict(slide_id=i+1,start_time=a,end_time=b,bbox_xyxy=bbox,
                   localization_source="user_selected_fixed_region")
              for i,(a,b) in enumerate(zip(edges,edges[1:])) if b>a]
    return dict(video=dict(path=str(Path(video).resolve()),fps=fps,duration=duration),
                samples=[],transitions=cuts,segments=segments,
                params=dict(adaptive=True,probe_sec=step,ssim_thresh=threshold,
                    localization_source="user_selected_fixed_region",region_fraction=list(region)))
