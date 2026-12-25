"""Private one-video worker; preserve exact Phase 0.9C model preprocessing."""
import contextlib,hashlib,json,sys,time
from pathlib import Path
from screen_semantic_gate import validate_config,route_margin,POSITIVE,NEGATIVE,MODEL_ID,REVISION

def main():
    wire=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import cv2
        import torch
        import transformers
        from PIL import Image
        from transformers import AutoModel,AutoProcessor
        cfg_path=Path(sys.argv[1]); cfg=validate_config(json.loads(cfg_path.read_text()))
        req=json.load(sys.stdin)
        assert hashlib.sha256(cfg_path.read_bytes()).hexdigest()==req['config_sha256']
        assert torch.__version__==cfg['model']['torch'] and transformers.__version__==cfg['model']['transformers']
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=5*2**30
        start=time.perf_counter()
        processor=AutoProcessor.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True,trust_remote_code=False,use_fast=True)
        model=AutoModel.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval().to('cuda')
        labels=POSITIVE+NEGATIVE
        prompts=[f'This is a photo of {label}.' for label in labels]
        cap=cv2.VideoCapture(req['video_path']);assert cap.isOpened()
        segments=req['segments'];decisions=[]
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(); inference_start=time.perf_counter()
        try:
            for offset in range(0,len(segments),8):
                group=segments[offset:offset+8];images=[];times=[]
                for seg in group:
                    t=(seg['start_time']+seg['end_time'])/2
                    cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,frame=cap.read()
                    if not ok or frame is None: raise RuntimeError(f'Could not decode {t}s')
                    images.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)));times.append(t)
                inputs=processor(text=prompts,images=images,padding='max_length',max_length=64,return_tensors='pt').to('cuda')
                with torch.inference_mode():logits=model(**inputs).logits_per_image
                assert torch.isfinite(logits).all() and tuple(logits.shape)==(len(group),len(labels))
                for seg,t,values in zip(group,times,logits.cpu().tolist()):
                    p=max(values[:len(POSITIVE)]);n=max(values[len(POSITIVE):]);margin=p-n
                    decisions.append(dict(segment=seg,midpoint_sec=t,positive_max_logit=p,negative_max_logit=n,margin=margin,status=route_margin(margin),scores=dict(zip(labels,values))))
        finally:cap.release()
        torch.cuda.synchronize()
        result=dict(decisions=decisions,elapsed_inference_sec=time.perf_counter()-inference_start,elapsed_model_load_and_inference_sec=time.perf_counter()-start,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
    wire.write(json.dumps(result,allow_nan=False)+'\n');wire.flush()
if __name__=='__main__':main()
