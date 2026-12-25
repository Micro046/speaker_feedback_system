"""Image-only description worker; local Qwen checkpoint only."""
from pathlib import Path
import hashlib,json,sys,time

QWEN_REV="851c006e80dd9326f526897522b40fc1e136cc30"
DESCRIPTION_PROMPT=(
    'Describe the visible visual layout and graphic elements of this presentation image in one or two concise sentences. '
    'Mention only directly visible objects, diagram shapes, chart or table structure, background and arrangement. '
    'Do not transcribe the slide text, quote its heading, infer speaker intent, explain the research, identify people, or give advice. '
    'If no informative visual material is discernible, return NO_DESCRIPTION. Return plain text only.'
)
DESC_MAX_TOKENS=128

def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')

def description_worker(model_dir,request_file,output_file):
    """Only receives images and IDs. Cannot access reference text or speech via its input."""
    QWEN_DIR=Path(model_dir)
    import torch
    from PIL import Image
    from transformers import AutoProcessor,AutoModelForImageTextToText
    require(torch.__version__=='2.9.1+cu128','Modern runtime changed')
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'Modern CUDA/BF16 unavailable')
    require(torch.cuda.mem_get_info()[0]>=12*2**30,'At least 12 GiB free CUDA memory required')
    require(QWEN_DIR.name==QWEN_REV and (QWEN_DIR/'config.json').is_file(),'Missing cached Qwen')
    processor=AutoProcessor.from_pretrained(str(QWEN_DIR),local_files_only=True,trust_remote_code=False)
    model=AutoModelForImageTextToText.from_pretrained(str(QWEN_DIR),dtype=torch.bfloat16,
        local_files_only=True,trust_remote_code=False,attn_implementation='sdpa').to('cuda').eval()
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':DESCRIPTION_PROMPT}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    out=[]
    for item in load(request_file):
        t=time.perf_counter()
        with Image.open(item['image_path']) as im:
            inputs=processor(text=[prompt],images=[im.convert('RGB')],padding=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            generated=model.generate(**inputs,max_new_tokens=DESC_MAX_TOKENS,do_sample=False)
        generated=generated[:,inputs['input_ids'].shape[1]:]
        text=processor.batch_decode(generated,skip_special_tokens=True)[0].strip()
        row=dict(slide_id=item['slide_id'],image_sha256=sha(item['image_path']),raw_description=text,
            tokens=int(generated.shape[1]),limit_reached=generated.shape[1]>=DESC_MAX_TOKENS,
            inference_sec=time.perf_counter()-t)
        out.append(row);save(output_file,out)
        print('Visual description',item['slide_id'],'tokens',row['tokens'],'seconds',round(row['inference_sec'],3),flush=True)


if __name__=="__main__":
    description_worker(*sys.argv[1:])
