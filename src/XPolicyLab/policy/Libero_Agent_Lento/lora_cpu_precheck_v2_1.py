"""CPU-only resident precheck using the frozen worker's exact label builder."""
from __future__ import annotations
import argparse,gc,json,os,threading,time,traceback
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from .slow_lora_ttt import negative_divergent_mask,write
from .slow_lora_ttt_v2 import alternatives
from .slow_lora_train_v2 import prepare,MODEL

def inspect_labels(positive,negative):
    mask=negative_divergent_mask(positive,negative);pairs=alternatives(positive,negative)
    return dict(positive_code_tokens=len(positive),negative_code_tokens=len(negative),divergent_neg_tokens=sum(mask),
        shared_neg_tokens=len(mask)-sum(mask),alternative_penalty_pairs=pairs,ready=bool(sum(mask)>0 and pairs))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,required=True)
    a=p.parse_args();root=a.root.resolve();root.mkdir(exist_ok=False,parents=True);started=time.perf_counter()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU precheck must not see a CUDA device')
    import torch
    from transformers import AutoProcessor
    if torch.cuda.device_count()!=0:raise RuntimeError('CPU precheck sees a GPU')
    processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True);lock=threading.Lock();jobs=[0]
    startup=dict(pid=os.getpid(),startup_s=time.perf_counter()-started,GPU_visible_count=0,model_weights_loaded=False)
    write(root/'STARTUP.json',startup)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,status,value):
            data=json.dumps(value).encode();self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            self.send(200,dict(status='ready',jobs=jobs[0],**startup)) if self.path=='/health' else self.send(404,dict(error='unknown route'))
        def do_POST(self):
            if self.path!='/precheck':return self.send(404,dict(error='unknown route'))
            if not lock.acquire(False):return self.send(409,dict(error='CPU precheck busy'))
            out=None;t=time.perf_counter()
            try:
                request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                out=Path(request['output']).resolve();out.mkdir(exist_ok=False,parents=True)
                data,metadata=prepare(Path(request['sample']),processor,out)
                pos=data['positive']['labels'].tolist();neg=data['negative']['labels'].tolist()
                result=inspect_labels(pos,neg)
                result.update(cpu_only=True,GPU_visible_count=0,gradient_steps=0,worker_training_calls=0,
                    exact_frozen_worker_label_builder=True,preparation=metadata,elapsed_s=time.perf_counter()-t)
                write(out/'TOKEN_LABELS.json',dict(positive=pos,negative=neg))
                write(out/'CPU_PRECHECK.json',result);jobs[0]+=1;del data;gc.collect();self.send(200,result)
            except Exception as exc:
                value=dict(error=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),elapsed_s=time.perf_counter()-t)
                if out:write(out/'FAILURE.json',value)
                self.send(500,value)
            finally:lock.release()
    (root/'PID').write_text(str(os.getpid())+'\n')
    print(json.dumps(dict(event='cpu_precheck_ready',**startup)),flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()

if __name__=='__main__':main()
