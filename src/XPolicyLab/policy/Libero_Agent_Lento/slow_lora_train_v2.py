"""Resident NF4 updater. No simulator imports or physical ground-truth input."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import gc
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import threading
import time
import traceback
from .slow_lora_ttt import negative_divergent_mask,write,assert_no_gt
from .slow_lora_ttt_v2 import ConfigV2,alternatives,migration_v2
MODEL=os.environ.get('V432_LENTO_MODEL')


def prepare(sample,processor,output):
    import torch
    from XPolicyLab.utils.process_data import decode_image_bit
    record=json.loads(Path(sample).read_text());assert_no_gt(record)
    for message in record['messages']:
        if not isinstance(message['content'],list):continue
        for item in message['content']:
            if item['type']=='image':
                item['image']=decode_image_bit(Path(item.pop('image_path')).read_bytes())
    targets={}
    for name in ('positive','negative'):
        code=record[name+'_code']
        assistant=dict(role='assistant',content='',tool_calls=[dict(type='function',function=dict(name='python',arguments={'code':code}))])
        full=record['messages']+[assistant]
        rendered=processor.apply_chat_template(full,tools=record['tools'],enable_thinking=False,tokenize=False,add_generation_prompt=False)
        inputs=processor.apply_chat_template(full,tools=record['tools'],enable_thinking=False,tokenize=True,
            add_generation_prompt=False,return_tensors='pt',return_dict=True)
        tail=rendered[rendered.rfind('<|im_start|>assistant'):]
        tokenized=processor.tokenizer(tail,add_special_tokens=False,return_offsets_mapping=True)
        tail_ids=torch.tensor(tokenized['input_ids'],dtype=torch.long)
        if not torch.equal(inputs['input_ids'][0,-len(tail_ids):],tail_ids):raise ValueError('Assistant token alignment failed')
        begin=tail.index('<parameter=code>\n')+len('<parameter=code>\n');end=tail.index('\n</parameter>',begin)
        if tail[begin:end]!=code:raise ValueError('Real code changed during rendering')
        mask=torch.zeros_like(inputs['input_ids'][0],dtype=torch.bool);offset=len(mask)-len(tail_ids)
        for i,(lo,hi) in enumerate(tokenized['offset_mapping']):
            if hi>begin and lo<end:mask[offset+i]=True
        positions=torch.where(mask)[0]
        if not len(positions) or (positions==0).any():raise ValueError('Invalid code-only label positions')
        targets[name]=dict(inputs=dict(inputs),positions=positions-1,labels=inputs['input_ids'][0,positions])
    metadata=dict(source_sample=str(sample),full_real_multimodal_context=True,truncation=False,
        alignment=record['context_alignment'],sequence_tokens={k:int(v['inputs']['input_ids'].shape[1]) for k,v in targets.items()},
        code_tokens={k:len(v['labels']) for k,v in targets.items()},enable_thinking=False,gt_reads=False,
        loss_mask='Assistant Python code only; all prompt/image/wrapper tokens masked')
    write(output/'sample_preparation.json',metadata)
    return targets,metadata


class ResidentWorker:
    def __init__(self,root):
        self.root=root;self.started=time.perf_counter();self.lock=threading.Lock();self.status='loading'
        self.selected=None;self.jobs=0;self.stop=threading.Event();self.job_peak=0;self.error=None
        import torch
        import pynvml
        import bitsandbytes as bnb
        from transformers import AutoProcessor,AutoModelForImageTextToText,BitsAndBytesConfig
        from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,get_peft_model_state_dict,set_peft_model_state_dict
        self.torch=torch;self.bnb=bnb;self.get_state=get_peft_model_state_dict;self.set_state=set_peft_model_state_dict
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=os.environ['V432_WORKER_GPU'] or torch.cuda.device_count()!=1:raise RuntimeError('Worker must see one assigned GPU only')
        pynvml.nvmlInit();self.nvml=pynvml;self.gpu=pynvml.nvmlDeviceGetHandleByIndex(int(os.environ['V432_WORKER_GPU']))
        self.baseline=self.used();self.peak=self.baseline
        if self.baseline>36*1024**3:raise RuntimeError('Unexpected GPU-1 baseline; refusing allocation')
        torch.cuda.set_per_process_memory_fraction(.48,0)
        def monitor():
            with (root/'gpu1_memory.jsonl').open('x') as f:
                while not self.stop.is_set():
                    used=self.used();self.peak=max(self.peak,used);self.job_peak=max(self.job_peak,used)
                    f.write(json.dumps(dict(wall=time.time(),used_bytes=used,status=self.status))+'\n');f.flush()
                    if used>=74.5*1024**3:
                        self.event('memory_guard_stop',used_bytes=used);os.kill(os.getpid(),signal.SIGTERM)
                    self.stop.wait(.1)
        self.monitor=threading.Thread(target=monitor,daemon=True);self.monitor.start()
        torch.manual_seed(7);torch.cuda.manual_seed_all(7)
        t=time.perf_counter();self.processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
        self.processor_load_s=time.perf_counter()-t;t=time.perf_counter()
        base=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True),
            device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa')
        base.config.use_cache=False;base.config.text_config.use_cache=False
        base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,activation_checkpointing_kwargs={'use_reentrant':False})
        base.get_input_embeddings().to(dtype=torch.bfloat16);base.get_output_embeddings().to(dtype=torch.bfloat16)
        self.model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],
            lora_dropout=0.,bias='none',task_type='CAUSAL_LM'))
        self.named=[(n,v) for n,v in self.model.named_parameters() if v.requires_grad]
        if not self.named or any('lora_' not in n for n,v in self.named):raise RuntimeError('Base became trainable')
        if not all(layer.gradient_checkpointing for layer in base.model.language_model.layers):raise RuntimeError('Checkpointing disabled')
        self.pristine={n:v.detach().cpu().clone() for n,v in self.get_state(self.model).items()}
        self.model_load_s=time.perf_counter()-t;self.model.eval();torch.cuda.empty_cache()
        self.startup_s=time.perf_counter()-self.started;self.status='idle'
        write(root/'STARTUP_REPORT.json',self.health())
        self.event('ready',**self.health())

    def used(self):return self.nvml.nvmlDeviceGetMemoryInfo(self.gpu).used
    def event(self,event,**values):
        row=dict(wall=time.time(),event=event,**values)
        with (self.root/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    def health(self):
        t=self.torch
        return dict(status=self.status,pid=os.getpid(),jobs=self.jobs,selected_adapter=self.selected,
            global_gpu1_used_bytes=self.used(),global_gpu1_peak_bytes=self.peak,baseline_bytes=self.baseline,
            allocated_bytes=t.cuda.memory_allocated(),reserved_bytes=t.cuda.memory_reserved(),
            startup_s=getattr(self,'startup_s',None),processor_load_s=getattr(self,'processor_load_s',None),
            model_load_s=getattr(self,'model_load_s',None),base_load_count=1,last_error=self.error,
            trainable_parameters=sum(v.numel() for n,v in getattr(self,'named',[])),
            versions={n:importlib.metadata.version(n) for n in ('torch','transformers','peft','bitsandbytes')})
    def select(self,path):
        from safetensors.torch import load_file
        state=self.pristine if path is None else load_file(str(Path(path)/'adapter_model.safetensors'),device='cpu')
        expected=set(self.pristine)
        if set(state)!=expected:raise ValueError('Adapter parameter names differ from the registered q/v LoRA')
        self.set_state(self.model,state,adapter_name='default')
        self.selected=path
        for n,v in self.named:v.grad=None
        self.model.eval();self.torch.cuda.synchronize();self.torch.cuda.empty_cache()
        return dict(selected_adapter=path,pristine=path is None,health=self.health())

    def train(self,request):
        started=time.perf_counter();output=Path(request['output']).resolve();output.mkdir(exist_ok=False,parents=True)
        allowed={k:v for k,v in request['config'].items() if k in ConfigV2.__dataclass_fields__}
        config=ConfigV2(**allowed).validate(gate=request.get('gate',False) or request['config'].get('gate_tuned_exception',False))
        previous=request.get('previous_adapter');self.status='training';self.job_peak=self.used();self.jobs+=1
        torch=self.torch;data={};optimizer=None;report={}
        def emit(kind,**values):
            row=dict(wall=time.time(),event=kind,**values)
            with (output/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            self.event(kind,job=str(output),**values)
        try:
            t=time.perf_counter();self.select(previous);self.status='training'
            initial={n:v.detach().cpu().clone() for n,v in self.named}
            select_s=time.perf_counter()-t;t=time.perf_counter()
            prepared,metadata=prepare(request['sample'],self.processor,output)
            pos=prepared['positive']['labels'].tolist();neg=prepared['negative']['labels'].tolist()
            negative_mask=torch.tensor(negative_divergent_mask(pos,neg),dtype=torch.bool,device='cuda')
            alternative_pairs=alternatives(pos,neg)
            if not negative_mask.any() or not alternative_pairs:raise ValueError('No differing negative code tokens')
            alternative_positions=torch.tensor([i for i,j in alternative_pairs],dtype=torch.long,device='cuda')
            alternative_labels=torch.tensor([j for i,j in alternative_pairs],dtype=torch.long,device='cuda')
            for name,row in prepared.items():
                data[name]=dict(inputs={k:v.to('cuda') if torch.is_tensor(v) else v for k,v in row['inputs'].items()},
                    positions=row['positions'].to('cuda'),labels=row['labels'].to('cuda'))
            del prepared
            preparation_s=time.perf_counter()-t;torch.cuda.empty_cache()
            def values(name,grad=False):
                row=data[name]
                with (torch.autograd.graph.save_on_cpu(pin_memory=True) if grad else nullcontext()),torch.autocast('cuda',dtype=torch.bfloat16):
                    result=self.model(**row['inputs'],use_cache=False,logits_to_keep=row['positions'])
                    logp=result.logits[0].float().log_softmax(-1)
                    actual=logp.gather(-1,row['labels'][:,None]).squeeze(-1)
                    alt=logp[alternative_positions,alternative_labels] if grad else None
                return actual,alt
            def score():
                self.model.eval()
                with torch.no_grad():
                    p,_=values('positive');n,_=values('negative')
                    result=dict(positive_sum_logp=float(p.sum()),positive_mean_logp=float(p.mean()),
                        negative_sum_logp=float(n.sum()),negative_mean_logp=float(n.mean()),
                        negative_divergent_mean_logp=float(n[negative_mask].mean()),
                        positive_tokens=p.numel(),negative_tokens=n.numel(),unlikelihood_tokens=int(negative_mask.sum()))
                    result['normalized_logp_margin']=result['positive_mean_logp']-result['negative_mean_logp']
                return result
            t=time.perf_counter();before=score();before_score_s=time.perf_counter()-t;emit('before_logprob',**before)
            optimizer=self.bnb.optim.PagedAdamW8bit([v for n,v in self.named],lr=config.learning_rate)
            self.model.train();steps=[];t=time.perf_counter()
            for index in range(config.steps):
                ts=time.perf_counter();optimizer.zero_grad(set_to_none=True)
                positive,alternative=values('positive',True)
                sft=-positive.mean();ul=-torch.log1p(-alternative.exp().clamp(max=1.-1e-6)).mean()
                loss=sft+config.unlikelihood_coefficient*ul
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_([v for n,v in self.named],config.gradient_clip)
                if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
                optimizer.step();torch.cuda.synchronize()
                row=dict(step=index+1,sft_loss=float(sft.detach()),unlikelihood_loss=float(ul.detach()),
                    combined_loss=float(loss.detach()),gradient_norm=float(norm),elapsed_s=time.perf_counter()-ts)
                steps.append(row);emit('optimizer_step',**row)
                del positive,alternative,sft,ul,loss
            gradient_s=time.perf_counter()-t
            t=time.perf_counter();after=score();after_score_s=time.perf_counter()-t;emit('after_logprob',**after)
            delta=sum(float((v.detach().cpu()-initial[n]).square().sum()) for n,v in self.named)**.5
            if not delta>0:raise RuntimeError('No adapter weight change')
            t=time.perf_counter();adapter=output/'adapter';self.model.save_pretrained(adapter,safe_serialization=True)
            save_s=time.perf_counter()-t
            report=dict(completed=True,status='completed',config=asdict(config),steps=config.steps,adapter=str(adapter),
                previous_adapter=previous,before=before,after=after,migration_passed=migration_v2(before,after),
                positive_logp_delta=after['positive_mean_logp']-before['positive_mean_logp'],
                negative_logp_delta=after['negative_mean_logp']-before['negative_mean_logp'],
                negative_divergent_logp_delta=after['negative_divergent_mean_logp']-before['negative_divergent_mean_logp'],
                normalized_margin_delta=after['normalized_logp_margin']-before['normalized_logp_margin'],
                adapter_delta_l2=delta,steps_detail=steps,select_s=select_s,preparation_s=preparation_s,
                before_score_s=before_score_s,gradient_s=gradient_s,after_score_s=after_score_s,save_s=save_s,
                gpu1_peak_used_bytes=self.job_peak,activation_offload_to_cpu=True,quantization='4-bit NF4 double quant, BF16 compute',
                negative_penalty_scope='Non-shared negative code tokens mapped to positive-prefix positions; no common-token penalty',
                admission_scoring='Exact positive AND negative teacher-forced full contexts, not the training surrogate',
                alternative_token_pairs=alternative_pairs,sample_preparation=metadata,gt_reads=False)
        except Exception as exc:
            self.error=dict(type=type(exc).__name__,message=str(exc))
            report=dict(completed=False,status='failed',error=self.error,traceback=traceback.format_exc(),gpu1_peak_used_bytes=self.job_peak)
            write(output/'FAILURE.json',report)
        finally:
            t=time.perf_counter()
            for n,v in self.named:v.grad=None
            data.clear();optimizer=None;gc.collect();self.select(previous)
            self.status='idle';report['cleanup_and_restore_s']=time.perf_counter()-t
            report['resident_update_s']=time.perf_counter()-started
            report['gpu1_peak_used_bytes']=max(report.get('gpu1_peak_used_bytes',0),self.job_peak)
            report['worker_after']=self.health();write(output/'TRAIN_REPORT.json',report)
            emit('job_finished',completed=report.get('completed'),elapsed_s=report['resident_update_s'],
                migration_passed=report.get('migration_passed'),gpu1_peak_used_bytes=report['gpu1_peak_used_bytes'])
        return report


