"""Append memory at the actual Planner user_text submission boundary."""
from __future__ import annotations
import hashlib,json,time
from .prompt_memory_policy import PromptMemoryPolicy
from .slow_lora_ttt import write
from . import policy as shared_policy

def memory_backend(base,block,output):
    class MemoryBackend(base):
        def submit_turn(self,**kwargs):
            original=kwargs['user_text']
            if block and block in original:raise ValueError('Refuse a duplicate memory injection before sending an LLM request')
            actual=original+block
            if block and actual.count(block)!=1:raise ValueError('Actual backend user_text lacks one exact memory block')
            kwargs['user_text']=actual
            row=dict(turn=kwargs['turn'],memory_block=block,memory_occurrences=actual.count(block) if block else 0,
                before_sha256=hashlib.sha256(original.encode()).hexdigest(),after_sha256=hashlib.sha256(actual.encode()).hexdigest(),
                system_sha256=hashlib.sha256(kwargs['system_prompt'].encode()).hexdigest(),
                user_text_before=original,user_text_after=actual,images=len(kwargs['images']),route='ApiStatelessBackend.submit_turn.user_text')
            with (output/'BACKEND_MEMORY_INJECTIONS.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            return super().submit_turn(**kwargs)
    return MemoryBackend

class PromptMemoryPolicyFixed(PromptMemoryPolicy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);started=time.perf_counter()
        self.instruction=self.injection['original_instruction']
        self.injection['injection_route']='Actual ApiStatelessBackend.submit_turn.user_text, after full-feedback assembly'
        write(self.output/'PROMPT_INJECTION.json',self.injection)
        self.memory_prepare_s+=time.perf_counter()-started

    def solve(self):
        original=shared_policy.MeasuredBackend
        shared_policy.MeasuredBackend=memory_backend(original,self.injection['memory_block'],self.output)
        try:return super().solve()
        finally:shared_policy.MeasuredBackend=original
