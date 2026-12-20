"""Exact frozen Force policy; only the opening user instruction is appended."""
from __future__ import annotations
import time
from pathlib import Path
from .force_verify_run import ForcePolicy
from .slow_prompt_memory import MemoryBank,TokenCounter,make_injection
from .slow_lora_ttt import write

class PromptMemoryPolicy(ForcePolicy):
    def __init__(self,*args,memory_root,**kwargs):
        super().__init__(*args,**kwargs)
        started=time.perf_counter()
        self.memory_tokens=TokenCounter()
        self.injection=make_injection(self.instruction,MemoryBank(Path(memory_root)/'memory_bank.json'),self.memory_tokens)
        self.instruction=self.injection['user_message']
        write(self.output/'PROMPT_INJECTION.json',self.injection)
        self.memory_prepare_s=time.perf_counter()-started
