"""Runtime call lineage capture for Lento tool execution; no AST path guessing."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
import json, threading
from pathlib import Path
import numpy as np


def _safe(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, (np.integer, np.floating)): return value.item()
    if isinstance(value, dict): return {str(k): _safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [_safe(v) for v in value]
    if value is None or isinstance(value,(str,int,float,bool)): return value
    return repr(value)

@dataclass
class Invocation:
    cell: int | None
    call: int | None

class RuntimeLineageRecorder:
    TOOLS=frozenset(('ground','move_pose','move_delta','set_gripper'))
    def __init__(self, path=None):
        self.path=Path(path) if path else None; self.records=[]; self._local=threading.local(); self._ids={}; self._refs=[]; self._next=1
        if self.path: self.path.parent.mkdir(parents=True,exist_ok=True)
    @contextmanager
    def invocation(self, cell=None, call=None):
        old=getattr(self._local,'where',None);self._local.where=Invocation(cell,call)
        try: yield
        finally:self._local.where=old
    def _ref(self, value):
        if isinstance(value,dict):
            xyz=next((value[k] for k in ('world_xyz','xyz','position') if value.get(k) is not None),None)
            if isinstance(xyz,(list,tuple,np.ndarray)) and len(xyz)>=3:
                key=id(value)
                if key not in self._ids:self._refs.append(value);self._ids[key]=f'pose-{self._next}';self._next+=1
                return dict(object_id=self._ids[key],xyz_m=_safe(list(xyz[:3])))
        return None
    def record(self,name,args,result):
        if name not in self.TOOLS:return
        where=getattr(self._local,'where',None) or Invocation(None,None);raw=result.data if hasattr(result,'data') else result
        raw=raw if isinstance(raw,dict) else {'value':raw};a=_safe(args)
        payload=raw;inner=payload.get('result',payload)
        grounding=inner.get('grounding') if isinstance(inner,dict) else None
        if name=='ground' and not grounding and isinstance(inner,dict):grounding=inner
        pos=payload.get('state',{}).get('robot',{}).get('eef_position_world_m') if isinstance(payload.get('state'),dict) else None
        query=(a.get('target',{}).get('query') if isinstance(a.get('target'),dict) else None) or (a.get('query') if isinstance(a,dict) else None)
        target=args.get('target') if isinstance(args,dict) else None
        rec=dict(sequence=len(self.records)+1,tool=name,cell=where.cell,call=where.call,arguments=a,query=query or (grounding or {}).get('query'),
                 result_pose=self._ref(grounding) or self._ref({'xyz':pos}) if pos is not None else self._ref(grounding),
                 input_pose=self._ref(target),
                 observation_id=(grounding or {}).get('observation_id'),event=payload.get('physical',{}).get('event_type') if isinstance(payload.get('physical'),dict) else payload.get('event_type'))
        self.records.append(rec)
        if self.path:
            with self.path.open('a',encoding='utf-8') as f:f.write(json.dumps(rec,ensure_ascii=False,default=_safe)+'\n')
    def wrap_toolkit(self,toolkit,context_provider=lambda:(None,None)):
        original=toolkit.execute_tool
        def execute(name,arguments):
            cell,call=context_provider()
            with self.invocation(cell,call):
                result=original(name,arguments)
                self.record(name,arguments,result)
            return result
        toolkit.execute_tool=execute
        return original

def replay_calls(path):
    """Replay only completed real tool-call receipts, preserving logged order."""
    rows=[]
    for ordinal,line in enumerate(Path(path).read_text().splitlines(),1):
        raw=json.loads(line);name=raw.get('tool')
        if name not in RuntimeLineageRecorder.TOOLS: continue
        args=raw.get('arguments') or {};result=raw.get('result') or {}
        # calls.jsonl is written by the actual executor after the call returns.
        wrapped=RuntimeLineageRecorder()
        with wrapped.invocation(raw.get('cell'),raw.get('call')): wrapped.record(name,args,result)
        rec=wrapped.records[0];rec['sequence']=ordinal;rows.append(rec)
    return rows
