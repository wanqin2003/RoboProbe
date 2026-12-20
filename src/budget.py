"""Only the local servo loop bound may change. Never replay a primitive."""
import inspect, types, json
from functools import wraps
from pathlib import Path
from material_bridge import MaterialBridge,placing
from robots.libero.lento import motion,surface

def expanded(n,remaining):
    return min(3*n,1000,remaining)

class Budget:
    def __init__(self,bridge,n):
        self.b=bridge
        self.start=bridge.facade.steps.count
        self.frame=len(bridge.scope)
        self.n=n
        self.remaining=bridge.facade.args.max_steps-self.start
        self.enlarged=expanded(n,self.remaining)
        self.first=None
        self.extra=0
    def enabled(self):
        b=self.b;ad=b.adapter;e=b.layer.expectation
        return placing(b.latch.holding_fragile,b.layer.detector.holding,e.mode,
                       float(ad.ctrl.kp[2]),e.phase,b.layer.early,ad._in_recovery)
    def observe(self):
        if self.first is None:
            for k in range(self.frame,len(self.b.scope)):
                if self.b.scope[k][1]:
                    self.first=k
                    break
            self.frame=len(self.b.scope)
    def steps(self,n):
        assert n==self.n
        for j in range(min(max(self.n,self.enlarged),self.remaining)):
            self.observe()
            if j>=self.n:
                if self.first is None or not self.enabled():break
                self.extra+=1
            yield j
    def finish(self):
        self.observe()
        return dict(requested=self.n,remaining=self.remaining,limit_if_slow=self.enlarged,
          effective=self.enlarged if self.first is not None else min(self.n,self.remaining),
          first_slow_frame=self.first,extra_iterations=self.extra,used=self.b.facade.steps.count-self.start)

def local(fn,**bindings):
    # Private globals for the two pinned servo loops. Keep their code objects,
    # control law, stop predicates and callbacks unchanged.
    f=types.FunctionType(fn.__code__,dict(fn.__globals__,**bindings),fn.__name__,fn.__defaults__,fn.__closure__)
    f.__kwdefaults__=fn.__kwdefaults__
    return f

def servo(fn,b):
    assert fn.__code__.co_names.count('range')==1
    sig=inspect.signature(fn)
    @wraps(fn)
    def invoke(*args,**kw):
        bound=sig.bind(*args,**kw);bound.apply_defaults()
        n=bound.arguments['max_steps']
        budget=Budget(b,n)
        try:
            result=local(fn,range=budget.steps)(*args,**kw)
            if 'max_steps' in result and budget.first is not None:
                result['max_steps']=budget.enlarged
            return result
        finally:
            meta=budget.finish()
            if b.current is not None:b.current['step_budget']=meta
            with (b.output/'budget.jsonl').open('a') as f:
                f.write(json.dumps(dict(primitive=fn.__name__,env_start=budget.start,**meta))+'\n')
    return invoke

class BudgetBridge(MaterialBridge):
    def attach_toolkit(self,toolkit):
        super().attach_toolkit(toolkit)
        # Scope overrides to this one episode process, including relative translations.
        self.saved={n:getattr(surface,n) for n in ('move_to_lento','move_delta_lento','move_pose_lento')}
        surface.move_to_lento=servo(motion.move_to_lento,self)
        surface.move_pose_lento=servo(motion.move_pose_lento,self)
        surface.move_delta_lento=local(motion.move_delta_lento,move_to_lento=surface.move_to_lento)
    def close(self):
        for name,fn in getattr(self,'saved',{}).items():setattr(surface,name,fn)
        super().close()
