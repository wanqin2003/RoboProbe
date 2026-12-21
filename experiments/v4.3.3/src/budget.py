"""Only the local servo loop bound may change. Never replay a primitive."""
import inspect, types, json
from functools import wraps
from collections import deque
from math import ceil, isfinite
from material_bridge import MaterialBridge,placing
from robots.libero.lento import motion,surface

def expanded(n,remaining):
    return min(3*n,1000,remaining)

class Budget:
    """Measure encoder progress at control boundaries, never from scene state."""
    WINDOW = 10
    MIN_DESCENT_M = 0.001

    def __init__(self, bridge, n):
        self.b = bridge
        self.start = self.last_step = bridge.facade.steps.count
        self.frame = len(bridge.scope)
        self.n = n
        self.remaining = max(0, bridge.facade.args.max_steps - self.start)
        self.enlarged = expanded(n, self.remaining)
        self.base = self.effective = min(n, self.remaining)
        self.first = self.first_extra = self.last_extra = None
        self.clipped = self.extra = 0
        self.nominal = 0.0
        self.min_progress = None
        self.stop = None
        self.history = deque(maxlen=self.WINDOW + 1)
        if self.frame and len(bridge.adapter.rows) == self.frame:
            self._sample(bridge.adapter.rows[-1])

    def _sample(self, row):
        # The adapter computes position from the nominal arm and joint encoders.
        t, z = float(row["time"]), float(row["position"][2])
        if not isfinite(t) or not isfinite(z) or (self.history and t <= self.history[-1][0]):
            self.history.clear()
            return
        self.history.append((t, z))

    def enabled(self):
        b=self.b;ad=b.adapter;e=b.layer.expectation
        return placing(b.latch.holding_fragile,b.layer.detector.holding,e.mode,
                       float(ad.ctrl.kp[2]),e.phase,b.layer.early,ad._in_recovery)

    def observe(self):
        # Called after one completed servo iteration and once more on return.
        # A control step can contain many physics substeps, only one policy tick.
        scope = self.b.scope
        end = len(scope)
        step = self.b.facade.steps.count
        if end == self.frame and step == self.last_step:
            return
        rows = self.b.adapter.rows
        ticks = 0
        for k in range(self.frame, end):
            _, _, clipped, policy_tick, _, _, nominal = scope[k]
            if policy_tick:
                ticks += 1
                if clipped:
                    if self.first is None:
                        self.first = k
                    self.clipped += 1
                    self.nominal = float(nominal)
        if step == self.last_step + 1 and ticks == 1 and end == len(rows):
            self._sample(rows[-1])
        else:
            # Never interpolate across missing control steps or desynchronized data.
            self.history.clear()
        self.frame, self.last_step = end, step

    def descent(self):
        if len(self.history) == self.WINDOW + 1:
            return self.history[0][1] - self.history[-1][1]
        return None

    def _grant(self, j):
        dz = self.descent()
        if self.first is None:
            self.stop = "no_clipped_policy_tick"
        elif not self.enabled():
            self.stop = "not_placing"
        elif dz is None or not isfinite(dz) or not isfinite(self.nominal) or self.nominal <= 0:
            self.stop = "insufficient_measurements"
        elif dz + 1e-12 < self.MIN_DESCENT_M:
            self.stop = "stalled"
        else:
            # Compare the nominal approach speed on the clipped tick with
            # measured net speed. Recompute before *every* extra iteration.
            dt = self.history[-1][0] - self.history[0][0]
            slowdown = max(1.0, min(3.0, self.nominal * dt / dz))
            limit = min(self.enlarged, ceil(self.n * slowdown - 1e-10))
            if j < limit:
                self.effective = limit
                if self.first_extra is None:
                    self.first_extra = j
                    self.min_progress = dz
                self.min_progress = min(self.min_progress, dz)
                self.last_extra = j
                self.extra += 1
                return True
            self.stop = "ratio_limit"
        # A later stall revokes only unused headroom, never executed steps.
        self.effective = j
        return False

    def steps(self, n):
        assert n == self.n
        for j in range(max(self.base, self.enlarged)):
            self.observe()
            if j >= self.n and not self._grant(j):
                break
            yield j

    def finish(self):
        self.observe()
        used = self.b.facade.steps.count - self.start
        dz = self.descent()
        return dict(requested=self.n, remaining=self.remaining, limit_if_slow=self.enlarged,
                    effective=self.effective, first_slow_frame=self.first,
                    extra_iterations=self.extra, used=used, clipped_ticks=self.clipped,
                    first_extra_at=self.first_extra, last_extra_at=self.last_extra,
                    extra_steps_used=max(0, used-self.n), gate_stop=self.stop,
                    min_extra_progress_mm=None if self.min_progress is None else 1000*self.min_progress,
                    last_progress_mm=None if dz is None else 1000*dz)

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
            if 'max_steps' in result and budget.extra:
                result['max_steps']=budget.effective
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
