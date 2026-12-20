"""Online extension. No task-specific material inference or access to the scoring stream."""
from force_layer_v3_3_wrapper import GravityFFBridge,Mode,atomic_json
from material_prompt import normalize
import numpy as np
import json
def placing(latched,holding,mode,kpz,phase,early,recovery):
 return bool(latched and holding and mode==Mode.EXPECTED_CONTACT and kpz==52.5 and phase=='during_descent' and not early and not recovery)
def cap(action,limit,kd,kp):
 # Match the frozen adapter's 0.05 m normalized OSC displacement mapping.
 lower=-.40*limit*kd/kp/.05
 if action[2]>=lower:return action
 new=action.copy();new[2]=lower
 return new
class Latch:
 def __init__(self):
  self.holding_fragile=False;self.pending=None;self.history=[]
 def event(self,cause,index,requested=None):
  old=self.holding_fragile
  if cause=='close':self.pending=requested
  elif cause=='GRASP_CONFIRMED':
   if self.pending is not None:self.holding_fragile=self.pending
   self.pending=None
  elif cause in ('open','GRASP_EMPTY','SLIP_DROPPED','reset','release'):
   self.holding_fragile=False
   self.pending=None
  self.history.append(dict(frame=index,reason=cause,before=old,after=self.holding_fragile,requested=requested))
class MaterialBridge(GravityFFBridge):
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw)
  self.latch=Latch();self.latch.event('reset',0)
  self.grip_calls=[];self.observed=[];self.scope=[]
  d=self.layer.detector;ad=self.adapter
  gripper=d._gripper
  def observe(sample,expectation):
   armed=bool(sample.closing and d.holding and d.empty_gap is not None and d.hold_gap is not None)
   ret=gripper(sample,expectation)
   self.observed.append((float(sample.time) if hasattr(sample,'time') else float(sample.sim_time),armed))
   event=ret[0]
   if event in ('GRASP_CONFIRMED','GRASP_EMPTY','SLIP_DROPPED'):
    self.latch.event(event,len(self.observed)-1)
   elif self.latch.holding_fragile and not d.holding:self.latch.event('release',len(self.observed)-1)
   return ret
  d._gripper=observe
  original=ad.inner._pre_action
  def pre_action(action,policy_step):
   e=self.layer.expectation
   enabled=placing(self.latch.holding_fragile,d.holding,e.mode,float(ad.ctrl.kp[2]),e.phase,self.layer.early,ad._in_recovery)
   # At 500 Hz the OSC updates the goal only on the policy tick; the speed bound
   # remains active until the next tick. Never change a lateral or upward command.
   use=bool(enabled and ad.approach_speed is not None and action[2]<0)
   limited=cap(action,ad.approach_speed,ad.ctrl.kd[2],ad.ctrl.kp[2]) if use else action
   original(limited,policy_step)
   self.scope.append((self.latch.holding_fragile,use,bool(limited is not action),bool(policy_step),float(action[2]),float(limited[2]),float(ad.approach_speed or 0.)))
  ad.inner._pre_action=pre_action
 def attach_toolkit(self,toolkit):
  super().attach_toolkit(toolkit)
  dispatch=toolkit.execute_tool
  def execute(name,arguments):
   if self.cell_latched:return dispatch(name,arguments)
   if name!='set_gripper':
    if name in ('move_pose','move_delta') and self.latch.holding_fragile and isinstance(arguments.get('gripper'),(float,int)) and arguments['gripper']<0:
     self.latch.event('release',len(self.scope))
    return dispatch(name,arguments)
   call=dict(frame=len(self.scope),arguments=dict(arguments),before=self.latch.holding_fragile)
   self.grip_calls.append(call)
   try:
    native,flag=normalize(arguments)
    state='close' if native['gripper']>0 else 'open' if native['gripper']<0 else 'hold'
    call.update(state=state,fragile=flag,explicit='fragile' in arguments)
    if state!='hold':self.latch.event(state,len(self.scope),flag)
    result=dispatch(name,native)
    call.update(error=bool(result.is_error),event=(result.data.get('physical') or {}).get('event_type'))
    return result
   except BaseException as exc:
    call.update(error=True,exception=repr(exc));raise
   finally:
    call.update(end=len(self.scope),after=self.latch.holding_fragile)
    atomic_json(self.output/'commands.json',self.grip_calls)
  toolkit.execute_tool=execute
 def close(self):
  self.latch.event('reset',len(self.scope))
  super().close()
  rows=self.adapter.rows
  contained=0;bad=0;held=0
  filepath=self.output/'material_500hz.jsonl'
  with filepath.open('x') as f:
   for j,(r,ff,z) in enumerate(zip(rows,self.ff_rows,self.scope)):
    matched=j<len(self.observed) and abs(self.observed[j][0]-r['time'])<1e-8 and bool(r['detector_enabled'])
    contained+=int(matched)
    latch,use,changed,tick,cmd,applied,limit=z
    valid=latch and ff['holding'] and r['mode']=='MODE_EXPECTED_CONTACT' and r['controller_kp'][2]==52.5 and ff['phase']=='during_descent' and cmd<0
    wrong=bool((changed or use) and not valid)
    bad+=int(wrong);held+=int(ff['holding'])
    f.write(json.dumps(dict(i=j,time_s=float(r['time']),mode=r['mode'],phase=ff['phase'],holding=ff['holding'],holding_fragile=latch,
     enabled=use,clipped=changed,policy_tick=tick,cmd_z=cmd,applied_z=applied,nominal_mps=limit,
     detector_called=bool(matched),hold_reference_ready=self.observed[j][1] if j<len(self.observed) else False,misapplied=wrong))+'\n')
  atomic_json(self.output/'material.json',dict(history=self.latch.history,commands=self.grip_calls,frames=len(rows),detector_calls=len(self.observed),
    matched=contained,coverage=contained/len(rows) if rows else None,held=held,armed=sum(r[1] for r in self.observed),
    ff_free_N=max([f['force_requested_N'] for f in self.ff_rows if f['mode']=='MODE_FREE_SPACE'],default=0.),
    wrong=bad,active=sum(t[1] for t in self.scope),adjusted_ticks=sum(t[2] and t[3] for t in self.scope),
    aligned=len(rows)==len(self.observed)==len(self.scope)==len(self.ff_rows)))
