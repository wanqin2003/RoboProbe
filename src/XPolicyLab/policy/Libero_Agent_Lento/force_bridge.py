"""Lento-only port of the byte-frozen v3.2 reflex, with a safe cell yield.

The frozen detector and active layer are imported verbatim. Compatibility
views translate robosuite 1.5 names / base-frame goals into their 1.4 contract.
Only robot encoders, motor readings, command targets and a contact-disabled
nominal robot model enter that contract. Scoring is a write-only callback.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import time
from dataclasses import asdict
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
FROZEN=ROOT/'tools'
REGISTRATION=ROOT/'V3_2_SOURCE_REGISTRATION.json'
CALIBRATION=ROOT/'calibration.json'

from XPolicyLab.tools.force_detector_v3_2 import ForceDetectorV3, Expectation, Mode
from XPolicyLab.tools.active_force_layer_v3_2 import ActiveForceLayer
from XPolicyLab.tools.mujoco_force_adapter_v3_2 import MujocoForceAdapter
from XPolicyLab.tools.pear_force_semantics_v3_2 import feedback_text


def frozen_audit():
    registration=json.loads(REGISTRATION.read_text())
    hashes={name:hashlib.sha256((FROZEN/name).read_bytes()).hexdigest()
            for name in registration['source_sha256']}
    if hashes!=registration['source_sha256']:raise RuntimeError('Frozen v3.2 registration mismatch')
    return dict(version='3.2',path=str(FROZEN),source_sha256=hashes,
        calibration_path=str(CALIBRATION),calibration_sha256=hashlib.sha256(CALIBRATION.read_bytes()).hexdigest(),
        calibration=json.loads(CALIBRATION.read_text()),threshold_overrides={},filter_overrides={},tare_overrides={})


class View:
    def __init__(self,wrapped,**overrides):
        object.__setattr__(self,'_wrapped',wrapped)
        for k,v in overrides.items():object.__setattr__(self,k,v)
    def __getattr__(self,name):return getattr(self._wrapped,name)


class ControllerView(View):
    @property
    def eef_name(self):return self.ref_name
    @property
    def ee_pos(self):return self.ref_pos
    @property
    def ee_ori_mat(self):return self.ref_ori_mat
    @property
    def goal_pos(self):
        c=self._wrapped
        return c.origin_pos+c.origin_ori@c.goal_pos if c.input_ref_frame=='base' else c.goal_pos
    @goal_pos.setter
    def goal_pos(self,value):
        c=self._wrapped
        c.goal_pos=c.origin_ori.T@(np.asarray(value)-c.origin_pos) if c.input_ref_frame=='base' else np.asarray(value).copy()
    @property
    def goal_ori(self):
        c=self._wrapped
        return c.origin_ori@c.goal_ori if c.input_ref_frame=='base' else c.goal_ori
    @goal_ori.setter
    def goal_ori(self,value):
        c=self._wrapped
        c.goal_ori=c.origin_ori.T@value if c.input_ref_frame=='base' else np.asarray(value).copy()


def native_env(env):
    from components.sim.libero.reset_seed import _unwrap_native_env
    return _unwrap_native_env(env)


def legacy_view(env,nominal_xml):
    inner=native_env(env);robot=env.robots[0];arm=robot.arms[0]
    ctrl=ControllerView(robot.part_controllers[arm])
    # Panda base axes are world aligned; the frozen diagonal Z gain and action
    # projection therefore retain their physical meaning without retuning.
    if not np.allclose(ctrl.origin_ori,np.eye(3),atol=1e-12):
        raise RuntimeError('This compatibility port requires world-aligned Panda base axes')
    robot_view=View(robot,controller=ctrl,gripper=robot.gripper[arm],
        _ref_joint_actuator_indexes=robot._ref_arm_joint_actuator_indexes,
        _ref_gripper_joint_pos_indexes=robot._ref_gripper_joint_pos_indexes[arm],
        _ref_gripper_joint_vel_indexes=robot._ref_gripper_joint_vel_indexes[arm],
        _ref_joint_gripper_actuator_indexes=robot._ref_joint_gripper_actuator_indexes[arm])
    sim=env.sim
    # Preserve native 1.5 lite_physics step1 -> controller -> step2 ordering.
    sim_view=View(sim,model=View(sim.model,get_xml=lambda:nominal_xml),
        forward=sim.step1 if inner.lite_physics else sim.forward,
        step=sim.step2 if inner.lite_physics else sim.step)
    return View(env,env=inner,robots=[robot_view],sim=sim_view)


class PrimitiveYield(BaseException):
    """Caught by the Lento-only tool boundary, never exposed as a Python error."""


CELL_GUARD='''
class _LentoPhysicalYield(BaseException):
    pass
def _lento_has_yield(x):
    if isinstance(x,dict):
        return x.get('force_abort_cell') is True or any(_lento_has_yield(v) for v in x.values())
    if isinstance(x,(list,tuple)):
        return any(_lento_has_yield(v) for v in x)
    return False
class _LentoForceRobo:
    def __init__(self, original):
        self.original=original
    def __getattr__(self,name):
        fn=getattr(self.original,name)
        def checked(**kwargs):
            result=fn(**kwargs)
            if _lento_has_yield(result):
                raise _LentoPhysicalYield()
            return result
        return checked
robo=_LentoForceRobo(robo)
try:
'''


def guard_source(code):
    return CELL_GUARD+'\n'.join('    '+line for line in code.splitlines())+'''
except _LentoPhysicalYield:
    print('[LENTO_PHYSICAL_YIELD] remaining cell statements skipped; replan from the physical receipt')
'''


def install_cell_guard(code_tools,bridge=None):
    session=code_tools._session
    original=session.execute
    def execute(code,*,timeout_s):
        if bridge is not None:bridge.cell_latched=False
        saved=session._workspace/'force_original_cells'
        saved.mkdir(exist_ok=True)
        (saved/f'cell_{session.cell+1:06d}.py').write_text(code)
        result=original(guard_source(code),timeout_s=timeout_s)
        result['physical_cell_yielded']='[LENTO_PHYSICAL_YIELD]' in result.get('stdout','')
        return result
    session.execute=execute


def refresh_after_tare(toolkit,result):
    """The added real hover is an action boundary, not an immutable snapshot."""
    if not toolkit.refresh_observation_for_replan():
        raise RuntimeError('Could not refresh the official observation after tare hover')
    if result is not None:
        result.data['state']=toolkit._snapshot_state()
        result.data.setdefault('result',{})['observation_id']=toolkit._observations.current.observation_id
        result.data['result']['tare_observation_refreshed']=True


class ForceBridge:
    """Own the reflex port; StepAudit remains the only macro env.step path."""
    def __init__(self,facade,output,nominal_xml,truth_sink=None):
        self.output=Path(output);self.facade=facade
        self.audit=frozen_audit()
        self.adapter=MujocoForceAdapter(legacy_view(facade.env,nominal_xml),truth_sink=truth_sink)
        robot=facade.env.robots[0]
        limits=facade.env.sim.model.jnt_range[robot._ref_joint_indexes]
        cal=self.audit['calibration']
        detector=ForceDetectorV3(self.adapter.dt,limits[:,0],limits[:,1],empty_gap=cal['empty_gap_mm']/1000.)
        self.layer=ActiveForceLayer(detector,self.adapter);self.adapter.layer=self.layer
        self.audit.update(detector_config=asdict(detector.config),active_config=asdict(self.layer.config),
            physics_hz=1/self.adapter.dt,nominal_xml_sha256=hashlib.sha256(nominal_xml.encode()).hexdigest(),
            gt_used_for_online_decisions=False)
        self.audit['bridge_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.audit['post_tare_observation_refresh']=True
        self.layer.begin_macro(Expectation(calibrate_free=True,phase='warmup'))
        self.current=None;self.macros=[];self.cell_latched=False;self.last_receipt=None
        self.before_step_calls=0;self.after_step_calls=0
        self.callback_factory=None;self.toolkit=None
        original_env=facade.env
        self.env_view=View(original_env,step=self.step)
        facade.env=self.env_view
        facade.steps._step=self.step
        facade.steps.before_step=self.before_step
        facade.steps.after_step=self.after_step

    def step(self,action):
        if not self.layer.active:raise RuntimeError('Physical step outside a Force macro')
        return self.adapter.control_step(action,self.layer.expectation)

    def before_step(self,action):
        self.before_step_calls+=1
        if self.layer.early:raise RuntimeError('A stopped primitive attempted another env.step')
        return action

    def after_step(self,action,result):
        self.after_step_calls+=1
        # Do not throw here: facade and LiberoPrimitives must first commit the
        # returned measured state. The primitive on_step callback yields next.

    def prepare_motion(self,target_pos=None):
        if self.current is None:raise RuntimeError('Motion has no primitive descriptor')
        if self.layer.active:self.layer.finish_macro()  # warmup only
        pos=self.adapter.kinematics()[0]
        delta=np.zeros(3) if target_pos is None else np.asarray(target_pos)-pos
        phase='during_lift' if delta[2]>.005 else 'during_descent' if delta[2]<-.005 else 'during_transit' if np.linalg.norm(delta[:2])>.005 else 'during_hover'
        holding=self.layer.detector.holding
        mode=Mode.EXPECTED_CONTACT if holding and delta[2]<-.005 else Mode.FREE_SPACE
        axis=np.zeros(3);index=int(np.argmax(np.abs(delta)))
        axis[index]=-np.sign(delta[index]) if abs(delta[index])>1e-12 else 1.
        if mode==Mode.EXPECTED_CONTACT:axis=np.array([0.,0.,1.])
        expectation=Expectation(mode,tuple(axis),phase=phase)
        self.adapter.set_motion_targets(pos if target_pos is None else target_pos,
            self.adapter.quaternion_from_matrix(self.adapter.ctrl.ee_ori_mat))
        self.layer.begin_macro(expectation,target_position=target_pos if mode==Mode.EXPECTED_CONTACT else None)
        self.current.update(mode=mode.value,phase=phase,physics_start=len(self.adapter.rows),
            env_start=self.facade.steps.count,target_world_m=None if target_pos is None else list(target_pos))

    def callback(self,*args,**kwargs):
        cb=self.callback_factory(*args,**kwargs)
        self.prepare_motion(kwargs.get('target_pos'))
        def completed_step():
            cb()
            if self.layer.early:raise PrimitiveYield()
        return completed_step

    def attach_toolkit(self,toolkit):
        from rpent.tools import ToolResult
        self.toolkit=toolkit
        self.callback_factory=toolkit._make_step_callback
        toolkit._make_step_callback=self.callback
        original=toolkit.execute_tool
        def execute(name,arguments):
            if name not in ('move_pose','move_delta','set_gripper'):return original(name,arguments)
            if self.cell_latched:
                return ToolResult(data={'result':dict(self.last_receipt),'physical':dict(self.last_receipt),'force_abort_cell':True})
            self.current=dict(tool=name,arguments=arguments,wall_started=time.time())
            started=time.perf_counter();yielded=False;result=None
            try:
                result=original(name,arguments)
            except PrimitiveYield:
                yielded=True
            finally:
                physical=self.layer.finish_macro() if self.layer.active else None
            if physical is None:
                self.current=None
                return result
            # Reuse the frozen adapter's real quiet hover contract, routed
            # through StepAudit so added samples, video and states are audited.
            d=self.layer.detector
            if (not physical['early_stopped'] and d.lifted and not d.tare_ready
                    and self.adapter.kinematics()[0][2]-d.grasp_z>=d.config.tare_min_lift_distance_m):
                self.adapter.hold_current_pose()
                self.layer.begin_macro(Expectation(phase='during_hover'))
                hover_start=self.facade.steps.count
                try:
                    for _ in range(round(1.5/.05)):
                        obs,*_=self.facade.step(np.zeros(self.facade.action_dim))
                        toolkit.primitives._last_obs=obs
                        toolkit._control_steps+=1
                        if d.tare_ready or self.layer.early:break
                finally:hover=self.layer.finish_macro()
                refresh_after_tare(toolkit,result)
                self.current['tare_hover_control_steps']=self.facade.steps.count-hover_start
                if self.layer.PRIORITY[hover['event_type']]>self.layer.PRIORITY[physical['event_type']]:physical=hover
                physical.update(payload_tare_ready=d.tare_ready,tared_payload_kg_est=d.payload_kg)
            abort=bool(physical['early_stopped'])
            physical['force_abort_cell']=abort
            if yielded:
                result=toolkit._finalize_motion_response(action_name=name,
                    result=dict(status='physical_early_stop',physical=physical,**physical),
                    started=started,fallback_observation_id=None)
            else:
                result.data.setdefault('result',{}).update(physical=physical,**physical)
            result.data.update(physical=physical,force_abort_cell=abort)
            result.data['physical_feedback']=feedback_text(physical)
            self.current.update(physical=physical,physics_end=len(self.adapter.rows),
                env_end=self.facade.steps.count,elapsed_s=time.perf_counter()-started)
            self.macros.append(self.current)
            with (self.output/'force_macros.jsonl').open('a') as f:f.write(json.dumps(self.current,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else str(x))+'\n')
            self.last_receipt=physical;self.cell_latched=abort;self.current=None
            return result
        toolkit.execute_tool=execute

    def close(self):
        if self.layer.active:self.layer.finish_macro()
        self.audit.update(before_step_calls=self.before_step_calls,after_step_calls=self.after_step_calls,
            physical_steps=len(self.adapter.rows),macros=len(self.macros))
        (self.output/'force_config.json').write_text(json.dumps(self.audit,indent=2)+'\n')
        rows=self.adapter.rows
        if rows:np.savez_compressed(self.output/'physics_log.npz',**{k:np.asarray([r[k] for r in rows]) for k in rows[0]})
