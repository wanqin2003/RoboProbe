"""Independent active adapter for real PEAR calls; no scripted task waypoints."""
from __future__ import annotations
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from active_force_layer_v3_2 import ActiveForceLayer
from force_detector_v3_2 import ForceDetectorV3,Expectation,Mode
from mujoco_force_adapter_v3_2 import MujocoForceAdapter
from force_probe_wrapper import ContactTruthReader,PlacementTruthTracker,RGBVideo
from pear_force_semantics_v3_2 import expectation_for_action,feedback_text
from contact_motion_controller_v3_2 import make_contact_controller


class ActivePearEnvironment:
    def __init__(self,env,output,metadata,*,gripper_calibration=None):
        self._wrapped_env=env;self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.metadata=metadata;self.macros=[];self.endpoints=[];self.video=None;self.closed=False
        self.turn_id=-1;self.pending_report=None;self.contact_pose=None;self.feedback_prompts=[]
        self.interaction_active=False
        truth=ContactTruthReader(env,'akita_black_bowl_1',['plate_1'],['table_collision'])
        plate_truth=ContactTruthReader(env,'akita_black_bowl_1',['plate_1'],[])
        tracker=PlacementTruthTracker(float(env.sim.model.opt.timestep))
        def score_after_decision(stamp,control,physical):
            flags,forces=truth.read(stamp,control,physical)
            labels=tracker.update(flags['gt_gripper_obj_contact'],flags['gt_obj_surface_contact'],stamp,control,physical)
            plate_flags,plate_forces=plate_truth.read(stamp,control,physical)
            return {**flags,**forces,**labels,'gt_plate_contact':plate_flags['gt_obj_surface_contact'],
                'gt_plate_normal_force':plate_forces['gt_obj_surface_normal_force']}
        self.adapter=MujocoForceAdapter(env,truth_sink=score_after_decision)
        limits=env.sim.model.jnt_range[env.robots[0]._ref_joint_indexes]
        detector=ForceDetectorV3(self.adapter.dt,limits[:,0],limits[:,1],
            empty_gap=None if gripper_calibration is None else gripper_calibration['empty_gap_mm']/1000.)
        self.metadata={**metadata,'gripper_calibration':gripper_calibration}
        self.layer=ActiveForceLayer(detector,self.adapter);self.adapter.layer=self.layer
        self.expectation=Expectation(calibrate_free=True);self.layer.begin_macro(self.expectation)
        self.warmup_active=True

    def __getattr__(self,name):return getattr(self._wrapped_env,name)

    def step(self,action):
        expectation=self.layer.expectation if self.layer.active else self.expectation
        result=self.adapter.control_step(action,expectation)
        self.endpoints.append(self.adapter.rows[-1])
        raw=result[0]
        pixels=np.ascontiguousarray(np.concatenate([raw['agentview_image'][::-1,::-1],raw['robot0_eye_in_hand_image'][::-1,::-1]],axis=1))
        if self.video is None:self.video=RGBVideo(self.output/'trajectory.mp4',pixels.shape[1],pixels.shape[0],20)
        self.video.write(pixels)
        return result

    def begin_turn(self,turn_id,raw,label=None):
        self.turn_id=turn_id
        if self.warmup_active:
            self.layer.finish_macro();self.warmup_active=False

    def record_report(self,report):
        self.pending_report=report
        if report['event_type']=='CONTACT_CONFIRMED':self.contact_pose=self.adapter.kinematics()[0].copy()
        if not self.layer.detector.holding:self.contact_pose=None
        if not self.layer.detector.holding:self.interaction_active=False

    def release_is_supported(self):
        detector=self.layer.detector
        if self.interaction_active:return True
        if not detector.holding or not detector.lifted:return True
        return self.contact_pose is not None and np.linalg.norm(self.adapter.kinematics()[0]-self.contact_pose)<.005

    def checkpoint(self):
        """Durable macro boundaries, separate from the final files."""
        for name,rows in [('physics_checkpoint',self.adapter.rows),('trajectory_checkpoint',self.endpoints)]:
            if not rows:continue
            temp=self.output/(name+'.tmp.npz')
            np.savez_compressed(temp,**{key:np.asarray([r[key] for r in rows]) for key in rows[0]})
            temp.replace(self.output/(name+'.npz'))
        path=self.output/'macro_checkpoint.json'
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps({'version':'3.2','macros':self.macros,'feedback_prompts':self.feedback_prompts},indent=2)+'\n')
        temp.replace(path)

    def close(self):
        if self.closed:return
        self.closed=True
        try:
            if self.layer.active:self.layer.finish_macro()
            if self.video is not None:self.video.close()
            for name,rows in [('physics_log',self.adapter.rows),('trajectory_log',self.endpoints)]:
                if rows:np.savez_compressed(self.output/(name+'.npz'),**{key:np.asarray([row[key] for row in rows]) for key in rows[0]})
            result={'schema':'pear-active-force/v3.2','scripted_actions':bool(self.metadata.get('scripted_validation',False)),'gt_used_for_online_decisions':False,
                'metadata':self.metadata,'macros':self.macros,'feedback_prompts':self.feedback_prompts,
                'physics_hz':1/self.adapter.dt,'physics_steps':len(self.adapter.rows),
                'detector_config':asdict(self.layer.detector.config),'active_config':asdict(self.layer.config)}
            (self.output/'trajectory_log.json').write_text(json.dumps(result,indent=2)+'\n')
        finally:self._wrapped_env.close()


def make_active_adapter(original):
    class ActiveAdapter(original):
        def observation(self,raw,**kwargs):
            self.env.begin_turn(kwargs['policy_step'],raw)
            return super().observation(raw,**kwargs)

        def execute(self,packet,budget,callback):
            from XPolicyLab.policy.Libero_Agent_L3_Inspect_EEF.native_controller import MotionController
            env=self.env
            command={part:dict(zip(keys,map(float,packet.data[part]),strict=True)) for part,keys in MotionController.SCHEMA.items()}
            if command['gripper']['width']>0 and not env.release_is_supported():
                report={'event_type':'NO_CONTACT_TIMEOUT','axis':None if env.pending_report is None else env.pending_report.get('axis'),'profile':'unknown',
                    'peak_force_est':0.,'tared_payload_kg_est':env.layer.detector.payload_kg,
                    'early_stopped':True,'payload_tare_ready':env.layer.detector.tare_ready,
                    'intercept_reason':'release_requires_recent_support_contact'}
                env.record_report(report)
                env.macros.append({'turn_id':env.turn_id,'command':command,'executed':False,'physical':report})
                return self.raw,0,False,'physical_release_intercepted'
            _,rotation=MotionController._base(env)
            delta=rotation@np.array([command['arm'][k] for k in ('x','y','z')])/100.
            if delta[2]>.005:env.interaction_active=False
            expectation=expectation_for_action(command,rotation,holding=env.layer.detector.holding,
                lifted=env.layer.detector.lifted,interaction_active=env.interaction_active)
            if expectation.mode==Mode.COMPLIANT_INTERACTION:env.interaction_active=True
            controller=make_contact_controller(MotionController,env.adapter)(env,self.raw,command)
            env.adapter.set_motion_targets(controller.pos_target,controller.quat_target)
            env.expectation=expectation
            env.layer.begin_macro(expectation,target_position=controller.pos_target if expectation.mode==Mode.EXPECTED_CONTACT else None)
            start=len(env.adapter.rows);count=0;done=False;outcome='timeout'
            try:
                for _ in range(min(budget,300 if expectation.mode==Mode.EXPECTED_CONTACT else 100)):
                    action=np.r_[controller._arm_offsets(),controller._grip_direction()]
                    result=env.step(action);self.raw=controller.observation=result[0]
                    callback(action,result);count+=1;done=bool(result[2])
                    if env.layer.early:outcome=env.layer.event;break
                    answer=controller._step_outcome()
                    if answer is not None:outcome=answer;break
                    # In the expected-contact macro, finish the proprioceptive
                    # confirmation/reflex rather than ending on an early native
                    # task-success flag. The benchmark score is still unchanged.
                    if done and expectation.mode!=Mode.EXPECTED_CONTACT:outcome='benchmark_success';break
                if (command['gripper']['width']<0 and not env.layer.early and count<budget
                        and (env.layer.event=='FREE_DONE' or not env.layer.detector.holding)):
                    # The native gap tolerance can end a close just before the
                    # detector's stopped-finger dwell. Generate real samples at
                    # the held pose; never infer a grasp from the macro outcome.
                    env.adapter.hold_current_pose()
                    for _ in range(min(4,budget-count)):
                        action=np.zeros(env.env.action_dim);result=env.step(action)
                        self.raw=result[0];callback(action,result);count+=1;done=bool(result[2])
                        if env.layer.early or env.layer.detector.holding:
                            outcome=env.layer.event;break
            finally:report=env.layer.finish_macro()
            if (expectation.mode==Mode.FREE_SPACE and env.layer.detector.lifted and not env.layer.detector.tare_ready
                    and env.adapter.kinematics()[0][2]-env.layer.detector.grasp_z >= env.layer.detector.config.tare_min_lift_distance_m
                    and not report['early_stopped'] and count<budget):
                env.adapter.hold_current_pose();env.expectation=Expectation(phase='during_hover');env.layer.begin_macro(env.expectation)
                try:
                    for _ in range(min(30,budget-count)):
                        action=np.zeros(env.env.action_dim);result=env.step(action);self.raw=result[0]
                        callback(action,result);count+=1;done=bool(result[2])
                        if env.layer.detector.tare_ready or env.layer.early:break
                finally:hover=env.layer.finish_macro()
                if env.layer.PRIORITY[hover['event_type']]>env.layer.PRIORITY[report['event_type']]:report=hover
                report['payload_tare_ready']=env.layer.detector.tare_ready
                report['tared_payload_kg_est']=env.layer.detector.payload_kg
            env.record_report(report)
            env.macros.append({'turn_id':env.turn_id,'command':command,'executed':True,'mode':expectation.mode.value,
                'physical':report,'physics_start':start,'physics_end':len(env.adapter.rows),'control_steps':count})
            env.checkpoint()
            return self.raw,count,done,outcome
    return ActiveAdapter


def make_active_policy(original,environment_box):
    class ActivePolicy(original):
        def _observation_message(self,observation):
            message=super()._observation_message(observation)
            env=environment_box[0]
            text=feedback_text(env.pending_report)
            if text:
                if isinstance(message['content'],str):message['content']+='\n'+text
                else:message['content'].append({'type':'text','text':text})
                env.feedback_prompts.append({'turn_id':observation.step,'text':text})
            return message
    return ActivePolicy
