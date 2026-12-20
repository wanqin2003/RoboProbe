"""MuJoCo adapter for the v3 proprioceptive/OSC interface.

Detection uses a separate nominal model with contacts disabled. The optional
truth_sink is called AFTER the online decision; its output is never read back.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np

if __package__:
    from .force_detector_v3_2 import ProprioSample, Expectation, Mode
else:
    from force_detector_v3_2 import ProprioSample, Expectation, Mode


class MujocoForceAdapter:
    def __init__(self,env,*,truth_sink=None,noise_std=0.,friction_bias=0.,delay_s=0.,seed=0):
        import mujoco
        self.mj,self.env,self.inner=mujoco,env,env.env
        self.robot=env.robots[0];self.ctrl=self.robot.controller;self.sim=env.sim
        self.qi=np.asarray(self.robot._ref_joint_pos_indexes);self.vi=np.asarray(self.robot._ref_joint_vel_indexes)
        self.ai=np.asarray(self.robot._ref_joint_actuator_indexes)
        self.gqi=np.asarray(self.robot._ref_gripper_joint_pos_indexes);self.gvi=np.asarray(self.robot._ref_gripper_joint_vel_indexes)
        self.gai=np.asarray(self.robot._ref_joint_gripper_actuator_indexes)
        self.dt=float(self.sim.model.opt.timestep)
        self.nominal=mujoco.MjModel.from_xml_string(self.sim.model.get_xml())
        self.nominal.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.model_data=mujoco.MjData(self.nominal)
        self.model_data.qpos[:]=self.nominal.qpos0
        self.eef_id=self.nominal.site(self.ctrl.eef_name).id
        self.full_mass=np.empty((self.nominal.nv,self.nominal.nv))
        self.jp=np.empty((3,self.nominal.nv));self.jr=np.empty_like(self.jp)
        self.previous_mass=None;self.previous_observer_mass=None
        self.truth_sink=truth_sink;self.rows=[];self.control_steps=0;self.raw=None;self.layer=None
        self.noise_std=float(noise_std);self.friction_bias=float(friction_bias)
        self.rng=np.random.default_rng(seed);self.delay_steps=round(delay_s/self.dt);self.command_history=[]
        self.recovery_distance_m=0.;self._in_recovery=False
        self.recovery_target_error_m=None;self.recovery_peak_distance_m=0.;self.recovery_completed=False
        self.approach_axis=None;self.approach_speed=None
        self.closing_intent=False
        self.compliance_active=False
        self.motion_goal_position=None;self.motion_goal_quaternion=None
        self.nominal_passive=np.zeros(7)

    def set_compliance_mode(self,active):self.compliance_active=bool(active)

    def set_motion_targets(self,position,quaternion):
        self.motion_goal_position=np.asarray(position,float).copy()
        self.motion_goal_quaternion=np.asarray(quaternion,float).copy()

    def quaternion_from_matrix(self,matrix):
        value=np.empty(4);self.mj.mju_mat2Quat(value,np.asarray(matrix).reshape(9))
        return value[[1,2,3,0]]

    def get_gains(self):return self.ctrl.kp.copy(),self.ctrl.kd.copy()

    def set_gains(self,kp,kd):self.ctrl.kp[:]=kp;self.ctrl.kd[:]=kd

    def set_approach_speed_limit(self,axis,speed_mps):
        self.approach_axis=np.asarray(axis);self.approach_speed=speed_mps
        self.prelimited_approach=False

    def kinematics(self):
        d=self.model_data
        d.qpos[self.qi]=self.sim.data.qpos[self.qi]
        d.qpos[self.gqi]=self.sim.data.qpos[self.gqi]
        d.qvel.fill(0.);d.qvel[self.vi]=self.sim.data.qvel[self.vi];d.qvel[self.gvi]=self.sim.data.qvel[self.gvi]
        self.mj.mj_forward(self.nominal,d)
        self.mj.mj_fullM(self.nominal,self.full_mass,d.qM)
        self.mj.mj_jacSite(self.nominal,d,self.jp,self.jr,self.eef_id)
        # Separate model data, driven ONLY by robot encoders; never read the
        # physical simulator's passive or constraint forces for online control.
        self.nominal_passive=d.qfrc_passive[self.vi].copy()
        self.nominal_quaternion=self.quaternion_from_matrix(d.site_xmat[self.eef_id])
        self.nominal_angular_velocity=self.jr[:,self.vi]@d.qvel[self.vi]
        return d.site_xpos[self.eef_id].copy(),self.jp[:,self.vi].copy(),self.full_mass[np.ix_(self.vi,self.vi)].copy(),d.qfrc_bias[self.vi].copy()

    def hold_current_pose(self):
        self.ctrl.update(force=True)
        self.ctrl.goal_pos=self.ctrl.ee_pos.copy();self.ctrl.goal_ori=self.ctrl.ee_ori_mat.copy()
        self.set_motion_targets(self.ctrl.goal_pos,self.quaternion_from_matrix(self.ctrl.goal_ori))

    def _physical_step(self,action,policy_step,expectation,*,detect=True):
        self.sim.forward()
        pos,jac,mass,bias=self.kinematics()
        if self.layer is not None and detect and self.layer.active:
            self.layer.prepare_motion(pos)
            expectation=self.layer.expectation
        action=np.asarray(action).copy()
        if self.approach_speed is not None and not getattr(self,'prelimited_approach',False):
            axis=self.approach_axis;index=int(np.argmax(np.abs(axis)))
            limit=self.approach_speed*self.ctrl.kd[index]/self.ctrl.kp[index]/.05
            current=float(action[:3]@axis)
            action[:3]+=axis*(max(current,-limit)-current)
        self.inner._pre_action(action,policy_step)
        if self.delay_steps:
            intended=self.sim.data.ctrl.copy()
            if not hasattr(self,'_delayed_controls'):
                self._delayed_controls=[intended.copy() for _ in range(self.delay_steps)]
            self._delayed_controls.append(intended)
            self.sim.data.ctrl[:]=self._delayed_controls.pop(0)
        q=self.sim.data.qpos[self.qi].copy();vel=self.sim.data.qvel[self.vi].copy()
        gpos=self.sim.data.qpos[self.gqi].copy();gvel=self.sim.data.qvel[self.gvi].copy()
        stamp=float(self.sim.data.time);target=self.ctrl.goal_pos.copy()
        passive=self.nominal_passive.copy();quaternion=self.nominal_quaternion.copy()
        angular_velocity=self.nominal_angular_velocity.copy()
        command_quaternion=(self.quaternion_from_matrix(self.ctrl.goal_ori) if self.motion_goal_quaternion is None
                            else self.motion_goal_quaternion.copy())
        command_position=target.copy() if self.motion_goal_position is None else self.motion_goal_position.copy()
        applied_kp,applied_kd=self.get_gains()
        self.sim.step()
        torque=self.sim.data.actuator_force[self.ai].copy()
        # Experimental signal degradation is applied only to hardware-visible motor readings.
        torque+=self.rng.normal(0.,self.noise_std,7)+self.friction_bias*np.sign(vel)
        effort=self.sim.data.actuator_force[self.gai].copy()
        closing=self.closing_intent
        # Clock-aligned nominal Mdot correction; no constraint force or acceleration input.
        effective_bias=bias if self.previous_observer_mass is None else bias-((mass-self.previous_observer_mass)/self.dt)@vel
        self.previous_observer_mass=mass.copy()
        sample=ProprioSample(stamp,q,vel,torque,mass,effective_bias,jac,pos,jac@vel,target,
            float(gpos[0]-gpos[1]),gvel,effort,closing,
            nominal_passive=passive,ee_quaternion=quaternion,ee_angular_velocity=angular_velocity,
            command_quaternion=command_quaternion,command_target_position=command_position,
            observation_latency_s=self.dt)
        stopped=False;det=None
        if self.layer is not None and detect:
            stopped=self.layer.observe(sample);det=self.layer.last_detection
        elif self.layer is not None:
            det=self.layer.detector.update(sample,Expectation(Mode.FREE_SPACE))
            self.layer.last_detection=det
            self.layer.peak=max(self.layer.peak,float(np.linalg.norm(det.force)))
        row={'time':stamp,'position':pos,'velocity':jac@vel,'target':target,'motor_torque':torque,
             'q':q,'qvel':vel,'nominal_mass':mass,'nominal_effective_bias':effective_bias,'jacobian':jac,
             'nominal_passive':passive,'ee_quaternion':quaternion,'ee_angular_velocity':angular_velocity,
             'command_quaternion':command_quaternion,'command_target_position':command_position,
             'rotation_dominant':expectation.rotation_dominant,
             'observation_latency_s':self.dt,'contact_force':det.contact_force.copy() if det else np.zeros(3),
             'controller_kp':applied_kp,'controller_kd':applied_kd,
             'controller_uncoupling':bool(self.ctrl.uncoupling),
             'finger_velocity':gvel,'closing_requested':closing,'detector_enabled':det is not None,
             'finger_gap':sample.finger_gap,'finger_effort':effort,'mode':expectation.mode.value,
             'force':det.force.copy() if det else np.zeros(3),'r_norm':float(np.linalg.norm(det.r_masked)) if det else 0.,
             'grasp_event':det.grasp_event if det else '', 'arm_event':det.arm_event if det else '',
             'holding':bool(det and det.holding),'tare_ready':bool(det and det.tare_ready),
             'payload_kg':det.tared_payload_kg_est if det else 0.,'recovery':self._in_recovery,
             'finger_target_gap':float(self.sim.data.ctrl[self.gai][0]-self.sim.data.ctrl[self.gai][1]),
             'hold_gap_mm':det.hold_gap_mm if det and det.hold_gap_mm is not None else np.nan,
             'hold_force_baseline_N':det.hold_force_baseline_N if det and det.hold_force_baseline_N is not None else np.full(2,np.nan),
             'empty_gap_mm':det.empty_gap_mm if det and det.empty_gap_mm is not None else np.nan,
             'hold_baseline_ready':bool(det and det.hold_baseline_ready),
             'slip_phase':det.slip_phase if det else '',
             'slip_dwell_ms':det.slip_dwell_ms if det else 0.,
             'r_gmo':det.r_gmo.copy() if det else np.zeros(7),
             'joint_reliability':det.joint_reliability.copy() if det else np.ones(7),
             'stall_index':det.stall_index if det else 0.}
        # Scoring callback can append truth, but decisions above have already completed.
        if self.truth_sink is not None:row.update(self.truth_sink(stamp,self.control_steps,len(self.rows)))
        self.rows.append(row)
        self.inner._update_observables()
        return stopped

    def control_step(self,action,expectation):
        if self.inner.done:raise ValueError('Episode already terminated')
        action=np.asarray(action).copy()
        if action[-1]>0:self.closing_intent=True
        elif action[-1]<0:self.closing_intent=False
        self.inner.timestep+=1;before=float(self.sim.data.time)
        count=round(self.inner.control_timestep/self.dt);policy_step=True
        self.command_history.append(np.asarray(action).copy())
        for i in range(count):
            stopped=self._physical_step(action,policy_step,expectation)
            policy_step=False
            if stopped:
                if hasattr(self,'_pending_retreat'):
                    direction,distance,detector=self._pending_retreat
                    del self._pending_retreat
                    self._execute_retreat(direction,distance,detector)
                break  # Do not advance any remaining old-command substeps.
        self.inner.cur_time+=float(self.sim.data.time)-before
        reward,_,info=self.inner._post_action(action)
        self.raw=self.inner._get_observations()
        self.control_steps+=1
        info['physical_steps_executed']=i+1
        return self.raw,reward,bool(self.env.check_success()),info

    def retreat(self,direction,distance_m,detector):
        # Defer execution until the triggering sample has been logged, keeping
        # every observation and the GMO clock in strict physical-time order.
        self._pending_retreat=(direction.copy(),distance_m,detector)

    def _execute_retreat(self,direction,distance_m,detector):
        origin,_,_,_=self.kinematics();target=origin+distance_m*np.asarray(direction)
        kp,kd=self.get_gains()
        self._in_recovery=True
        quiet_steps=0;peak_distance=0.;position_integral=np.zeros(3)
        try:
            # Keep a fixed world-frame position AND orientation. Repeatedly
            # issuing a zero rotation offset would follow the contact-induced
            # rotation and let stored elastic energy move the target itself.
            self.hold_current_pose()
            self.ctrl.goal_pos=target.copy()
            recovery_kp=np.minimum(kp*2.,self.ctrl.kp_max)
            self.set_gains(recovery_kp,kd*np.sqrt(recovery_kp/kp)*3.)
            for k in range(round(3./self.dt)):
                pos,jac,_,_=self.kinematics();error=target-pos
                velocity=jac@self.sim.data.qvel[self.vi]
                peak_distance=max(peak_distance,float(np.linalg.norm(pos-origin)))
                quiet_steps=quiet_steps+1 if np.linalg.norm(error)<.0005 and np.linalg.norm(velocity)<.005 else 0
                if quiet_steps*self.dt>=.010:break
                # Small bounded integral correction removes the remaining
                # load/friction position error after the rebound has settled.
                # It uses encoder errors only, and never changes the 5 mm target.
                if k*self.dt>=.8 and np.linalg.norm(velocity)<.005:
                    position_integral+=2.*self.dt*error
                    length=float(np.linalg.norm(position_integral))
                    if length>.0015:position_integral*=.0015/length
                self.ctrl.goal_pos=target+position_integral
                action=np.zeros(self.inner.action_dim)
                self._physical_step(action,False,Expectation(Mode.FREE_SPACE),detect=False)
            pos,_,_,_=self.kinematics()
            self.recovery_distance_m=float(np.linalg.norm(pos-origin))
            self.recovery_target_error_m=float(np.linalg.norm(target-pos))
            self.recovery_peak_distance_m=max(peak_distance,self.recovery_distance_m)
            self.recovery_completed=quiet_steps*self.dt>=.010
            self.hold_current_pose()
        finally:
            self.set_gains(kp,kd)
            self._in_recovery=False

    def hover_for_tare(self,layer,max_s=1.5):
        """Explicitly generate a real quiet window instead of manufacturing a bias from motion."""
        if layer.detector.tare_ready or not layer.detector.lifted:return 0
        if self.kinematics()[0][2]-layer.detector.grasp_z < layer.detector.config.tare_min_lift_distance_m:return 0
        self.hold_current_pose();steps=0
        layer.begin_macro(Expectation(phase='during_hover'))
        try:
            for _ in range(round(max_s/.05)):
                self.control_step(np.zeros(self.inner.action_dim),Expectation())
                steps+=1
                if layer.detector.tare_ready or layer.early:break
        finally:layer.finish_macro()
        return steps
