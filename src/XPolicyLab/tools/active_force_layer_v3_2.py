"""Pure NumPy physical reflex layer between a policy and a robot controller.

Backend methods operate on measured robot kinematics and command targets only.
No simulator package, scene state, or contact annotation is imported here.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol
import numpy as np

if __package__:
    from .force_detector_v3_2 import Expectation, ForceDetectorV3, Mode, ProprioSample
else:
    from force_detector_v3_2 import Expectation, ForceDetectorV3, Mode, ProprioSample


class RobotBackend(Protocol):
    def get_gains(self) -> tuple[np.ndarray,np.ndarray]: ...
    def set_gains(self,kp:np.ndarray,kd:np.ndarray) -> None: ...
    def hold_current_pose(self) -> None: ...
    def retreat(self,direction:np.ndarray,distance_m:float,detector:ForceDetectorV3) -> None: ...
    def set_approach_speed_limit(self,axis:np.ndarray,speed_mps:float|None) -> None: ...


@dataclass(frozen=True,slots=True)
class ActiveForceConfig:
    contact_stiffness_ratio: float = .35
    retreat_distance_m: float = .005
    expected_approach_speed_mps: float = .03
    terminal_approach_distance_m: float = .07  # global user-specified 6–8 cm band


class ActiveForceLayer:
    PRIORITY={'FREE_DONE':0,'GRASP_CONFIRMED':1,'GRASP_EMPTY':2,'NO_CONTACT_TIMEOUT':3,
              'CONTACT_CONFIRMED':4,'UNEXPECTED_COLLISION':5,'SLIP_DROPPED':6}

    def __init__(self,detector:ForceDetectorV3,backend:RobotBackend,config=None):
        self.detector,self.backend=detector,backend
        self.config=config or ActiveForceConfig()
        self.active=False
        self.last_detection=None
        self.last_report=None

    def begin_macro(self,expectation=Expectation(),*,target_position=None):
        if self.active:raise RuntimeError('Finish the previous macro before beginning another')
        if expectation.mode in (Mode.EXPECTED_CONTACT,Mode.COMPLIANT_INTERACTION):
            axis=np.asarray(expectation.force_axis,float)
            if not np.isclose(axis@axis,1.):raise ValueError('Expected force axis must be a unit vector')
            if np.count_nonzero(np.abs(axis)>1e-8)!=1:raise ValueError('Diagonal OSC gains currently require an axis-aligned expectation')
        self.planned_expectation=expectation
        self.target_position=None if target_position is None else np.asarray(target_position,float).copy()
        self.staged=(expectation.mode==Mode.EXPECTED_CONTACT and self.target_position is not None)
        self.transitions=[];self.free_axis_baseline=None
        self.expectation=(Expectation(Mode.FREE_SPACE,expectation.force_axis,expectation.calibrate_free,
                                     expectation.phase,expectation.rotation_dominant) if self.staged else expectation)
        self.kp,self.kd=(x.copy() for x in self.backend.get_gains())
        self.event='FREE_DONE';self.peak=0.;self.early=False;self.active=True
        self.detector.mode=None  # Reset semantic event latch, never the GMO or its clock.
        self.detector.previous_angular_error=None
        self._apply_mode()

    def _apply_mode(self):
        expectation=self.expectation
        self.backend.set_gains(self.kp.copy(),self.kd.copy())
        axis=np.asarray(expectation.force_axis,float)
        self.backend.set_approach_speed_limit(axis,None)
        if hasattr(self.backend,'set_compliance_mode'):
            self.backend.set_compliance_mode(expectation.mode!=Mode.FREE_SPACE)
        if expectation.mode in (Mode.EXPECTED_CONTACT,Mode.COMPLIANT_INTERACTION):
            scale=np.ones_like(self.kp);scale[:3]-=(1.-self.config.contact_stiffness_ratio)*axis**2
            self.backend.set_gains(self.kp*scale,self.kd*np.sqrt(scale))
            if expectation.mode==Mode.EXPECTED_CONTACT:
                self.backend.set_approach_speed_limit(axis,self.config.expected_approach_speed_mps)

    def _enter_contact(self,reason):
        if self.expectation.mode==Mode.EXPECTED_CONTACT:return
        self.expectation=self.planned_expectation
        self.detector.mode=None
        self._apply_mode()
        if self.free_axis_baseline is not None:
            # Speed/gain staging changes no physical zero: preserve the causal
            # free-approach reference instead of zeroing a moving force estimate.
            self.detector.mode=Mode.EXPECTED_CONTACT
            self.detector.axis_baseline=self.free_axis_baseline
            self.detector.contact_steps=0;self.detector.contact_latched=False
            self.detector.collision_steps=0;self.detector.collision_latched=False
        self.transitions.append({'to':Mode.EXPECTED_CONTACT.value,'reason':reason})

    def prepare_motion(self,position):
        """Called before applying each servo command; uses FK and command only."""
        if self.staged and self.expectation.mode==Mode.FREE_SPACE:
            remaining=float((np.asarray(position)-self.target_position)@np.asarray(self.planned_expectation.force_axis))
            if remaining<=self.config.terminal_approach_distance_m:
                self._enter_contact('within_terminal_command_band')

    def observe(self,sample:ProprioSample):
        if not self.active:raise RuntimeError('begin_macro must precede physical samples')
        expectation=Expectation(self.expectation.mode,self.expectation.force_axis,
                                self.expectation.calibrate_free and not sample.closing,self.expectation.phase,
                                self.expectation.rotation_dominant)
        x=self.detector.update(sample,expectation);self.last_detection=x
        self.peak=max(self.peak,float(np.linalg.norm(x.force)))
        if self.staged and self.expectation.mode==Mode.FREE_SPACE and not x.arm_event and x.holding:
            axis=np.asarray(self.planned_expectation.force_axis,float)
            axial=float(x.force@axis)
            if self.free_axis_baseline is None:self.free_axis_baseline=axial
            if axial<self.free_axis_baseline:
                self.free_axis_baseline+=min(1.,self.detector.dt/.02)*(axial-self.free_axis_baseline)
            into=float((sample.target_position-sample.ee_position)@axis)<-.001 or float(sample.ee_velocity@axis)<-.003
            aligned=int(np.argmax(np.abs(x.force)))==int(np.argmax(np.abs(axis))) and axial>0
            if into and aligned and axial-self.free_axis_baseline>=self.detector.config.contact_force_N:
                # An over-deep visual command may meet the surface before its
                # terminal band. Use the existing proprioceptive contact onset,
                # never a scene height, to become compliant before confirmation.
                baseline=self.free_axis_baseline
                self._enter_contact('proprioceptive_contact_candidate')
                self.detector.mode=Mode.EXPECTED_CONTACT
                self.detector.axis_baseline=baseline
                self.detector.contact_steps=1
        for event in [x.grasp_event,x.arm_event]:
            if event and self.PRIORITY[event]>self.PRIORITY[self.event]:self.event=event
        if x.grasp_event=='SLIP_DROPPED':
            self.early=True
            self.backend.hold_current_pose()
            return True
        if x.arm_event in ['CONTACT_CONFIRMED','UNEXPECTED_COLLISION']:
            self.early=True
            self.backend.hold_current_pose()
            if x.arm_event=='UNEXPECTED_COLLISION':
                # The estimated external reaction points out of the obstacle.
                # OSC compensation offsets can contain a large sideways term;
                # reversing that subtarget can drive into a joint boundary.
                direction=x.force[:3].copy()
                if np.linalg.norm(direction)<1e-8:direction=sample.ee_position-sample.target_position
                direction=direction/max(float(np.linalg.norm(direction)),1e-12)
                self.backend.retreat(direction,self.config.retreat_distance_m,self.detector)
            return True
        if x.grasp_event=='GRASP_EMPTY':
            self.early=True
            self.backend.hold_current_pose()
            return True
        return False

    def finish_macro(self):
        if not self.active:raise RuntimeError('No active macro')
        try:
            event=self.event
            if self.planned_expectation.mode==Mode.EXPECTED_CONTACT and event not in ['CONTACT_CONFIRMED','UNEXPECTED_COLLISION','GRASP_EMPTY','SLIP_DROPPED']:
                event='NO_CONTACT_TIMEOUT'
            x=self.last_detection
            axis=list(self.planned_expectation.force_axis) if self.planned_expectation.mode!=Mode.FREE_SPACE else None
            self.last_report={'event_type':event,'axis':axis,'profile':x.profile if x else 'unknown',
                'peak_force_est':self.peak,'tared_payload_kg_est':x.tared_payload_kg_est if x else 0.,
                'early_stopped':self.early,'payload_tare_ready':bool(x and x.tare_ready),
                'grasped':bool(x and x.holding),'tare_completed':bool(x and x.tare_ready),
                'phase':x.slip_phase if x and event=='SLIP_DROPPED' else self.expectation.phase,
                'hold_gap_mm':x.hold_gap_mm if x else None,
                'empty_gap_mm':x.empty_gap_mm if x else None,
                'planned_mode':self.planned_expectation.mode.value,'final_mode':self.expectation.mode.value,
                'mode_transitions':list(self.transitions)}
            return self.last_report
        finally:
            self.backend.set_gains(self.kp,self.kd)
            self.backend.set_approach_speed_limit(np.asarray(self.expectation.force_axis),None)
            if hasattr(self.backend,'set_compliance_mode'):self.backend.set_compliance_mode(False)
            self.active=False
