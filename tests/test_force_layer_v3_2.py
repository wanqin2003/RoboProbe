"""Principle-level v3.2 tests; synthetic fixtures are not evaluation episodes."""
from dataclasses import replace,fields
import numpy as np

from XPolicyLab.tools.force_detector_v3_2 import ForceDetectorV3,ProprioSample,Expectation,Mode
from XPolicyLab.tools.active_force_layer_v3_2 import ActiveForceLayer
from XPolicyLab.tools.pear_force_semantics_v3_2 import expectation_for_action,feedback_text


def sample(t,**changes):
    x=ProprioSample(t,np.zeros(7),np.zeros(7),np.zeros(7),np.eye(7),np.zeros(7),
        np.eye(3,7),np.zeros(3),np.zeros(3),np.zeros(3),.02,np.zeros(2),np.ones(2)*3,False)
    return replace(x,**changes)

def detector():return ForceDetectorV3(.002,-np.ones(7)*3,np.ones(7)*3,empty_gap=.001)

class Backend:
    def __init__(self):
        self.kp=np.ones(6)*150.;self.kd=np.ones(6)*25.;self.speed=None;self.holds=0;self.retreats=[];self.compliant=False
    def get_gains(self):return self.kp.copy(),self.kd.copy()
    def set_gains(self,kp,kd):self.kp[:]=kp;self.kd[:]=kd
    def set_approach_speed_limit(self,axis,speed):self.speed=speed
    def set_compliance_mode(self,active):self.compliant=active
    def hold_current_pose(self):self.holds+=1
    def retreat(self,direction,distance,detector):self.retreats.append((direction,distance))


def test_nominal_passive_cancels_internal_load_without_erasing_external_load():
    d=detector();passive=np.array([0.,0.,-20.,0.,0.,0.,0.])
    for i in range(200):
        x=d.update(sample(i*.002,motor_torque=-passive,nominal_passive=passive,
            target_position=np.array([0.,0.,.1])))
        assert not x.arm_event
    assert np.linalg.norm(x.r_gmo)<1e-10
    external=np.array([0.,0.,-10.,0.,0.,0.,0.]);events=[]
    for i in range(200,500):
        x=d.update(sample(i*.002,motor_torque=-passive+external,nominal_passive=passive,
            target_position=np.array([0.,0.,.1])))
        if x.arm_event:events.append(x.arm_event)
    assert events==['UNEXPECTED_COLLISION']


def test_rotation_progress_overrides_small_translation_and_still_detects_blocked_rotation():
    d=detector();e=Expectation(rotation_dominant=True)
    target=np.array([0.,0.,np.sin(1.),np.cos(1.)]);events=[]
    for i in range(200):
        angle=.002*i;q=np.array([0.,0.,np.sin(angle/2),np.cos(angle/2)])
        x=d.update(sample(i*.002,motor_torque=np.ones(7)*-8,target_position=np.ones(3)*.1,
            ee_quaternion=q,command_quaternion=target,ee_angular_velocity=np.array([0.,0.,1.])),e)
        assert x.stall_index==0 and not x.arm_event
    for i in range(200,250):
        x=d.update(sample(i*.002,motor_torque=np.ones(7)*-8,target_position=np.ones(3)*.1,
            ee_quaternion=q,command_quaternion=target,ee_angular_velocity=np.zeros(3)),e)
        if x.arm_event:events.append(x.arm_event)
    assert events==['UNEXPECTED_COLLISION']


def test_terminal_band_restores_fast_free_descent_and_global_contact_gains():
    b=Backend();l=ActiveForceLayer(detector(),b)
    l.begin_macro(Expectation(Mode.EXPECTED_CONTACT),target_position=np.array([0.,0.,.03]))
    l.prepare_motion(np.array([0.,0.,.30]))
    assert l.expectation.mode==Mode.FREE_SPACE and b.speed is None and b.kp[2]==150
    l.prepare_motion(np.array([0.,0.,.099]))
    assert l.expectation.mode==Mode.EXPECTED_CONTACT and b.speed==.03 and b.kp[2]==52.5
    assert np.isclose(b.kd[2],25*np.sqrt(.35))
    l.finish_macro();assert b.kp[2]==150 and b.speed is None


def test_early_proprioceptive_surface_can_confirm_before_overdeep_command_band():
    d=detector();b=Backend();l=ActiveForceLayer(d,b)
    l.begin_macro(Expectation(Mode.EXPECTED_CONTACT),target_position=np.array([0.,0.,-1.]))
    for i in range(200):
        torque=np.array([0.,0.,-8.,0.,0.,0.,0.]) if i>10 else np.zeros(7)
        if l.observe(sample(i*.002,motor_torque=torque,target_position=np.array([0.,0.,-.05]),
            ee_velocity=np.array([0.,0.,-.03]),closing=True)):break
    report=l.finish_macro()
    assert report['event_type']=='CONTACT_CONFIRMED' and report['early_stopped']
    assert report['mode_transitions'][0]['reason']=='proprioceptive_contact_candidate'
    assert not b.retreats


def test_horizontal_smooth_resistance_allowed_but_true_jam_and_lateral_hit_stop():
    e=Expectation(Mode.COMPLIANT_INTERACTION,(0.,1.,0.))
    for kind in ['smooth','jam','lateral']:
        d=detector();events=[]
        for i in range(700):
            moving=kind!='jam'
            pos=np.array([0.,-.01*i*.002 if moving else 0.,0.])
            torque=np.array([-15. if kind=='lateral' else 0.,-12.,0.,0.,0.,0.,0.]) if i>5 else np.zeros(7)
            x=d.update(sample(i*.002,motor_torque=torque,ee_position=pos,
                ee_velocity=np.array([0.,-.01 if moving else 0.,0.]),target_position=np.array([0.,-.1,0.])),e)
            if x.arm_event:events.append(i*.002);break
        if kind=='smooth':assert not events
        elif kind=='jam':assert events and .30<=events[0]<.40
        else:assert events and events[0]<.30


def test_axes_follow_world_command_and_compliant_interaction_has_no_fixed_vertical_axis():
    def action(x=0,y=0,z=0,yaw=0):return {'arm':dict(x=x,y=y,z=z,roll=0,pitch=0,yaw=yaw)}
    y=expectation_for_action(action(y=-10),np.eye(3),holding=True,lifted=False)
    assert y.mode==Mode.COMPLIANT_INTERACTION and y.force_axis==(0.,1.,0.)
    x=expectation_for_action(action(x=10),np.eye(3),holding=True,lifted=False)
    assert x.force_axis==(-1.,0.,0.)
    r=expectation_for_action(action(yaw=1.57),np.eye(3),holding=False,lifted=False)
    assert r.rotation_dominant and r.mode==Mode.FREE_SPACE
    assert 'axis=+y' in feedback_text({'event_type':'CONTACT_CONFIRMED','axis':[0.,1.,0.]})


def test_boundary_is_proprioceptive_and_nominal_only():
    assert not any(any(s in f.name for s in ['gt_','constraint','ncon','cfrc']) for f in fields(ProprioSample))


def test_known_sample_latency_aligns_contact_force_without_lowering_two_newton_threshold():
    # The signal is indexed at the start of an interval, the decision at its
    # end. Exactly one known sample of linear-force progress is predicted.
    for latency in [0.,.002]:
        d=detector();last=None
        for i in range(50):
            x=d.update(sample(i*.002,motor_torque=np.array([0.,0.,-4.,0.,0.,0.,0.]),
                target_position=np.array([0.,0.,-.1]),observation_latency_s=latency),
                Expectation(Mode.EXPECTED_CONTACT))
            if x.arm_event:last=i;break
        if latency==0.:uncompensated=last
        else:assert last is not None and last<=uncompensated
    assert d.config.contact_force_N==2. and d.config.contact_dwell_s==.006


def test_contact_direction_uses_macro_intent_rather_than_osc_compensation_offset():
    d=detector();found=False
    for i in range(250):
        x=d.update(sample(i*.002,motor_torque=np.array([0.,0.,-8.,0.,0.,0.,0.]),
            target_position=np.array([0.,0.,.01]),command_target_position=np.array([0.,0.,-.1])),
            Expectation(Mode.EXPECTED_CONTACT))
        found|=x.arm_event=='CONTACT_CONFIRMED'
    assert found


def test_staged_controller_brakes_at_entry_waypoint_then_keeps_original_final_target():
    from types import SimpleNamespace
    from XPolicyLab.tools.contact_motion_controller_v3_2 import make_contact_controller
    class Native:
        def __init__(self):self.pos_target=np.array([0.,0.,.03]);self.answer=None
        def _arm_offsets(self):return self.pos_target.copy()
        def _step_outcome(self):return self.answer
    backend=Backend();layer=ActiveForceLayer(detector(),backend)
    layer.begin_macro(Expectation(Mode.EXPECTED_CONTACT),target_position=np.array([0.,0.,.03]))
    adapter=SimpleNamespace(layer=layer,approach_speed=None,compliance_active=False)
    controller=make_contact_controller(Native,adapter)()
    np.testing.assert_allclose(controller._arm_offsets(),[0.,0.,.10])
    controller.answer='reached'
    assert controller._step_outcome() is None
    assert layer.expectation.mode==Mode.EXPECTED_CONTACT
    np.testing.assert_allclose(controller.pos_target,[0.,0.,.03])
