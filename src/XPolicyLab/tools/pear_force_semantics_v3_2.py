"""Policy-command expectations and qualitative proprioceptive feedback only."""
from __future__ import annotations
import numpy as np
if __package__:
    from .force_detector_v3_2 import Expectation,Mode
else:
    from force_detector_v3_2 import Expectation,Mode


def expectation_for_action(action,base_rotation,*,holding,lifted,interaction_active=False):
    delta=np.asarray(base_rotation)@np.array([action['arm'][key] for key in ('x','y','z')],float)/100.
    phase=('during_lift' if delta[2]>.005 else 'during_descent' if delta[2]<-.005
           else 'during_transit' if np.linalg.norm(delta[:2])>.005 else 'during_hover')
    angular=np.array([action['arm'].get(k,0.) for k in ('roll','pitch','yaw')])
    rotation_dominant=bool(np.linalg.norm(delta)<=.003 and np.linalg.norm(angular)>.02)
    index=int(np.argmax(np.abs(delta)))
    axis=np.zeros(3);axis[index]=-np.sign(delta[index]) if abs(delta[index])>1e-12 else 1.
    force_axis=tuple(float(x) for x in axis)
    if holding and lifted and delta[2]<-.005 and np.linalg.norm(delta[:2])<=1.5*abs(delta[2]):
        return Expectation(Mode.EXPECTED_CONTACT,force_axis,phase=phase,rotation_dominant=rotation_dominant)
    if holding and (not lifted or interaction_active) and index<2 and abs(delta[index])>.005:
        return Expectation(Mode.COMPLIANT_INTERACTION,force_axis,phase=phase,rotation_dominant=rotation_dominant)
    return Expectation(force_axis=force_axis,phase=phase,rotation_dominant=rotation_dominant)


def feedback_text(report):
    if not report:return ''
    event=report.get('event_type','FREE_DONE')
    advice={
        'GRASP_CONFIRMED':'The gripper confirmed a grasp.',
        'GRASP_EMPTY':'The grasp was empty. Open, realign from the images and retry before lifting.',
        'SLIP_DROPPED':'The object slipped out during transport. Motion stopped and the grasp state was cleared. Open, inspect the current images, use a deeper centered grasp and lift slowly; do not continue the empty carry.',
        'CONTACT_CONFIRMED':'Contact along the expected axis was confirmed and motion stopped.',
        'UNEXPECTED_COLLISION':'Motion was interrupted and the arm retreated. Reassess the images before continuing.',
        'NO_CONTACT_TIMEOUT':'Expected support contact was not confirmed. Keep holding and use a small probing motion before release.',
    }.get(event)
    if advice is None:return ''
    vector=report.get('axis');axis='none'
    if isinstance(vector,(tuple,list)) and len(vector)==3 and max(abs(float(x)) for x in vector)>.5:
        i=int(np.argmax(np.abs(vector)));axis=('+' if vector[i]>0 else '-')+'xyz'[i]
    profile=report.get('profile','unknown')
    if profile not in ('unknown','rigid_impulse','soft_ramp'):profile='unknown'
    phase=report.get('phase','')
    stage=f'; phase={phase}' if event=='SLIP_DROPPED' and phase in (
        'during_lift','during_transit','during_hover','during_descent') else ''
    return f'Proprioceptive feedback: event={event}; axis={axis}; profile={profile}{stage}. {advice}'
