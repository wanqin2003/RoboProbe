"""OOD construction and write-only scoring. Never imported by an estimator."""
from __future__ import annotations
from copy import deepcopy
import numpy as np
from .generic_physical_scene_v2_1 import configure_scene,UnifiedStreamEvaluation

def scene_object(env,name):
    inner=env.env
    return {**inner.objects_dict,**inner.fixtures_dict}[name]

def bounds(sim,names):
    low=[];high=[]
    for name in names:
        i=sim.model.geom_name2id(name);R=sim.data.geom_xmat[i].reshape(3,3);a=sim.model._model.geom_aabb[i]
        center=sim.data.geom_xpos[i]+R@a[:3];half=np.abs(R)@a[3:]
        low.append(center-half);high.append(center+half)
    return np.min(low,axis=0),np.max(high,axis=0)

def projection_bias(facade,bias):
    bias=np.asarray(bias,float);original=facade._rpc['env.get_camera_meta']
    def biased(*args,**kwargs):
        metadata=deepcopy(original(*args,**kwargs))
        matrix=np.asarray(metadata['extrinsic_cam2world'],float).copy();matrix[:3,3]+=bias
        metadata['extrinsic_cam2world']=matrix.tolist()
        return metadata
    facade._rpc['env.get_camera_meta']=biased
    return dict(world_projection_translation_m=bias.tolist(),rgb_depth_pixels_modified=False)

def configure_v3(facade,kind,target,receiver,mass,*,pad_mu=.20):
    # These are independent experimental controls, never estimator labels.
    factor=.10 if kind=='continuous' else (.35 if kind=='semantic' else 1.)
    nominal,meta=configure_scene(facade,target,mass,factor);sim=facade.env.sim
    if kind=='continuous':
        robot=facade.env.robots[0];gripper=robot.gripper[robot.arms[0]]
        names=list(dict.fromkeys(gripper.important_geoms['left_finger']+gripper.important_geoms['right_finger']))
        ids=[sim.model.geom_name2id(n) for n in names]
        target_ids=[sim.model.geom_name2id(n) for n in scene_object(facade.env,target).contact_geoms]
        # Equal-priority MuJoCo mixes sliding friction by max(). A high-friction
        # object would defeat a pad-only reduction. Explicit pad priority is an
        # OOD setup parameter; detector/control parameters are untouched.
        priority=int(max(sim.model.geom_priority[target_ids]))+1
        sim.model.geom_friction[ids,0]=pad_mu;sim.model.geom_priority[ids]=priority
        meta['true_friction']=dict(requested_effective_mu=pad_mu,finger_geoms=names,
            finger_priority=priority,target_priorities=sim.model.geom_priority[target_ids].tolist(),
            target_sliding_mu=sim.model.geom_friction[target_ids,0].tolist(),
            mechanism='Higher finger priority prevents max(object_mu,pad_mu) from defeating the OOD',
            runtime_contact_friction_must_be_verified=True)
        meta['projection']=projection_bias(facade,[.025,0,0])
    elif kind=='fragile':
        obj=scene_object(facade.env,receiver);candidates=[]
        for name in obj.contact_geoms:
            i=sim.model.geom_name2id(name);R=sim.data.geom_xmat[i].reshape(3,3)
            axis=int(np.argmax(np.abs(R[2])))
            if sim.model.geom_type[i]!=6 or abs(R[2,axis])<.999:continue
            # Horizontal box top with a sufficiently broad footprint.
            half=np.abs(R)@sim.model.geom_size[i]
            if min(half[:2])>.025 and half[2]<.020:candidates.append((sim.data.geom_xpos[i,2]+half[2],i,axis))
        if not candidates:raise RuntimeError('No horizontal collision-only receiver surface for hidden-height OOD')
        _,i,axis=max(candidates)
        if sim.model.geom_group[i]!=0:raise RuntimeError('Receiver surface is visual geometry; refusing visible height injection')
        # Extend the collision slab upward without moving the bottom or any
        # visual geometry. Bodies/state and camera pixels remain unchanged.
        R=sim.data.geom_xmat[i].reshape(3,3);body=int(sim.model.geom_bodyid[i])
        body_R=sim.data.body_xmat[body].reshape(3,3)
        sim.model.geom_size[i,axis]+=.015/abs(R[2,axis]);sim.model.geom_pos[i]+=body_R.T@np.array([0,0,.015])
        import mujoco
        mujoco.mj_setConst(sim.model._model,mujoco.MjData(sim.model._model))
        meta['hidden_height']=dict(collision_geom=sim.model.geom_id2name(i),height_m=.030,fragile_limit_N=10.,
            visual_geometries_unchanged=True)
    elif kind!='semantic':raise ValueError('Unregistered experimental kind')
    sim.forward();facade.raw=facade.env.env._get_observations(force_update=True)
    meta['schema']='physical_scene.v3';meta['kind']=kind
    return nominal,meta

class OfflineEvaluationV3(UnifiedStreamEvaluation):
    def __init__(self,*args,fragile=False,**kwargs):
        super().__init__(*args,**kwargs);self.fragile=fragile
    def close(self,output):
        report=super().close(output)
        report['fragile_failure']=bool(self.fragile and report['gt_receiver_peak_N']>10.)
        return report
