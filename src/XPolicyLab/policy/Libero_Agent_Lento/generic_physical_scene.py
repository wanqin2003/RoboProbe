"""Parameterized OOD setup and independent evaluation, never online control."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
import numpy as np
from .force_bridge import ROOT,legacy_view
from .offline_score import score_rows

def configure_scene(facade,target_object,mass_kg,friction_factor):
    import mujoco
    
    from XPolicyLab.tools.force_ood_setup_v3 import set_body_mass
    env=facade.env;sim=env.sim;inner=env.env;nominal=sim.model.get_xml()
    target=inner.objects_dict[target_object];body=sim.model.body_name2id(target.root_body)
    previous=float(sim.model.body_mass[body]);inertia=sim.model.body_inertia[body].copy()
    qpos=sim.data.qpos.copy();qvel=sim.data.qvel.copy()
    scale=set_body_mass(sim.model._model,body,mass_kg)
    robot=env.robots[0];arm=robot.arms[0];names=robot.gripper[arm].contact_geoms
    ids=[sim.model.geom_name2id(n) for n in names];friction=sim.model.geom_friction[ids].copy()
    sim.model.geom_friction[ids,0]*=friction_factor;sim.forward()
    scratch=mujoco.MjModel.from_xml_string(nominal);set_body_mass(scratch,body,mass_kg)
    scratch.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    data=mujoco.MjData(scratch);data.qpos[:]=qpos;data.qvel[:]=0
    dof=int(scratch.jnt_dofadr[scratch.body_jntadr[body]])
    mujoco.mj_forward(scratch,data);g=data.qacc[dof:dof+3].copy()
    data.xfrc_applied[body,:3]=[mass_kg,0,0];mujoco.mj_forward(scratch,data);df=data.qacc[dof:dof+3]-g
    law=bool(np.allclose(g,scratch.opt.gravity,atol=1e-6) and np.allclose(df,[1,0,0],atol=1e-6))
    meta=dict(schema='generic_physical_ood_setup.v1',target_object=target_object,
        mass_before_kg=previous,mass_after_kg=float(sim.model.body_mass[body]),inertia_scale=scale,
        inertia_scaled_proportionally=bool(np.allclose(sim.model.body_inertia[body],inertia*scale,rtol=1e-12)),
        live_state_preserved=bool(np.array_equal(sim.data.qpos,qpos) and np.array_equal(sim.data.qvel,qvel)),
        constants_refreshed_with_scratch_data=True,friction_factor=friction_factor,
        finger_contact_geoms=names,finger_friction_before=friction.tolist(),finger_friction_after=sim.model.geom_friction[ids].tolist(),
        physics_law_selfcheck=dict(passed=law,free_fall_accel=g.tolist(),force_N=mass_kg,force_delta_accel=df.tolist()),
        gt_access_scope='OOD setup and offline scoring only; no handles supplied to the physical belief or slow updater')
    if not law or not meta['inertia_scaled_proportionally'] or not meta['live_state_preserved']:raise RuntimeError('Physical OOD law check failed')
    facade.raw=inner._get_observations(force_update=True)
    return nominal,meta

class GenericStreamEvaluation:
    def __init__(self,env,nominal_xml,target_object,receiver_object):
        
        from XPolicyLab.tools.force_probe_wrapper import ContactTruthReader
        support=[n for n in ('table_collision','floor') if n in env.sim.model.geom_names]
        self.truth=ContactTruthReader(legacy_view(env,nominal_xml),target_object,[receiver_object],support)
        self.receiver=ContactTruthReader(legacy_view(env,nominal_xml),target_object,[receiver_object],[])
        self.sim=env.sim;self.body=self.sim.model.body_name2id(env.env.objects_dict[target_object].root_body)
        robot=env.robots[0];arm=robot.arms[0];self.gqi=robot._ref_gripper_joint_pos_indexes[arm];self.eef=robot.eef_site_id[arm]
        self.initial_body_z=float(self.sim.data.body_xpos[self.body,2]);self.closing=False;self.rows=[];self.elapsed_s=0.
    def after_step(self,action,result):
        t=time.perf_counter()
        if action[-1]>0:self.closing=True
        elif action[-1]<0:self.closing=False
        stamp=float(self.sim.data.time)
        flags,forces=self.truth.read(stamp,len(self.rows),-1);receiver_flags,receiver_forces=self.receiver.read(stamp,len(self.rows),-1)
        gap=self.sim.data.qpos[self.gqi]
        row=dict(time=stamp,control_step=len(self.rows),physics_step=-1,**flags,**forces,
            gt_plate_contact=receiver_flags['gt_obj_surface_contact'],gt_plate_normal_force=receiver_forces['gt_obj_surface_normal_force'],
            gt_body_z=float(self.sim.data.body_xpos[self.body,2]),gt_eef_z=float(self.sim.data.site_xpos[self.eef,2]),
            gt_finger_gap_m=float(gap[0]-gap[1]),closing_command=self.closing)
        self.rows.append(row);self.elapsed_s+=time.perf_counter()-t
    def close(self,output):
        with (Path(output)/'gt_evaluation_only.jsonl').open('x') as f:
            for row in self.rows:f.write(json.dumps(row)+'\n')
        result=score_rows(self.rows,self.initial_body_z);result['gt_receiver_peak_N']=result.pop('gt_plate_peak_N')
        result['receiver_alias_note']='Legacy plate-named columns contain configured receiver contacts; offline only'
        return result
