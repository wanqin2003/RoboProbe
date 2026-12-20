"""Refresh derived MuJoCo collision caches after the frozen +30mm setup.

No physical parameter changes. This initialization compatibility operation is
identical for B and D; no cache/GT fields are exposed to an online learner.
"""
from pathlib import Path
import hashlib,xml.etree.ElementTree as ET
import numpy as np
import mujoco

def refresh_collision_cache(facade,output):
    sim=facade.env.sim;m=sim.model._model;output=Path(output);output.mkdir(parents=True,exist_ok=True)
    physical=('geom_size','geom_pos','geom_quat','geom_friction','geom_priority','body_mass','body_inertia','body_pos','body_quat','jnt_range')
    before={n:getattr(m,n).copy() for n in physical};qpos=sim.data.qpos.copy();qvel=sim.data.qvel.copy();stamp=float(sim.data.time)
    # mj_saveLastXML prints only six significant digits and changes tiny
    # rotations. Start from the original exact input instead, and preserve
    # live body/inertial frames at full precision while rebuilding geometry.
    tree=ET.fromstring(sim.model.get_xml());precise=lambda v:' '.join(format(float(x),'.17g') for x in np.atleast_1d(v))
    body_by_name={e.get('name'):e for e in tree.find('worldbody').iter('body')}
    for i in range(1,m.nbody):
        body=body_by_name[m.body(i).name]
        for key in ('euler','axisangle','xyaxes','zaxis'):body.attrib.pop(key,None)
        body.set('pos',precise(m.body_pos[i]));body.set('quat',precise(m.body_quat[i]))
        old_inertial=body.find('inertial')
        if old_inertial is not None:body.remove(old_inertial)
        body.insert(0,ET.Element('inertial',pos=precise(m.body_ipos[i]),quat=precise(m.body_iquat[i]),
            mass=precise(m.body_mass[i]),diaginertia=precise(m.body_inertia[i])))
    geometries={e.get('name'):e for e in tree.find('worldbody').iter('geom')}
    # Only primitive boxes were resized by the frozen OOD setup. Mesh
    # transforms retain their original source input to avoid double-applying
    # MuJoCo's mesh principal-axis transform during recompilation.
    for i in range(m.ngeom):
        if int(m.geom_type[i])!=int(mujoco.mjtGeom.mjGEOM_BOX):continue
        geom=geometries[m.geom(i).name]
        for key in ('euler','axisangle','xyaxes','zaxis','fromto'):geom.attrib.pop(key,None)
        geom.set('size',precise(m.geom_size[i]));geom.set('pos',precise(m.geom_pos[i]));geom.set('quat',precise(m.geom_quat[i]))
    compiled=output/'cache_rebuild_input.xml';compiled.write_text(ET.tostring(tree,encoding='unicode'))
    fresh=mujoco.MjModel.from_xml_path(str(compiled))
    if (m.nq,m.nv,m.ngeom,m.nbody,m.nbvh)!=(fresh.nq,fresh.nv,fresh.ngeom,fresh.nbody,fresh.nbvh):
        raise RuntimeError('Recompiled collision metadata has different topology')
    for i in range(m.ngeom):
        if m.geom(i).name!=fresh.geom(i).name:raise RuntimeError('Recompile changed geometry ordering')
    for name in physical+('body_ipos','body_iquat'):
        a=getattr(m,name);b=getattr(fresh,name)
        same=np.allclose(a,b,rtol=1e-10,atol=1e-10)
        if name.endswith('quat'):same=bool(np.all(np.minimum(np.linalg.norm(a-b,axis=1),np.linalg.norm(a+b,axis=1))<1e-9))
        if not same:
            import json
            delta=np.abs(a-b)
            (output/'PARAMETER_MISMATCH.json').write_text(json.dumps(dict(name=name,maximum_error=float(delta.max()),
                indices=np.argwhere(delta>1e-10)[:20].tolist(),old=a[np.any(delta>1e-10,axis=1)].tolist() if a.ndim>1 else a[delta>1e-10].tolist(),
                new=b[np.any(delta>1e-10,axis=1)].tolist() if b.ndim>1 else b[delta>1e-10].tolist()),indent=2))
            raise RuntimeError('Recompile changed a physical parameter: '+name)
    fields=('geom_aabb','geom_rbound','body_bvhadr','body_bvhnum','bvh_aabb','bvh_child','bvh_depth','bvh_nodeid','mesh_bvhadr','mesh_bvhnum')
    changed={}
    for name in fields:
        old=getattr(m,name);new=getattr(fresh,name)
        if old.shape!=new.shape:raise RuntimeError('Collision cache shape changed: '+name)
        different=not np.array_equal(old,new)
        changed[name]=dict(changed=different,shape=list(old.shape))
        if different:old[:]=new
    mujoco.mj_forward(m,sim.data._data)
    for name,values in before.items():
        if not np.array_equal(getattr(m,name),values):raise RuntimeError('Physical parameter changed during cache refresh: '+name)
    if not np.array_equal(sim.data.qpos,qpos) or not np.array_equal(sim.data.qvel,qvel) or float(sim.data.time)!=stamp:
        raise RuntimeError('Collision cache refresh stepped or altered state')
    return dict(passed=True,operation='Derived geometry/BVH cache rebuild only',physical_parameters_changed=[],
        state_unchanged=True,env_steps=0,fields=changed,compiled_xml_sha256=hashlib.sha256(compiled.read_bytes()).hexdigest())
