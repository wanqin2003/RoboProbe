import numpy as np
from pathlib import Path
from XPolicyLab.policy.Libero_Agent_Lento import physical_scene_v4_1 as scene_v41
from XPolicyLab.policy.Libero_Agent_Lento.io_neural_v4_2 import atomic_json
WS=Path(__file__).resolve().parent
def configure(facade,kind,target,receiver,mass,output):
 if kind=='semantic':
  return scene_v41.configure_physical_v41(facade,kind,target,receiver,mass,output=output)
 assert kind=='fragile'
 spec=dict(height_m=.015)
 nominal,meta=scene_v41.configure_physical_v41(facade,'fragile',target,receiver,mass,output=output)
 delta=float(spec['height_m'])-.030
 sim=facade.env.sim;name=meta['hidden_height']['collision_geom'];i=sim.model.geom_name2id(name)
 R=sim.data.geom_xmat[i].reshape(3,3);axis=int(np.argmax(np.abs(R[2])));body=int(sim.model.geom_bodyid[i]);body_R=sim.data.body_xmat[body].reshape(3,3)
 sim.model.geom_size[i,axis]+=delta/(2*abs(R[2,axis]));sim.model.geom_pos[i]+=body_R.T@np.array([0.,0.,delta/2])
 import mujoco
 mujoco.mj_setConst(sim.model._model,mujoco.MjData(sim.model._model));sim.forward()
 cache=__import__('importlib.util').util.spec_from_file_location('diag_collision_cache_r3',WS/'collision_cache_r3.py')
 mod=__import__('importlib.util').util.module_from_spec(cache);cache.loader.exec_module(mod)
 meta['collision_cache_refresh']=mod.refresh_collision_cache(facade,Path(output)/'collision_cache_final')
 meta['hidden_height']['height_m']=float(spec['height_m']);meta['hidden_height']['requested_delta_m']=float(spec['height_m'])
 facade.raw=facade.env.env._get_observations(force_update=True)
 atomic_json(Path(output)/'SCENE_DIAGNOSTIC.json',dict(scene=meta,physical_setup_only=True,online_estimator_fields_excluded=['height_m','GT','native_success']))
 return nominal,meta

