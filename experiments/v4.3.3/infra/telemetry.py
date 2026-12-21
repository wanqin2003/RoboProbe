"""Host-side measurement only. No fields are returned to the policy."""
from pathlib import Path
from types import SimpleNamespace
import time, json, math

def install(ep, job):
    out = Path(job).resolve().parent / ('ep' + str(json.loads(Path(job).read_text())['episode']))
    vanilla = json.loads(Path(job).read_text())['group'] == 'A'
    coarse, fine = ep.OfflineEvaluationV3, ep.Offline500Hz

    class Series(fine):
        def __init__(self,facade,output,nominal,target,receiver):
            super().__init__(facade,output,nominal,target,receiver)
            env = facade.env
            self.sim=env.sim
            robot=env.robots[0]
            self.eef=robot.eef_site_id[robot.arms[0]]
            self.body=self.sim.model.body_name2id(env.env.objects_dict[target].root_body)
            if not math.isclose(float(self.sim.model.opt.timestep),.002,abs_tol=1e-10):
                raise RuntimeError("500 Hz required")
        def __call__(self,stamp,control,physics):
            t=time.perf_counter()
            flags,forces=self.reader.read(stamp,control,physics)
            self.peak=max(self.peak,float(forces['gt_obj_surface_normal_force']))
            self.contacts+=int(flags['gt_obj_surface_contact'])
            self.samples+=1
            row=dict(time_s=float(stamp),control_step=int(control),physics_step=int(physics),
                gt_body_z=float(self.sim.data.body_xpos[self.body,2]),
                gt_eef_z=float(self.sim.data.site_xpos[self.eef,2]),**flags,**forces)
            self.file.write(json.dumps(row)+'\n')
            cost=time.perf_counter()-t
            self.elapsed_s+=cost
            if self.in_solve:self.solve_elapsed_s+=cost
            return {}

    ep.Offline500Hz=Series
    if not vanilla:return

    class Scorer(coarse):
        def __init__(self,env,nominal,target,receiver,**kw):
            super().__init__(env,nominal,target,receiver,**kw)
            from XPolicyLab.policy.Libero_Agent_Lento.force_bridge import native_env
            self.fine=Series(SimpleNamespace(env=env),out,nominal,target,receiver)
            name='step2' if native_env(env).lite_physics else 'step'
            advance=getattr(self.sim,name)
            def post_step(*a,**k):
                value=advance(*a,**k)
                t=time.perf_counter()
                self.fine(self.sim.data.time,self.fine.samples//25,self.fine.samples)
                self.elapsed_s+=time.perf_counter()-t
                return value
            self.restore=(name,advance)
            setattr(self.sim,name,post_step)
        def close(self,output):
            setattr(self.sim,*self.restore)
            self.fine.close(output)
            return super().close(output)
    ep.OfflineEvaluationV3=Scorer
