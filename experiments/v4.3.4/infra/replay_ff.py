"""Controlled CPU replay up to the first gravity-exposed descent. No policy or service calls."""
import os,sys,json,time,hashlib,math
from pathlib import Path
from types import SimpleNamespace as NS
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='osmesa'
def offline(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):raise RuntimeError(event)
sys.addaudithook(offline)
import numpy as np
import episode, settings
from XPolicyLab.tools.force_detector_v3_2 import Expectation
import force_layer_v3_3_wrapper as ff

def load(p):return json.loads(p.read_text())
def lines(p):return list(map(json.loads,p.open()))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def trial(p, folder, scale, macro):
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    r=load(p/'report.json')
    assert r['force_layer']=='v3.3' and r['group'] in ('B+','D-LoRA') and p.name==f"ep{r['episode']}"
    a=settings.episode_spec(NS(streams=folder,ports={'gateway':0}),r['group'],'counterfactual',
                            'black_bowl',r['episode'],r['init_id'],r['seed'])
    a.output=folder
    macros=lines(p/'force_macros.jsonl')[:macro]
    act=lines(p/'env_steps.jsonl')
    cmds=iter(load(p/'commands.json'))
    # Change the scale of this bridge's added force only. MuJoCo gravity and the detector are untouched.
    assert ff.G==9.80665
    ff.G*=scale
    t0=time.monotonic()
    f=episode.RoboProbeFacade(a,folder)
    nominal,scene=episode.configure(f,a.kind,a.target_object,a.receiver_object,a.mass_kg,folder)
    sim=f.env.sim
    bid=sim.model.body_name2id(f.env.env.objects_dict[a.target_object].root_body)
    class Sink(episode.Offline500Hz):
        def __init__(self,*args):
            super().__init__(*args)
            self.xyz=[]
        def __call__(self,*args):
            self.xyz.append((float(sim.data.body_xpos[bid,2]),float(sim.data.body_xmat[bid].reshape(3,3)[2,2])))
            return super().__call__(*args)
    sink=Sink(f,folder,nominal,a.target_object,a.receiver_object)
    b=episode.BudgetBridge(f,folder,nominal,truth_sink=sink)
    f.reset()
    ref=np.load(p/'physics_log.npz',allow_pickle=False)
    def check(end):
        assert end==len(b.scope)==len(b.adapter.rows)
        err={}
        for field in ('position','q','finger_gap','holding','grasp_event','arm_event'):
            u=np.asarray([v[field] for v in b.adapter.rows])
            w=ref[field][:end]
            if field in ('position','q','finger_gap'):
                err[field]=float(np.max(np.abs(w-u)))
                assert err[field]<1e-8,(field,err[field],int(np.argmax(np.abs(w-u))))
            else:assert np.array_equal(w,u),(field,np.flatnonzero(w!=u)[:3])
        return err
    metrics=dict(scale=scale,init=r['init_id'],source=p.parent.name+'/'+p.name,macro=macro,logged_sha256=digest(p/'env_steps.jsonl'))
    try:
        for j,m in enumerate(macros,1):
            if j==macro:
                metrics['prefix_max_error']=check(m['physics_start'])
                assert not any(v['active'] for v in b.ff_rows)
            assert f.steps.count==m['env_start'] and len(b.scope)==m['physics_start'],(j,len(b.scope),m['physics_start'])
            b.current={};b.cell_latched=False
            if m['tool']=='set_gripper':
                c=next(cmds)
                assert c['frame']==len(b.scope)
                if c['state']!='hold':b.latch.event(c['state'],len(b.scope),c['fragile'])
            elif b.latch.holding_fragile and isinstance((v:=m['arguments'].get('gripper')),(int,float)) and v<0:
                b.latch.event('release',len(b.scope))
            b.prepare_motion(m['target_world_m'])
            assert b.current['mode']==m['mode'] and b.current['phase']==m['phase']
            hover=m.get('tare_hover_control_steps',0)
            end=m['env_end']-hover
            for row in act[m['env_start']:end]:
                f.step(np.asarray(row['applied'],dtype=float))
                if b.layer.early:break
            phys=b.layer.finish_macro()
            if hover:
                assert j!=macro
                b.adapter.hold_current_pose()
                b.layer.begin_macro(Expectation(phase='during_hover'))
                for row in act[end:m['env_end']]:
                    f.step(np.asarray(row['applied'],dtype=float))
                    if b.layer.early:break
                extra=b.layer.finish_macro()
                if b.layer.PRIORITY[extra['event_type']]>b.layer.PRIORITY[phys['event_type']]:phys=extra
            b.current=None
            print('macro',j,f.steps.count,len(b.scope),phys['event_type'],flush=True)
            if j<macro or scale==1.:
                assert f.steps.count==m['env_end'] and len(b.scope)==m['physics_end'],(j,f.steps.count,m['env_end'],len(b.scope),m['physics_end'])
                assert phys['event_type']==m['physical']['event_type'],(j,phys['event_type'],m['physical']['event_type'])
        if scale==1.:metrics['full_baseline_max_error']=check(m['physics_end'])
        s=m['physics_start'];e=len(b.scope)
        assert any(q['active'] for q in b.ff_rows[s:e])
        sink.file.flush()
        truth=lines(folder/'offline_gt_500hz.jsonl')[s:e]
        assert len(truth)==e-s
        start=next(k for k,x in enumerate(b.ff_rows[s:e]) if x['active'])
        surf=np.asarray([float(v['gt_obj_surface_normal_force']) for v in truth])
        ids=[k for k,v in enumerate(truth) if k>=start and v['gt_obj_surface_contact']]
        grip=np.asarray([v['gt_gripper_obj_contact'] for v in truth])
        k=ids[0] if ids else len(truth)
        vel=np.array([x['velocity'][2] for x in b.adapter.rows[s:e]])
        down=np.maximum(-vel[start:k]*1000,0)
        angle=np.degrees(np.arccos(np.clip(np.asarray(sink.xyz[s:e])[:,1],-1,1)))
        metrics.update(event=phys['event_type'],ticks=e-s,reference_ticks=m['physics_end']-s,
            contact_first_tick=k if ids else None,contact_ticks=len(ids),p95_mm_s=float(np.percentile(down,95)) if len(down) else None,
            impact_N=float(surf[k]) if ids else None,peak_N=float(surf[start:].max()),
            peak_gripper_N=max(v['gt_gripper_obj_normal_force'] for v in truth),
            final_grip_contact=bool(grip[-1]),grip_contact_ticks=int(grip.sum()),max_tilt_deg=float(angle.max()),
            begin_tilt_deg=float(angle[0]),end_tilt_deg=float(angle[-1]),applied_max_N=max(v['force_equivalent_applied_N'] for v in b.ff_rows[s:e]),
            elapsed_s=time.monotonic()-t0,reference_event=m['physical']['event_type'])
        if scale==1.:
            import itertools
            dst=np.asarray([v['gt_obj_surface_normal_force'] for v in map(json.loads,itertools.islice((p/'offline_gt_500hz.jsonl').open(),s,e))])
            metrics['baseline_force_error_N']=float(np.max(np.abs(surf-dst)))
            assert metrics['baseline_force_error_N']<1e-5
        print(json.dumps(metrics),flush=True)
    finally:
        sink.file.close()
        f.close()
    (folder/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    trial(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]))
