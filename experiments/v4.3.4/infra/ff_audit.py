"""Post-run diagnosis only. No control changes. Force scaling is evaluated on fixed logged states."""
import json, sys, itertools
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text())

def analyze(p):
    q=read(p/'report.json')
    a=read(p/'MG_FF_AUDIT.json')
    g=9.80665
    mass=read(p/'scene_setup.json')['mass_after_kg']
    assert abs(mass-.30)<1e-9
    w=g*mass
    out=dict(group=q['group'],init=q['init_id'],success=q['success'],mass_kg=mass,weight_N=w,
             free_max_N=a['free_space_force_N_max'],active=a['active_substeps'],
             clipped=a['actuator_clipped_substeps'],macros=[])
    if not out['active']:return out
    with np.load(p/'physics_log.npz',allow_pickle=False) as z:
        tm=z['time'];pos=z['position'][:,2];target=z['target'];mode=z['mode']
    rows=a['rows']
    assert len(rows)==len(tm) and np.max(np.abs(np.array([v['time_s'] for v in rows])-tm))<1e-5
    events=list(map(json.loads,(p/'force_macros.jsonl').open()))
    gt=list(map(json.loads,(p/'offline_gt_500hz.jsonl').open()))
    assert len(gt)==len(rows) and all(v['physics_step']==i and abs(v['time_s']-tm[i])<1e-5 for i,v in enumerate(gt))
    flags=np.array([v['active'] for v in rows])
    assert int(flags.sum())==out['active']
    for i,m in enumerate(events):
        s,e=m['physics_start'],m['physics_end']
        ids=np.flatnonzero(flags[s:e])+s
        if not len(ids):continue
        raw=np.array([rows[k]['force_requested_N'] for k in ids])
        applied=np.array([rows[k]['force_equivalent_applied_N'] for k in ids])
        assert np.allclose(raw,[min(rows[k]['mhat_kg'],1.)*g for k in ids])
        start,end=ids[0],ids[-1]
        chunk=gt[s:e]
        def first(key):
            return next((int(k-s) for k in ids if gt[k][key]), None)
        fx=lambda n:round(float(n),6)
        desc=dict(macro=i+1,event=m['physical']['event_type'],active_ticks=len(ids),total_ticks=e-s,
            phase=m['phase'],active_start_offset=int(start-s),active_end_offset=int(end-s),
            mhat_kg_min=fx(raw.min()/g),mhat_kg_max=fx(raw.max()/g),
            applied_mean_N=fx(applied.mean()),applied_max_N=fx(applied.max()),
            excess_mean_N=fx(applied.mean()-w),excess_max_N=fx(applied.max()-w),
            factor_for_weight=fx(w/raw.mean()),scaled_requested_N=fx(.75*raw.mean()),
            scaled_minus_weight_N=fx(.75*raw.mean()-w),requested_reduction_N=fx(.25*raw.mean()),
            eef_delta_mm=fx((pos[end]-pos[start])*1000),eef_last_200ms_mm=fx((pos[end]-pos[max(start,end-100)])*1000),
            eef_max_rise_mm=fx(np.max(pos[start:end+1]-np.minimum.accumulate(pos[start:end+1]))*1000),
            bowl_delta_mm=fx((gt[end]['gt_body_z']-gt[start]['gt_body_z'])*1000),
            first_surface_tick=first('gt_obj_surface_contact'),gripper_contact_ticks=sum(bool(gt[k]['gt_gripper_obj_contact']) for k in ids),
            support_contact_ticks=sum(bool(gt[k]['gt_obj_surface_contact']) for k in ids),
            subsequent_events=[v['physical']['event_type'] for v in events[i+1:i+4]])
        out['macros'].append(desc)
    assert sum(x['active_ticks'] for x in out['macros'])==out['active']
    return out

if __name__=='__main__':
    data=[]
    for name,root in zip(('old','new'),map(Path,sys.argv[1:])):
        for j in read(root/'matrix.json'):
            if j['task']!='black_bowl' or j['group'] not in ('B+','D-LoRA'):continue
            for n in range(1,5):
                s=root/'streams'/j['id']
                if (s/f'account{n}.json').exists():
                    data.append(dict(version=name,**analyze(s/f'ep{n}')))
    print(json.dumps(data,indent=2,allow_nan=False))
