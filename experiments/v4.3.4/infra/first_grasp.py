"""Read only completed records. No simulator or controller. All intervals [start, end)."""
from pathlib import Path
import sys, json, hashlib, itertools, collections
import numpy as np

def read(path):
    return json.loads(path.read_text())

def rows(path, end=None):
    with path.open() as f:
        yield from map(json.loads, itertools.islice(f, end))

def close(m):
    v=m['arguments'].get('gripper',0)
    return m['tool']=='set_gripper' and (v=='close' or v==1)

def episode(p):
    q=read(p/'report.json')
    group=q['group']
    m=list(rows(p/'force_macros.jsonl'))
    out=dict(group=group,init=q['init_id'],seed=q['seed'],success=q['success'],
             closes=sum(map(close,m)),first_close=None,
             contact_signals="combined_gripper_object_only")
    if not out["closes"]:
        return out
    i=next(j for j,x in enumerate(m) if close(x))
    c=m[i]
    s,e=c['physics_start'],c['physics_end']
    gt=list(rows(p/'offline_gt_500hz.jsonl',e))
    assert all(v['physics_step']==j for j,v in enumerate(gt)) and len(gt)==e
    def contact(j):
        return bool(gt[j]['gt_gripper_obj_contact'])
    with np.load(p/'physics_log.npz',allow_pickle=False) as z:
        pos=z['position'][:e]
        out['encoder_vs_site_max_mm']=float(np.max(np.abs(pos[:,2]-[v['gt_eef_z'] for v in gt]))*1000)
        assert np.allclose(z['time'][:e], [v['time_s'] for v in gt],atol=1.e-7,rtol=0)
        events=[dict(offset=j-s,event=str(v),gap_mm=float(z['finger_gap'][j])*1000,
                     actual_contact=contact(j)) for j,v in enumerate(z['grasp_event'][s:e],s) if v]
        digest=hashlib.sha256()
        for k in ('position','q','qvel','finger_gap','finger_effort'):
            digest.update(z[k][:e].tobytes())
        out.update(first_close=i+1, steps=c['arguments'].get('steps'),fragile=c['arguments'].get('fragile',False),
                   controls=c['env_end']-c['env_start'],physics_ticks=e-s,mechanical_prefix_sha256=digest.hexdigest(),
                   first_close_begin_mm=(pos[s]*1000).tolist(),first_close_end_mm=(pos[e-1]*1000).tolist(),
                   final_finger_gap_mm=float(z['finger_gap'][e-1])*1000,
                   first_close_result=c['physical']['event_type'],detector_transitions=events,
                   object_contact_ticks=sum(map(contact,range(s,e))),
                   object_contact_before_close=sum(map(contact,range(0,s))),
                   grip_object_peak_N=max(v['gt_gripper_obj_normal_force'] for v in gt[s:e]),
                   bowl_vertical_delta_mm=(gt[e-1]['gt_body_z']-gt[s]['gt_body_z'])*1000,
                   first_collision_macro=next((j+1 for j,y in enumerate(m) if y['physical']['event_type']=='UNEXPECTED_COLLISION'),None))
    if (p/'material_500hz.jsonl').exists():
        clip=[v['i'] for v in rows(p/'material_500hz.jsonl') if v['clipped'] and v['policy_tick']]
        ff=read(p/'MG_FF_AUDIT.json')['rows']
        out.update(clip_through_first=sum(j<e for j in clip),clips_total=len(clip),
                   feedforward_max_through_first_N=max(abs(v['force_requested_N']) for v in ff if v['time_s']<gt[-1]['time_s']+1e-6),
                   feedforward_max_N=max(abs(v['force_requested_N']) for v in ff))
    return out

def main():
    items=[]
    for tag,root in zip(('old','new'),map(Path,sys.argv[1:])):
        for row in read(root/'matrix.json'):
            if row['task']!='black_bowl' or row['group'] not in ('B','B+','D-LoRA'):continue
            for n in range(1,5):
                path=root/'streams'/row['id']/f'ep{n}'
                if not (path.parent/f'account{n}.json').is_file():continue
                items.append(dict(version=tag,**episode(path)))
    print(json.dumps(items,indent=2,allow_nan=False))

if __name__=='__main__':main()
