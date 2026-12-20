"""Executed RPC order is authoritative, including calls in control flow."""
import json,ast
from pathlib import Path
from contextlib import contextmanager
from runtime_lineage_v4_3 import RuntimeLineageRecorder
from XPolicyLab.policy.Libero_Agent_Lento import slow_ttt_v3 as slow, slow_lora_ttt_v2_1 as pair
from XPolicyLab.policy.Libero_Agent_Lento.attribution_gate_v3 import semantic_affordance
from XPolicyLab.policy.Libero_Agent_Lento.cooldown432 import cooldown_decision
from material_prompt import normalize
from XPolicyLab.policy.Libero_Agent_Lento.io_neural_v4_2 import atomic_json,append_json

def lineage(records):
    pose=None;grounds=[];result=[]
    for i,x in enumerate(records):
        tool=x['tool'];a=x['arguments'];q=x['query']
        link=dict(query=q,cell=x['cell'],call=x['call'],call_index=i,source_tool=tool) if q else None
        if tool=='ground':
            if link and x['result_pose']:grounds.append((link,x['result_pose']))
        if tool=='move_pose':
            pose=link
            target=a.get('target',a)
            if isinstance(target,dict):
                xyz=next((target[k] for k in ('xyz','world_xyz','position') if k in target),None)
            else:xyz=target
            if not pose and xyz is not None:
                matches=[g for g,r in grounds if r['xyz_m']==xyz]
                if len(matches)==1:pose=matches[0]
        result.append(dict(**x,ancestor=pose if tool in pair.PHYSICAL else link))
    return result

def record(directory,number,buffer):
    directory=Path(directory)
    source=pair.rows(directory/'runtime.jsonl')
    actual=[c for c in pair.rows(directory/'code_policy/calls.jsonl') if c['tool'] in RuntimeLineageRecorder.TOOLS]
    fields=lambda r:(r['cell'],r['call'],r['tool'],r['arguments'])
    if not source or list(map(fields,source))!=list(map(fields,actual)):
        raise ValueError('Live tool trace disagrees with executor')
    if any(r['sequence']!=j for j,r in enumerate(source,1)):
        raise ValueError('Invalid runtime invocation order')
    trace=lineage(source);pair.clean(trace)
    atomic_json(directory/'LINEAGE.json',trace)
    physical=[x for x in trace if x['tool'] in pair.PHYSICAL]
    macros=pair.rows(directory/'force_macros.jsonl')
    if len(macros)!=len(physical):raise ValueError('Unmatched physical receipt')
    seq=[]
    for j,(m,c) in enumerate(zip(macros,physical)):
        native=normalize(c['arguments'])[0] if c['tool']=='set_gripper' else c['arguments']
        if (m['tool'],m['arguments'])!=(c['tool'],native):
            raise ValueError('Physical command mismatch')
        if c.get('event') is not None and c['event']!=m['physical']['event_type']:
            raise ValueError('Physical event mismatch')
        e=m['physical'];kind=e['event_type']
        stable=bool(e.get('grasped') and e.get('payload_tare_ready') and not e['early_stopped'] and m['phase']=='during_lift')
        item=dict(episode=number,macro_index=j,event=kind,raw_force_event=kind,stable_lift_tare=stable,phase=m['phase'],
              tared_payload_kg_est=e.get('tared_payload_kg_est'),
              action=dict(tool=c['tool'],requested=c['arguments']))
        pair.clean(item);seq.append(item);append_json(directory/'ttt_updates.jsonl',item)
    append_json(buffer,dict(episode=number,sequence=seq))
    return trace

original_fragment=pair.code_fragment
def fragment(code,calls,first,last):
    # Keep the authentic statement text for straight calls. For non-linear
    # cells serialize only the actual ordered invocations with resolved values.
    if not any(isinstance(x,(ast.If,ast.IfExp,ast.For,ast.While,ast.Try,ast.FunctionDef,ast.With,ast.comprehension,ast.BoolOp,ast.Match,ast.Lambda)) for x in ast.walk(ast.parse(code))):
        try:return original_fragment(code,calls,first,last)
        except ValueError:pass
    text=''.join("robo."+c['tool']+"(**"+repr(c['arguments'])+")\n" for c in calls[first:last+1])
    ast.parse(text)
    return text,dict(runtime_projection=True,source_call_ordinals=[first,last])

class Builder(pair.PhysicsVerifiedPairBuilderV21):
    def build(self,episode,experience_path,episode_output,output):
        trace=record(episode_output,episode,experience_path)
        res=super().build(episode,experience_path,episode_output,output)
        if res['status']=='ready':
            path=Path(res['path']);sample=json.loads(path.read_text())
            physical=[r for r in trace if r['tool'] in pair.PHYSICAL]
            links={side:physical[sample['slice'][side+'_start']]['ancestor'] for side in ['negative','positive']}
            sample['executed_lineage']=links;pair.clean(sample);atomic_json(path,sample)
        return res

def decide(sample,control,signals,*,pair_new,geometry_update=None):
    pair.clean([sample,control,signals])
    cd=cooldown_decision(control,signals,sample is not None,pair_new)
    if cd['skip']:
        status='skipped_cooldown' if cd['stable'] else 'skipped_no_new_pair'
        return dict(route='silent',status=status,reason=cd['reason'],cooldown=cd)
    links=sample['executed_lineage']
    a,b=[semantic_affordance((links[x] or {}).get('query','')) for x in ['negative','positive']]
    if sample['evidence']['surprise']!='SLIP_DROPPED' and a!=b and 'unknown' not in (a,b):
        return dict(route='slow_candidate',status='discrete_affordance_recovery',reason='executed change with stable lift',lineage=links)
    return dict(route='silent',status='skipped_attribution',reason='no verified discrete change',lineage=links)

@contextmanager
def extensions():
    old=slow.PhysicsVerifiedPairBuilderV21,slow.decide_attribution,slow.write,pair.code_fragment
    slow.PhysicsVerifiedPairBuilderV21,slow.decide_attribution,slow.write,pair.code_fragment=Builder,decide,atomic_json,fragment
    try:yield
    finally:slow.PhysicsVerifiedPairBuilderV21,slow.decide_attribution,slow.write,pair.code_fragment=old
