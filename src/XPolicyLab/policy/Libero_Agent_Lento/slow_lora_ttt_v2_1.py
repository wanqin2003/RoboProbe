"""Causal, time-exclusive physical recovery supervision. No simulator imports."""
from __future__ import annotations
import ast
from dataclasses import asdict
import hashlib,json,time,urllib.request
from pathlib import Path
from .slow_lora_ttt import rows,write,assert_no_gt,same_real_program,compact_request
from .slow_lora_ttt_v2 import ConfigV2,full_request

CORE=frozenset(('ground','move_pose','move_delta','set_gripper','finish'))
PHYSICAL=frozenset(('move_pose','move_delta','set_gripper'))
SURPRISE=frozenset(('GRASP_EMPTY','UNEXPECTED_COLLISION','SLIP_DROPPED'))
CPU_URL=None

def clean(data):
    assert_no_gt(data)
    if isinstance(data,dict):
        if 'native_success' in data:raise ValueError('Native success is not an online supervision input')
        for v in data.values():clean(v)
    elif isinstance(data,(list,tuple)):
        for v in data:clean(v)

def event(row):return row.get('raw_force_event') or row.get('event')

def macro_index(row,physical):
    index=row.get('macro_index',row.get('sequence',0)-1)
    if not 0<=index<len(physical):raise ValueError('Physical macro index is missing')
    call=physical[index][1]
    if (call['tool'],call['arguments'])!=(row['action']['tool'],row['action']['requested']):
        raise ValueError('Physical receipt does not align with the real command')
    return index

def is_close(call):
    from .cooldown432 import grip
    g=grip(call['tool'],call['arguments'])
    return isinstance(g,(int,float)) and g>0

def is_open(call):
    from .cooldown432 import grip
    g=grip(call['tool'],call['arguments'])
    return isinstance(g,(int,float)) and g<0

def causal_anchor(physical,bad,kind):
    # Empty/slip credit includes the positioning decision preceding the last
    # close; collision credit includes the actual motion into the obstacle.
    limit=bad
    if kind in ('GRASP_EMPTY','SLIP_DROPPED'):
        closes=[i for i in range(bad+1) if is_close(physical[i][1])]
        if closes:limit=closes[-1]
    poses=[i for i in range(limit+1) if physical[i][1]['tool']=='move_pose']
    if poses:return poses[-1]
    motions=[i for i in range(limit+1) if physical[i][1]['tool']=='move_delta']
    return motions[-1] if motions else limit

def select_window(sequences,physical):
    for seq_number,seq in enumerate(sequences):
        aligned=[macro_index(r,physical) for r in seq]
        for bad_pos,bad_row in enumerate(seq):
            if event(bad_row) not in SURPRISE:continue
            bad=aligned[bad_pos];neg_start=causal_anchor(physical,bad,event(bad_row))
            neg_end_cell=physical[bad][1]['cell']
            for end_pos in range(bad_pos+1,len(seq)):
                if not seq[end_pos].get('stable_lift_tare'):continue
                confirmations=[i for i in range(bad_pos+1,end_pos+1) if event(seq[i])=='GRASP_CONFIRMED']
                if not confirmations:continue
                good_pos=confirmations[-1];good=aligned[good_pos];end=aligned[end_pos]
                if good<=bad or end<good:continue
                # A later empty/slip/collision or release invalidates that
                # grasp as the positive segment even if a later tare exists.
                if any(event(seq[i]) in SURPRISE for i in range(good_pos,end_pos+1)):continue
                if any(is_open(physical[i][1]) for i in range(good+1,end+1)):continue
                failures=[aligned[i] for i in range(bad_pos,good_pos) if event(seq[i]) in SURPRISE]
                boundary=max(failures)
                approaches=[i for i in range(boundary+1,good) if physical[i][1]['tool']=='move_pose']
                if approaches:start=approaches[-1]
                else:
                    motions=[i for i in range(boundary+1,good) if physical[i][1]['tool']=='move_delta']
                    start=motions[0] if motions else good
                if physical[start][1]['cell']<=neg_end_cell:continue
                return dict(sequence=seq_number,bad_row=bad_pos,good_row=good_pos,stable_row=end_pos,
                    negative_start=neg_start,negative_end=bad,positive_start=start,positive_end=end,
                    surprise=event(bad_row))
    return None

def robot_calls(statement):
    return [n for n in ast.walk(statement) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
        and isinstance(n.func.value,ast.Name) and n.func.value.id=='robo' and n.func.attr in CORE]

def map_programs(episode,calls):
    files=list(Path(episode).glob('trajectories/*/planners.jsonl'))
    if len(files)!=1:raise ValueError('Exactly one real planner dialogue is required')
    planners=rows(files[0]);mapping={};cursor=0
    for cell in sorted({c['cell'] for c in calls}):
        accepted=(Path(episode)/f'code_policy/cell_{cell:06d}.py').read_text()
        for i in range(cursor,len(planners)):
            codes=[]
            for tool in planners[i].get('tool_calls',[]):
                if tool['name']!='python':continue
                value=tool['arguments']['data'];value=json.loads(value) if isinstance(value,str) else value
                codes.append(value['code'])
            found=next((code for code in codes if same_real_program(accepted,code)),None)
            if found is not None:
                mapping[cell]=(planners[i],found);cursor=i+1;break
        else:raise ValueError('Accepted cell has no exact original model output')
    return files[0],mapping

def code_fragment(code,cell_calls,first,last):
    tree=ast.parse(code);positions=[]
    for i,statement in enumerate(tree.body):
        apis=robot_calls(statement)
        if not apis:continue
        if len(apis)!=1 or isinstance(statement,(ast.If,ast.For,ast.While,ast.Try,ast.FunctionDef,ast.ClassDef,ast.With)):
            raise ValueError('Ambiguous non-linear cell cannot be safely sliced')
        positions.append((i,apis[0].func.attr))
    if len(positions)<len(cell_calls):raise ValueError('Runtime has more calls than the emitted straight-line program')
    for (_,tool),call in zip(positions,cell_calls):
        if tool!=call['tool']:raise ValueError('Source call order and execution order differ')
    lo=positions[first][0];hi=positions[last][0]
    # Preserve real non-API setup preceding the first selected call, without
    # copying any earlier unselected primitive into the fragment.
    previous=positions[first-1][0]+1 if first else 0
    prefix=tree.body[previous:lo]
    if prefix:lo=previous
    begin=tree.body[lo].lineno;end=tree.body[hi].end_lineno
    fragment='\n'.join(code.splitlines()[begin-1:end])+'\n';ast.parse(fragment)
    return fragment,dict(source_lines=[begin,end],source_call_ordinals=[first,last])

def program_contained(negative,positive):
    a=[ast.dump(s,include_attributes=False) for s in ast.parse(negative).body]
    b=[ast.dump(s,include_attributes=False) for s in ast.parse(positive).body]
    return bool(negative.strip() in positive.strip() or any(b[i:i+len(a)]==a for i in range(len(b)-len(a)+1)))

class PhysicsVerifiedPairBuilderV21:
    def build(self,episode,experience_path,episode_output,output):
        start=time.perf_counter();episode_output=Path(episode_output);output=Path(output)
        experiences=[r for r in rows(experience_path) if r['episode']==episode]
        for r in experiences:clean(r)
        calls=[dict(tool=r['tool'],arguments=r['arguments'],cell=r['cell']) for r in rows(episode_output/'code_policy/calls.jsonl') if r['tool'] in CORE]
        physical=[(i,c) for i,c in enumerate(calls) if c['tool'] in PHYSICAL]
        sequences=[r['sequence'] for r in experiences]
        if not any(event(r) in SURPRISE for seq in sequences for r in seq):
            return dict(status='skipped',reason='no_physical_surprise',elapsed_s=time.perf_counter()-start)
        window=select_window(sequences,physical)
        if window is None:return dict(status='skipped',reason='no_time_exclusive_clean_grasp_tare_recovery',elapsed_s=time.perf_counter()-start)
        planner_file,mapping=map_programs(episode_output,calls)
        def block(first_macro,last_macro):
            first=physical[first_macro][0];last=physical[last_macro][0]
            # Include an actual ground dependency immediately before the
            # chosen pose, if present in the same decision cell.
            cell=calls[first]['cell']
            earlier=[i for i in range(first) if calls[i]['cell']==cell and calls[i]['tool']=='ground']
            if earlier:first=earlier[-1]
            cells=list(dict.fromkeys(calls[i]['cell'] for i in range(first,last+1)))
            pieces=[];chunks=[]
            for cell in cells:
                indices=[i for i,c in enumerate(calls) if c['cell']==cell]
                selected=[i for i in indices if first<=i<=last]
                fragment,audit=code_fragment(mapping[cell][1],[calls[i] for i in indices],indices.index(selected[0]),indices.index(selected[-1]))
                pieces.append(fragment.rstrip());chunks.append(dict(cell=cell,planner=mapping[cell][0]['planner_id'],
                    full_call_indices=[selected[0],selected[-1]],sha256=hashlib.sha256(fragment.encode()).hexdigest(),**audit))
            return '\n'.join(pieces)+'\n',cells,chunks,[first,last]
        negative,ncells,nchunks,nindices=block(window['negative_start'],window['negative_end'])
        positive,pcells,pchunks,pindices=block(window['positive_start'],window['positive_end'])
        assert max(ncells)<min(pcells) and not set(ncells)&set(pcells),'Positive and negative cells overlap'
        assert nindices[1]<pindices[0],'Executed action ranges overlap'
        assert window['negative_end']<window['positive_start'],'Physical macro ranges overlap'
        output.mkdir(exist_ok=False,parents=True)
        slice_audit=dict(**window,negative_cells=ncells,positive_cells=pcells,negative_call_range=nindices,positive_call_range=pindices,
            negative_chunks=nchunks,positive_chunks=pchunks,cell_exclusive=True,step_exclusive=True,
            failed_recovery_blocks_excluded=True)
        macros=rows(episode_output/'force_macros.jsonl')
        if macros:
            if len(macros)!=len(physical):raise ValueError('Force macro log and primitive log have different lengths')
            nr=[int(macros[window['negative_start']]['env_start'])+1,int(macros[window['negative_end']]['env_end'])]
            pr=[int(macros[window['positive_start']]['env_start'])+1,int(macros[window['positive_end']]['env_end'])]
            assert nr[1]<pr[0],'Audited environment steps overlap'
            slice_audit.update(negative_env_steps=nr,positive_env_steps=pr,env_step_exclusive=True)
        if program_contained(negative,positive):
            write(output/'SLICER_SKIPPED.json',dict(reason='negative_program_contained_in_positive',slice=slice_audit))
            return dict(status='skipped_no_divergence',reason='negative_program_contained_in_positive',slice=slice_audit,elapsed_s=time.perf_counter()-start)
        assert not program_contained(negative,positive),'Negative program is contained in positive program'
        request=mapping[ncells[0]][0]
        _,tools,images,context=compact_request(request['request']['data'],planner_file.parent,output)
        messages,alignment=full_request(request['request']['data'],planner_file.parent,images)
        context['history_and_state_table_removed']=False
        sample=dict(schema='dual_ttt.causal_time_exclusive_pair.v2.1',episode=episode,messages=messages,tools=tools,images=images,
            positive_code=positive,negative_code=negative,enable_thinking=False,context=context,context_alignment=alignment,
            provenance=dict(experience_path=str(experience_path),planner_file=str(planner_file),
                negative_planner=request['planner_id'],negative_cell=physical[window['negative_end']][1]['cell'],
                negative_context_cell=ncells[0],negative_cells=ncells,positive_cells=pcells,
                positive_planners=[mapping[c][0]['planner_id'] for c in pcells]),
            slice=slice_audit,evidence=dict(surprise=window['surprise'],grasp_confirmed=True,stable_lift_tare=True,
                proprio_sequence=sequences[window['sequence']],reads_gt=False))
        clean(sample);write(output/'sample.json',sample)
        return dict(status='ready',path=str(output/'sample.json'),slice=slice_audit,context_alignment=alignment,elapsed_s=time.perf_counter()-start)

def cpu_precheck(sample,output,timeout=180):
    req=urllib.request.Request(CPU_URL+'/precheck',data=json.dumps(dict(sample=str(sample),output=str(output))).encode(),
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)

def pre_worker_status(precheck):
    return 'ready' if precheck['divergent_neg_tokens']>0 and precheck.get('ready',True) else 'skipped_no_divergence'

