#!/usr/bin/env python3
"""Offline one-way reduction. No simulator, policy, network or worker imports."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import statistics
import struct
from collections import Counter, defaultdict
from pathlib import Path

import ast
import zipfile

GROUPS = ('A', 'B', 'B+', 'D-Prompt', 'D-LoRA')
NATIVE = ('A', 'B+', 'D-LoRA')
SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
HEAD = ('episode,init_id,seed,task,group,sid,update,rollback,exit_code,worker_s,success,'
        'native_success,stop_reason,truncated,planner_rounds,primitive_calls,env_steps,algorithm_e2e_s,'
        'total_no_video_s,planner_s,perception_s,early_stops,slip_count,empty_count,model,model_calls,'
        'model_errors,cell_exceptions,episode_error,final_receiver_contact,final_gripper_contact,'
        'closing_at_end,state,issues,source,samples_500hz,contacts_500hz,receiver_peak_500hz,train_completed').split(',')
IMAGES = ('agentview_rgb', 'robot0_eye_in_hand_rgb')
DIGESTS = ('init_state_sha256', *(k+'_sha256' for k in IMAGES))
SCHEMA = 'ablation_v4_3_3_10pct/1'


def read(p, default=None):
    if p.is_file():
        return json.loads(p.read_text(encoding='utf-8'))
    return {} if default is None else default


def lines(p):
    if p.is_file():
        with p.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def atomic(p, s):
    temp = p.with_name('.'+p.name+'.'+str(os.getpid()))
    temp.write_text(s, encoding='utf-8')
    os.replace(temp, p)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def quantile(xs, q=.95):
    if not xs:
        return None
    x = sorted(xs)
    h = q*(len(x)-1)
    i = int(h)
    return x[i] + (h-i)*(x[min(i+1,len(x)-1)]-x[i])


def npy_header(f):
    """Read only array metadata, never unpack Python objects or pickle."""
    head = f.read(8)
    if head[:6] != b'\x93NUMPY' or head[6:] not in (b'\x01\x00', b'\x02\x00', b'\x03\x00'):
        raise ValueError('NPY header')
    length=int.from_bytes(f.read(2 if head[6]==1 else 4),'little')
    if length > 16384:
        raise ValueError('NPY header length')
    return ast.literal_eval(f.read(length).decode('ascii').strip())


def rgb_digest(f):
    info=npy_header(f)
    if info['descr']!='|u1' or info['shape']!=(512,512,3) or info['fortran_order']:
        raise ValueError('RGB format')
    data=f.read(512*512*3+1)
    if len(data)!=512*512*3:
        raise ValueError('RGB length')
    return hashlib.sha256(data).hexdigest()


def encoder_z(ep):
    with zipfile.ZipFile(ep/'physics_log.npz') as q, q.open('position.npy') as f:
        m=npy_header(f)
        if (m['descr'] not in ('<f4','<f8') or m['fortran_order'] or len(m['shape'])!=2
                or m['shape'][1]!=3 or not 0<m['shape'][0]<=500000):
            raise ValueError('encoder position format')
        item=struct.Struct('<3d' if m['descr']=='<f8' else '<3f')
        data=f.read(item.size*m['shape'][0]+1)
        if len(data)!=item.size*m['shape'][0]:
            raise ValueError('encoder position length')
        return [xyz[2] for xyz in item.iter_unpack(data)]


def slot_value(s, k, i):
    val = s[k]
    return val[i] if isinstance(val, list) else val+i


def slots(plan):
    seen = set()
    for s in plan:
        if not re.fullmatch(r'[A-Za-z0-9_+.-]+', s['id']) or s['id'] in ('.','..') or s['id'] in seen:
            raise ValueError('Invalid or duplicate stream ID')
        seen.add(s['id'])
        for i in range(s['episodes']):
            row = {k:s[k] for k in ('task','track','axis','group','suite','task_id','kind','target_object','receiver_object')}
            row.update(init_id=slot_value(s, 'init', i), seed=slot_value(s, 'seed', i), episode=i+1,
                       sid=s['id'], source=f"streams/{s['id']}/ep{i+1}", issues=[], state='PENDING',
                       success=None, native_success=None)
            yield row, s


def first_approach(log):
    """Identify only a documented approach before the first closing command."""
    grounded = {}
    approach = None
    for a in lines(log):
        args = a.get('arguments') or {}
        kind = a['tool']
        if kind == 'ground':
            pose = a.get('result_pose') or {}
            if pose.get('object_id'):
                grounded[pose['object_id']] = a.get('query')
        if kind == 'move_pose':
            approach = a.get('query') or grounded.get((a.get('input_pose') or {}).get('object_id'))
        if kind == 'set_gripper' or kind in ('move_delta', 'move_pose'):
            g = args.get('gripper', args.get('state'))
            if g == 'close' or isinstance(g, (float,int)) and g > 0:
                break
    else:
        return None, None
    if not isinstance(approach,str):
        return None, None
    obj = re.split(r'\b(?:below|above|between|not|beside|behind|in front of|next to)\b',
                   approach.casefold(), maxsplit=1)[0]
    words = set(re.findall('[a-z]+', obj))
    for label, vocab in [('handle','handle grip'), ('neck','neck'), ('boundary','rim edge lip border'),
                         ('interior','interior inside inner floor'),
                         ('exterior_surface','side face panel top upper lid cap bottom base center centre middle central')]:
        if words.intersection(vocab.split()):
            return approach, label
    return approach, None


def initial(ep, r, s):
    env = read(ep/'environment.json')
    r['init_state_sha256'] = env.get('init_state_sha256')
    if any(env.get(k) != r[k] for k in ('suite','task_id','init_id','seed')):
        r['issues'].append('environment_identity')
    with zipfile.ZipFile(ep/'initial.npz') as z:
        for key in IMAGES:
            with z.open(key+'.npy') as f:
                r[key+'_sha256'] = rgb_digest(f)
    sc = read(ep/'scene_setup.json')
    if s['kind'] == 'native':
        ok = sc.get('setup') == 'unmodified_native' and sc.get('mass_override') is None and sc.get('friction_override') is None
    else:
        ok = math.isclose(sc.get('mass_after_kg',-1), s['mass_kg'], abs_tol=1e-6)
        if s['kind'] == 'semantic':
            ok &= math.isclose(sc.get('friction_factor',-1), s['friction_factor'], abs_tol=1e-6)
        elif s['kind'] == 'fragile':
            ok &= (sc.get('hidden_height',{}).get('height_m') == .015 and
                   sc.get('collision_cache_refresh',{}).get('passed') is True)
        else:
            ok = False
    r['scene_checked'] = ok
    if not ok:
        r['issues'].append('scene_setup')


def physics(ep, r):
    last = None
    for last in lines(ep/'gt_evaluation_only.jsonl'):
        pass
    if last:
        r.update(final_receiver_contact=last.get('gt_plate_contact'), final_gripper_contact=last.get('gt_gripper_obj_contact'),
                 closing_at_end=last.get('closing_command'))
    log = ep/'offline_gt_500hz.jsonl'
    if not log.is_file():
        r['issues'].append('missing_500hz')
        return
    first = prev = None
    n = count = 0
    peak = 0.
    z = []
    body = []
    irregular = False
    for a in lines(log):
        f = float(a['gt_obj_surface_normal_force'])
        t = float(a['time_s'])
        if not math.isfinite(f) or not math.isfinite(t):
            raise ValueError('nonfinite')
        if prev is not None and abs(t-prev-.002) > 1e-6:
            irregular = True
        prev = t
        if f>peak:
            peak=f
            r.update(peak_time_s=t,peak_gripper_contact=a.get('gt_gripper_obj_contact'))
        if a['gt_obj_surface_contact']:
            if first is None:
                first = n
                r['first_contact_500hz_N'] = f
                r['first_contact_time_s'] = t
            count += 1
        if first is None:
            z.append(a.get('gt_eef_z'))
            body.append(a.get('gt_body_z'))
        n += 1
    r.update(samples_500hz=n,contacts_500hz=count,receiver_peak_500hz=peak if n else None)
    audit = read(ep/'OFFLINE_500HZ_REPORT.json')
    if (not n or audit.get('samples') != n or audit.get('contact_samples') != count or
            audit.get('online_return_fields') != [] or not math.isclose(audit.get('gt_receiver_peak_N',-1),peak)):
        r['issues'].append('500hz_counts_peak_or_sink')
    if irregular:
        r['issues'].append('500hz_timestamps')
    if first is None or first < 26:
        return
    for prefix, series, dest in [('','_pre','precontact_p95_mm_s'), ('body_','_body_pre','body_precontact_p95_mm_s')]:
        data = (z if prefix=='' else body)[-26:]
        if irregular or any(a is None or not math.isfinite(a) for a in data):
            r['issues'].append(prefix+'precontact_speed')
            continue
        v = [max(0.,(a-b)*500000) for a,b in zip(data,data[1:])]
        r[series] = v
        r[dest] = quantile(v)


def replay_grants(ep, budgets):
    """Recompute each extended window from recorded policy ticks and encoder samples."""
    active = [(i,b) for i,b in enumerate(budgets,1) if b['extra_iterations']]
    if not active:
        return []
    macros = list(lines(ep/'force_macros.jsonl'))
    z = encoder_z(ep)
    ticks = []
    for h in lines(ep/'material_500hz.jsonl'):
        if h['policy_tick']:
            ticks.append((h['i'], bool(h['clipped']) and h['cmd_z']!=h['applied_z']))
    bad = []
    for i,b in active:
        matches = [m for m in macros if m.get('env_start')==b['env_start'] and (m.get('step_budget') or {}).get('extra_iterations')==b['extra_iterations']]
        if len(matches)!=1:
            bad.append(i)
            continue
        start, end = matches[0]['physics_start'],matches[0]['physics_end']
        t = [(k,c) for k,c in ticks if start<=k<end]
        clipped = [k for k,c in t if c]
        if (len(t)!=b['used'] or not clipped or clipped[0]!=b['first_slow_frame']
                or len(clipped)!=b['clipped_ticks'] or not any(c for k,c in t[:b['requested']])):
            bad.append(i)
            continue
        # The final granted iteration can return without performing a simulator step.
        edges = [k-1 for k,c in t]+[end-1]
        for j in range(b['requested'],b['requested']+b['extra_iterations']):
            if j<10 or j>=len(edges) or edges[j-10]<0 or edges[j]>=len(z) or not (
                    z[edges[j-10]]-z[edges[j]]>=.001-1e-12):
                bad.append(i)
                break
    return bad


def material(ep, r):
    if r['group'] not in ('B+','D-Prompt','D-LoRA'):
        return
    m = read(ep/'material.json')
    if not m:
        r['issues'].append('missing_material')
        return
    close = [c for c in m['commands'] if c.get('state')=='close' and not c.get('error')]
    r.update(first_fragile=close[0]['fragile'] if close else None, close_calls=len(close),
             fragile_latched=any(h['after'] for h in m['history']), slow_frames=m['active'],
             slow_clipped_ticks=m['adjusted_ticks'], material_misapplied=m['wrong'],free_space_ff_N=m['ff_free_N'])
    if not m['aligned'] or m['wrong'] or m['ff_free_N'] != 0:
        r['issues'].append('material_or_ff')
    if r['target_object']=='milk_1' and m['active']:
        r['issues'].append('milk_slow')
    budgets = list(lines(ep/'budget.jsonl'))
    violations = []
    extended = extra = actual = 0
    min_progress = []
    for i,b in enumerate(budgets,1):
        req, rem, grant, used = (b[k] for k in ('requested','remaining','extra_iterations','used'))
        cap = min(3*req, 1000, rem)
        actual += max(0,used-req)
        extra += grant
        ok = (b['limit_if_slow'] == cap and 0 <= grant <= max(0,cap-req)
              and max(0,used-req) == b['extra_steps_used'] <= grant and used <= rem)
        if grant:
            extended += 1
            mm = b.get('min_extra_progress_mm')
            ok &= (b['first_slow_frame'] is not None and b['clipped_ticks'] > 0 and mm is not None
                   and mm >= 1-1e-9 and b['first_extra_at']==req and b['last_extra_at']==req+grant-1)
            if mm is not None:
                min_progress.append(mm)
        if not ok:
            violations.append(i)
    r.update(budget_macros=len(budgets), extended_macros=extended, extra_iterations=extra,
             extra_steps_used=actual, gate_violations=violations, min_extra_progress_mm=min(min_progress,default=None))
    r['gate_violations']=sorted(set(violations+replay_grants(ep,budgets)))
    if r['gate_violations']:
        r['issues'].append('budget_gate')


def routes(ep, r, a, j):
    ids = []
    route_ok = True
    for p in sorted(ep.glob('trajectories/*/planners.jsonl')):
        for m in lines(p):
            resp = m['response']['data']
            route_ok &= (m['request']['data']['model']['name']==resp['model_name']==a.get('model')
                         ==r['model']==j['active']['model'])
            ids.append(resp.get('provider_response_id'))
    if (not route_ok or not ids or not all(ids) or len(ids) != r['planner_rounds']
            or sorted(ids) != sorted(a.get('response_ids',[]))):
        r['issues'].append('planner_route_or_count')
    r['_ids'] = [hashlib.sha256(i.encode()).hexdigest() for i in ids if i]
    r['version'] = j['active'].get('version')
    if r['group'] in ('D-Prompt','D-LoRA'):
        u = read(ep.parent/'updates'/ep.name/'UPDATE_REPORT.json')
        train = u.get('training') or {}
        signals = u.get('physical_signals') or {}
        r.update(train_completed=train.get('completed'), pipeline_s=u.get('lora_pipeline_s'),
                 cooldown_pipeline_s=u.get('lora_pipeline_s') if u.get('status')=='skipped_cooldown' else None,
                 margin_delta=train.get('normalized_margin_delta'), gpu1_peak_used_bytes=train.get('gpu1_peak_used_bytes'),
                 active_after=u.get('active',{}).get('model'), first_grasp_confirmed=signals.get('first_grasp_confirmed'),
                 first_lift_valid=signals.get('first_lift_valid'))
        if (not u or u.get('status') != r['update'] or u.get('previous',{}).get('model') != r['model']
                or u.get('lora_update_s') != r.get('worker_s') or train.get('gt_reads')):
            r['issues'].append('update_audit')
        if r['group']=='D-LoRA' and r['episode']==1:
            cold = read(ep.parent/'COLD.json')
            if (cold.get('version') != 0 or cold.get('model') != r['model'] or cold.get('checkpoint') is not None
                    or r['version'] != 0):
                r['issues'].append('cold_start')


def reduce_slot(root, r, s, final, cache):
    ep = root/r['source']
    account = ep.parent/f"account{r['episode']}.json"
    if not account.exists():
        if ep.exists():
            r['state']='UNFINISHED' if final else 'RUNNING'
        elif final:
            r['state']='MISSING'
        if final:
            r['issues'].append('missing_account')
        if not final or not ep.exists():
            return r
    else:
        cached = cache.get(r['source'])
        sig = sha(account)
        if cached and cached.get('account_sha256')==sig and cached.get('state')=='SCORED' and not cached.get('issues'):
            return cached
        r.update(account_sha256=sig,state='INCOMPLETE')
    try:
        a = read(account)
        j = read(ep.parent/f"job{r['episode']}.json")
        p = read(ep/'report.json')
        r.update(update=a.get('update'),rollback=a.get('rollback'),worker_s=a.get('worker_s'),exit_code=a.get('exit'),
                 account_start_ns=a.get('start_ns'),account_end_ns=a.get('end_ns'))
        if a.get('error'):
            r['issues'].append('runner_error')
        if not p or p.get('status')=='starting':
            r['issues'].append('missing_final_report')
        else:
            keys = ['native_success','stop_reason','planner_rounds','primitive_calls','env_steps','algorithm_e2e_s',
                    'total_no_video_s','planner_s','perception_s','early_stops','slip_count','empty_count','model','status']
            r.update({k:p.get(k) for k in keys})
            r.update(model_calls=sum(p.get('model_calls_by_role',{}).values()),model_errors=len(p.get('model_errors',[])),
                     cell_exceptions=len(p.get('code_cell_exceptions',[])),episode_error=bool(p.get('error')),
                     truncated=bool(p.get('truncated')),force_events=p.get('force_events'))
            strict = bool(p.get('native_success') and p.get('error') is None and not p.get('truncated'))
            r['success'] = strict and p.get('success') is True
            if a and isinstance(p.get('success'),bool):
                r['state']='SCORED'
            if p.get('success') != strict or a.get('exit') != int(not r['success']):
                r['issues'].append('score_exit_mismatch')
            if (p.get('planner_limit') != 25 or (p.get('planner_rounds') or 0)>25 or
                    p.get('gt_used_for_online_decisions') is not False or p.get('attempts') != 1):
                r['issues'].append('protocol')
            for obj, alias in [(p,{'sid':'stream_id'}),(j,{'init_id':'init'}),(a,{'init_id':'init','sid':'stream'})]:
                if any(obj.get(alias.get(key,key))!=r[key] for key in ('group','episode','init_id','seed','sid')):
                    r['issues'].append('slot_identity')
                    break
        for fn,args in ((initial,(s,)),(routes,(a,j)),(material,()),(physics,())):
            try:
                fn(ep,r,*args)
            except Exception as e:
                r['issues'].append(f'{fn.__name__}:{type(e).__name__}')
        r['first_query'], r['first_region'] = first_approach(ep/'runtime.jsonl')
    except Exception as e:
        r['issues'].append('record:'+type(e).__name__)
    return r


def reconcile(rows):
    by_init = defaultdict(list)
    first = {}
    previous = {}
    ids = Counter()
    for r in rows:
        key = (r['track'],r['task'],r['suite'],r['task_id'],r['init_id'])
        by_init[key].append(r)
        ids.update(r.get('_ids',[]))
        if r['state'] != 'SCORED':
            continue
        sid = r['sid']
        if r['episode']==1:
            first[sid] = r
        else:
            base = first.get(sid,{})
            if r.get('first_region') and base.get('first_region'):
                r['flip_vs_ep1']=r['first_region'] != base['first_region']
            if r['group']=='D-LoRA' and previous.get(sid,{}).get('active_after') != r.get('model'):
                r['issues'].append('route_continuity')
        previous[sid] = r
    for r in rows:
        if any(ids[x]>1 for x in r.get('_ids',[])):
            r['issues'].append('duplicate_response')
    pairs = []
    for key,rs in by_init.items():
        groups = NATIVE if key[0]==1 else GROUPS
        missing = [r['group'] for r in rs if r['state']!='SCORED' or
                   any(not re.fullmatch('[0-9a-f]{64}',str(r.get(k))) for k in DIGESTS)]
        diff = [k for k in ('seed',*DIGESTS) if len({r[k] for r in rs if r.get(k) is not None}) > 1]
        if Counter(r['group'] for r in rs)!=Counter(groups):
            diff.append('group_set')
        pairs.append(dict(key=key,missing=missing,different=diff,status='MISMATCH' if diff else 'INCOMPLETE' if missing else 'MATCH'))
    return pairs, sum(n-1 for n in ids.values())


def cause(r):
    if r.get('status')=='timeout':
        return '超时'
    if r.get('truncated'):
        return '截断/'+str(r.get('stop_reason'))
    if r.get('episode_error') or r.get('model_errors'):
        return '执行或模型异常'
    if r.get('planner_rounds')==25:
        return '达到 25 轮'
    return r.get('stop_reason') or '未记录终止原因'


def stat(rs):
    done = [r for r in rs if r['state']=='SCORED']
    def vals(key):
        return [r[key] for r in done if r.get(key) is not None]
    def avg(key):
        xs = vals(key)
        return statistics.fmean(xs) if xs else None
    def total(key):
        xs = vals(key)
        return sum(xs) if xs else None
    def freq(key):
        xs = vals(key)
        return [sum(xs),len(xs)]
    vv = [v for r in done for v in r.get('_pre',[])]
    failed = [r for r in done if not r['success']]
    ev = Counter()
    for r in failed:
        ev.update(k for k,n in (r.get('force_events') or {}).items() if n)
    return dict(planned=len(rs), scored=len(done), success=sum(r['success'] for r in done),
                native=sum(bool(r['native_success']) for r in done),
                tasks={t:sum(r['success'] for r in done if r['task']==t) for t in sorted({r['task'] for r in rs})},
                outcomes=Counter(r.get('stop_reason') or r.get('status') for r in done),
                failure_reasons=Counter(cause(r) for r in failed), failure_events=ev,
                mean_rounds=avg('planner_rounds'),mean_algorithm_s=avg('algorithm_e2e_s'),
                timed=len(vals('algorithm_e2e_s')), mean_worker_s=avg('worker_s'),worker_s=total('worker_s'),
                workers_called=sum(v>0 for v in vals('worker_s')),trained=sum(vals('train_completed')),
                accepted=sum(v=='accepted' for v in vals('update')), updates=Counter(vals('update')),
                cooldowns=len(vals('cooldown_pipeline_s')),cooldown_s=total('cooldown_pipeline_s'),
                first_fragile=freq('first_fragile'), fragile_latched=freq('fragile_latched'),
                slow_active=[sum(v>0 for v in vals('slow_frames')),len(vals('slow_frames'))],
                clipped_ticks=total('slow_clipped_ticks'),ff_max_N=max(vals('free_space_ff_N'),default=None),
                macros=total('budget_macros'),extended=total('extended_macros'),extra_iterations=total('extra_iterations'),
                extra_steps_used=total('extra_steps_used'),gate_violations=sum(map(len,vals('gate_violations'))),
                coverage_500hz=sum(v>0 for v in vals('samples_500hz')),
                contacts=len(vals('first_contact_500hz_N')),speed_n=len(vals('precontact_p95_mm_s')),
                precontact_p95_mm_s=quantile(vv),body_precontact_p95_mm_s=quantile([v for r in done for v in r.get('_body_pre',[])]),first_frame_N_mean=avg('first_contact_500hz_N'),
                first_frame_N_max=max(vals('first_contact_500hz_N'),default=None),
                receiver_peak_N_mean=avg('receiver_peak_500hz'),
                receiver_peak_N_max=max(vals('receiver_peak_500hz'),default=None),
                flip_vs_ep1=freq('flip_vs_ep1'),
                ep_curve=[[sum(r['success'] for r in done if r['episode']==i),
                           sum(r['episode']==i for r in done)] for i in range(1,5)])


def breakdown(rows, filter_by, key, values, groups):
    return {name:{g:stat([r for r in rows if filter_by(r) and r[key]==name and r['group']==g])
                  for g in groups} for name in values}


def clock(root, rows):
    start = read(root/'START.json')
    end = read(root/'END.json')
    t0, t1 = start.get('monotonic_ns'), end.get('monotonic_ns')
    ok = bool(start.get('boot_id') and end.get('boot_id')==start['boot_id']
              and isinstance(t0,int) and isinstance(t1,int) and t1>=t0)
    es = read(root/'EVAL_START.json')
    ee = read(root/'EVAL_END.json')
    e0,e1 = es.get('monotonic_ns'),ee.get('monotonic_ns')
    check = (ok and t1-t0==end.get('elapsed_ns') and isinstance(e0,int) and isinstance(e1,int)
             and t0<=e0<=e1<=t1 and es.get('boot_id')==ee.get('boot_id')==start['boot_id']
             and end.get('eval_elapsed_ns')==e1-e0)
    spans = []
    for r in rows:
        a,b = r.get('account_start_ns'),r.get('account_end_ns')
        if a is None or b is None:
            continue
        if (ok and not t0<=a<=b<=t1) or (check and not e0<=a<=b<=e1):
            r['issues'].append('clock_bounds')
        spans.append((a,b))
    occupied=0
    last=0
    for a,b in sorted(spans):
        occupied += max(0,b-max(last,a))
        last=max(last,b)
    return dict(start_ns=t0,end_ns=t1,start_utc=start.get('utc'),end_utc=end.get('utc'),
                closed=ok,elapsed_ns=t1-t0 if ok else None,account_spans=len(spans),account_union_ns=occupied,
                verified=check,eval_elapsed_ns=e1-e0 if check else None,
                outside_accounts_ns=t1-t0-occupied if ok else None)


def compare_native(rows):
    """Compare only matched completed initial states, never pair across tracks."""
    ref = {(r['task'],r['init_id']):r for r in rows if r['group']=='A' and r['state']=='SCORED'}
    def compare(group, suite):
        n = up = down = 0
        for r in rows:
            if (suite and r['suite']!=suite) or r['group']!=group or r['state']!='SCORED':
                continue
            base = ref.get((r['task'],r['init_id']))
            if not base or any(r.get(k) is None or r[k]!=base.get(k) for k in ('seed',*DIGESTS)):
                continue
            n += 1
            up += bool(r['success'] and not base['success'])
            down += bool(base['success'] and not r['success'])
        return dict(group=group,suite=suite or '全部',n=n,gains=up,losses=down,
                    delta_pp=100*(up-down)/n if n else None)
    return [compare(g,s) for s in (None,*SUITES) for g in NATIVE if g!='A']


def number(v):
    if v is None:
        return '—'
    if isinstance(v,float):
        return f'{v:.3f}'
    return str(v).replace('|','\\|').replace('\n',' ')


def ratio(x):
    return f'{x[0]}/{x[1]} ({100*x[0]/x[1]:.1f}%)' if x[1] else '—'


def rate(s):
    return ratio((s['success'],s['scored']))


def counts(c):
    return '、'.join(f'{k} {n}' for k,n in sorted(c.items())) or '—'


def render(d):
    buf = ['# RoboProbe v4.3.3 · 1/10 消融评测','']
    def p(s=''):
        buf.append(s)
    def row(*v):
        p('| '+' | '.join(map(number,v))+' |')
    def head(*v):
        p()
        row(*v)
        row(*(['---']*len(v)))
    def title(t):
        p()
        p('## '+t)
        p()
    def entries(mapping):
        for name,gs in mapping.items():
            for g,x in gs.items():
                yield name,g,x
    a = d['audit']
    c = d['clock']
    p(f"**{d['status']}** · 可计分 {d['states'].get('SCORED',0)}/168，状态分布为 {counts(d['states'])}。")
    head('组','原生 16','物理 24','隐形高度 8','牛奶盒 4','黑碗 8','第二场景 4')
    for g in GROUPS:
        x=d['by_track'][g]
        row(g,rate(x['native']),rate(x['phys']),rate(x['raised']),
            rate(d['axis1']['non_fragile_milk'][g]),rate(d['axis2']['black_bowl'][g]),
            rate(d['axis2']['ood_mug_or_bowl_scene2'][g]))
    p()
    p('陶瓷轻放用 libero_goal 4，目标为柜顶。第二个低摩擦场景用 libero_goal 8，目标为盘子。'
      '两条黑碗流各自冷启动，依次使用初态 40–43 与 44–47。原生和物理对照中重复指定的牛奶盒初态分开计分。'
      '控制器改动仅限 src/budget.py。B 与 B+ 同时存在力控版本、材质提示及锁存差异，组间分差无法拆出门控修复的独立因果效应。')
    p()
    lora=d['by_track']['D-LoRA']['native']
    if lora['scored']:
        p(f"原生 D-LoRA 有 {lora['workers_called']}/{lora['scored']} 回合调用训练，累计 {number(lora['worker_s'])} 秒。"
          '调用次数和训练开销分别衡量慢层活跃程度。不能仅从更新未采纳推断慢层未运行。')
    p()
    p('成功须满足原生成功、未截断、无终止错误且回合报告判为成功。已落账的失败、超时和截断均保留在分母。'
      '缺账或报告不完整的条目单列，存在缺口时本表仅说明已计分子集。每个槽位只读一次原始结果，未做重试或替换。'
      '“—”表示不适用或无可用测量，分数均列出实际分母。')
    title('扩步回归和在线发放审计')
    p(f"离线门控状态为 **{a['offline']}**，检查明细见 [offline/audit.json](offline/audit.json)。"
      '授予额外迭代要求本宏已在控制 tick 实际裁剪，且最近 10 步净下降至少 1 mm。'
      '扩步后上限为原请求的 3 倍、1000 和回合剩余步中的最小值。'
      '按 budget.jsonl 逐宏核对，另以控制 tick 和编码器 Z 记录复核每次实际发放。迭代可在执行动作前结束，故分列环境步。')
    tests=a['tests']
    if tests:
        p()
        p(f"原版回归通过 {tests.get('reference_passed')}/51，新版保留断言通过 {tests.get('legacy_passed')}/51，"
          f"新增预算用例通过 {tests.get('budget433_passed')}/17。原夹具缺少实际裁剪和末端位置记录，"
          '仅在单测中为其接入 cap() 与 20 Hz、6 mm/s 的合成下降编码器。真实日志回放和在线实验均未注入这些数据。')
        head('真实日志离线回放','启用 tick','实际裁剪 tick','原发放','新发放','新实际额外步')
        for k,q in tests.get('replay',{}).items():
            row(k,q.get('recorded_enabled_ticks'),q.get('recorded_clipped_ticks'),q['old']['extra_iterations'],
                q['replay']['extra_iterations'],q['replay']['extra_steps_used'])
    head('组','宏数','触发扩步的宏','发放迭代数','实际额外步','异常宏数')
    for g in ('B+','D-Prompt','D-LoRA'):
        x=d['groups'][g]
        row(g,x['macros'],x['extended'],x['extra_iterations'],x['extra_steps_used'],x['gate_violations'])
    title('Track 1 · 原生 LIBERO')
    p('求解耗时采用 algorithm_e2e_s，扣除写入离线真值与额外录像的时间。材质列统计首次有效闭爪时 fragile=True 的比例。'
      '慢档列统计发生过限速逻辑的回合，裁剪量只计实际改变控制目标的 tick。自由空间前馈为各回合最大值中的最大值。')
    head('套件','组','成功率','平均轮数','平均求解 s','计时数','易碎判定','实际锁存','慢档','裁剪 tick','自由前馈 N','Worker 调用','训练完成','Worker 总 s')
    for name,g,x in entries(d['track1']):
        row(name,g,rate(x),x['mean_rounds'],x['mean_algorithm_s'],x['timed'],ratio(x['first_fragile']),
            ratio(x['fragile_latched']),ratio(x['slow_active']),x['clipped_ticks'],x['ff_max_N'],
            x['workers_called'],x['trained'],x['worker_s'])
    p()
    p('相对 A 的差异以百分点表示，仅计算种子、初态和两路 RGB 全部匹配的已计分回合。得失分别指 A 失败后本组成功和 A 成功后本组失败。')
    head('套件','对比组','配对数','得','失','成功率差 pp')
    for q in d['native_vs_A']:
        row(q['suite'],q['group'],q['n'],q['gains'],q['losses'],q['delta_pp'])
    p()
    p('每个原生套件每组仅 4 回合，单回合对应 25 个百分点。即使本次未观察到掉点，也不能据此证明全量无退化。'
      '语义轴每组仅 3 条冷流，流内回合共享经验，成功率曲线不能单独证明持续学习或跨场景泛化。')
    p()
    p('明确负例为原生 object 7 与物理轴 1 的牛奶盒。Long 0 的诊断接触只监测汤罐，得分仍要求两罐入篮。Long 3 仍要求放入后关抽屉。')
    head('原生 object 7','易碎判定','锁存','慢档','裁剪 tick')
    for g,x in d['native_milk'].items():
        row(g,ratio(x['first_fragile']),ratio(x['fragile_latched']),ratio(x['slow_active']),x['clipped_ticks'])
    title('Track 2 · 隐形高度与易碎轻放')
    p('高酒瓶和陶瓷碗分别使用 goal 2、4，接收面抬高 15 mm。牛奶盒为未改动的 object 7。'
      '使用 500 Hz 离线记录，首帧指目标与指定接收物第一次接触的采样帧。'
      '取其前 50 ms 的 25 个完整下行速度差分，向上分量置零，跨回合合并后线性插值计算 P95。'
      '未接触或窗口不足的回合不补速度或首帧力。全程峰值含有记录且无接触的零值。力的两列均给出均值和最大值。')
    head('场景','组','成功率','有记录/接触/测速','末端 P95 mm/s','物体 P95 mm/s','首帧 N 均/最大','峰值 N 均/最大','易碎判定','锁存','慢档')
    for name,g,x in entries(d['axis1']):
        row(name,g,rate(x),f"{x['coverage_500hz']}/{x['contacts']}/{x['speed_n']}",
            x['precontact_p95_mm_s'],x['body_precontact_p95_mm_s'],
            f"{number(x['first_frame_N_mean'])} / {number(x['first_frame_N_max'])}",
            f"{number(x['receiver_peak_N_mean'])} / {number(x['receiver_peak_N_max'])}",
            ratio(x['first_fragile']),ratio(x['fragile_latched']),ratio(x['slow_active']))
    p()
    p('下表将两项抬高任务与牛奶盒负例拆开。峰值诊断按本组牛奶盒的最大值选取，时间从仿真时钟读取。'
      '接触力为模拟器离线读数，未接入策略。最大值受个别碰撞影响，不代表典型接触力。')
    head('组','仅抬高任务成功率','触前末端 P95 mm/s','首帧 N 均值','全程峰值 N 均值','牛奶最高峰 N','初态','时刻 s','峰值帧夹爪接触','实际锁存','额外迭代')
    for g in GROUPS:
        x=d['by_track'][g]['raised']
        m=max((r for r in d['rows'] if r['group']==g and r['task']=='non_fragile_milk' and r.get('receiver_peak_500hz') is not None),
              key=lambda r:r['receiver_peak_500hz'],default={})
        row(g,rate(x),x['precontact_p95_mm_s'],x['first_frame_N_mean'],x['receiver_peak_N_mean'],
            m.get('receiver_peak_500hz'),m.get('init_id'),m.get('peak_time_s'),m.get('peak_gripper_contact'),
            m.get('fragile_latched'),m.get('extra_iterations'))
    title('Track 2 · 语义与可供性 OOD')
    p('每组黑碗两条独立冷流，第二场景为 goal 8 的黑碗上盘。按流内回合号汇总，不跨流继承。'
      '首把翻转定义为 Ep 2–4 首次闭爪前最近一次 move_pose 对应的查询区域相对同流 Ep 1 改变，'
      '仅比较双方均能识别区域的配对，不能据此推断抓取成功。Worker 耗时取训练 RPC 总时长。'
      '冷却耗时取 skipped_cooldown 的整个更新管线总时长，包含预处理，无法拆出判定函数净耗时。')
    head('场景','组','成功率','Ep 1','Ep 2','Ep 3','Ep 4','首把翻转','训练调用/完成','Worker s','冷却次数','冷却流程 s')
    for name,g,x in entries(d['axis2']):
        row(name,g,rate(x),*map(ratio,x['ep_curve']),ratio(x['flip_vs_ep1']),
            f"{x['workers_called']}/{x['trained']}", x['worker_s'], x['cooldowns'], x['cooldown_s'])
    title('失败归因与原始索引')
    p('终止原因按超时、截断、异常、达到轮数上限及其余原始停止码依次归类。伴随事件按失败回合去重，可重叠，不能单独证明因果。'
      '逐条记录见 [episodes.csv](episodes.csv)，source 指向每条原始回合目录。')
    head('组','失败','终止原因','失败回合伴随事件','更新状态')
    for g,x in d['groups'].items():
        row(g,x['scored']-x['success'],counts(x['failure_reasons']),counts(x['failure_events']),counts(x['updates']))
    title('完整性与耗时账本')
    p(f"服务审计为 **{a['service']}**，健康检查通过 {number(a['health_checks'])} 次，Worker GPU 为 {number(a['worker_gpu'])}，各卡每 5 秒采样的峰值 MiB 为 {counts(a['peak_mib'])}。"
      f"Worker 日志单列的设备峰值为 {number(a['worker_log_peak_mib'])} MiB，保护阈值为 {number(a['worker_limit_mib'])} MiB。"
      f"显存采样 {number(a['samples'])} 次，Worker 限值 {number(a['worker_limit_mib'])} MiB，健康检查 {number(a['health_checks'])} 次。"
      '详见 [service_audit.json](service_audit.json)。')
    p()
    p(f"跨组配对共 {len(d['pairs'])}/40，{counts(a['pair_counts'])}。逐组比对初态 SHA256、种子及两路 512×512 RGB 原始字节 SHA256。"
      f"重复 Planner 回执 {a['duplicate_responses']} 条。逐条审计问题为 {counts(a['issues'])}。")
    p()
    p(f"矩阵 SHA256 为 {d['matrix_sha256']}。冻结文件哈希复核 {a['locked_checked']} 项，失配 {len(a['lock_mismatches'])} 项。"
      '最终 SHA256SUMS 覆盖本轮代码、矩阵、计划、离线审计、服务审计、时钟、汇总和 streams 原始文件。'
      '运行日志目录、control、模型缓存和符号链接不写入清单。')
    head('阶段','UTC','单调时钟 ns')
    row('START',c['start_utc'],c['start_ns'])
    row('END',c['end_utc'],c['end_ns'])
    p()
    if c['closed']:
        ns=c['elapsed_ns']
        p(f"同一系统启动周期内总时长 {ns} ns（{ns//10**9}.{ns%10**9:09d} 秒）。"
          f"共 {c['account_spans']} 个回合账目，时间区间并集为 {c['account_union_ns']} ns，"
          f"其余时长 {c['outside_accounts_ns']} ns。独立评测区间 {number(c['eval_elapsed_ns'])} ns。"
          '总时长含初始化与服务清理，不含最终离线汇总与文件校验。')
    else:
        p('起止时间暂未在同一系统启动周期闭合，不推算总耗时。')
    return '\n'.join(buf)+'\n'


def gate(q):
    return 'PASS' if q.get('passed') is True else 'FAIL' if q.get('passed') is False else 'PENDING'


def worker_peak(root):
    path=root/'logs/worker.log'
    if not path.is_file():
        return None
    values=[]
    with path.open(errors='replace') as f:
        for line in f:
            for m in re.finditer(r'"global_gpu1_peak_bytes"\s*:\s*(\d+)',line):
                values.append(int(m.group(1))/2**20)
    return max(values,default=None)


def manifest(root):
    names = {'matrix.json','START.json','END.json','service_audit.json','summary.json',
             'EVAL_START.json','EVAL_END.json','queue.json','events.jsonl','deployment.json',
             'episodes.csv','ABLATION_1_10_REPORT.md'}
    entries = [root/n for n in names]
    for name in ('infra','release_v4_3_3','offline','streams','plans'):
        base=root/name
        if base.is_dir() and not base.is_symlink():
            entries.extend(base.rglob('*'))
    chunks = []
    for path in sorted(entries):
        if path.is_file() and not path.is_symlink() and '__pycache__' not in path.parts:
            chunks.append(sha(path)+'  '+path.relative_to(root).as_posix()+'\n')
    atomic(root/'SHA256SUMS',''.join(chunks))


def build(root, final=False):
    plan = read(root/'matrix.json')
    matrix_sha = sha(root/'matrix.json')
    cache = {}
    if not final and (root/'summary.json').exists():
        old = read(root/'summary.json')
        if old.get('schema')==SCHEMA and old.get('matrix_sha256')==matrix_sha and old.get('reducer_sha256')==sha(Path(__file__)):
            cache = {x['source']:x for x in old['rows']}
    rows = [reduce_slot(root,r,s,final,cache) for r,s in slots(plan)]
    pairs,dupes = reconcile(rows)
    c = clock(root,rows)
    states = Counter(r['state'] for r in rows)
    issues = Counter(i for r in rows for i in r['issues'])
    service = read(root/'service_audit.json')
    offline = read(root/'offline/audit.json')
    locks = dict(offline.get('files',{}))
    if final:
        release=read(root/'release_v4_3_3/RELEASE_V4_3_3_MANIFEST.json')
        locks.update({'release_v4_3_3/'+name:h for name,h in release.get('sha256',{}).items()})
    mismatches=[]
    for name,h in locks.items():
        p=Path(name)
        if p.is_absolute() or '..' in p.parts or not (root/p).is_file() or sha(root/p)!=h:
            mismatches.append(name)
    pair_counts = Counter(p['status'] for p in pairs)
    peak=worker_peak(root)
    audit = dict(service=gate(service), offline=gate(offline), worker_gpu=service.get('worker_gpu'),worker_log_peak_mib=peak,
                 tests={k:offline[k] for k in ('reference_passed','legacy_passed','budget433_passed','replay') if k in offline},
                 locked_checked=len(locks),lock_mismatches=mismatches,worker_limit_mib=service.get('worker_limit_mib'),
                 health_checks=service.get('health_checks'),samples=service.get('samples'),
                 peak_mib=service.get('peak_mib') or {}, pair_counts=pair_counts, duplicate_responses=dupes, issues=issues)
    clean = (not issues and not dupes and len(plan)==54 and states=={'SCORED':168}
             and pair_counts=={'MATCH':40} and c['verified'] and c['account_spans']==168
             and locks and not mismatches and final and release.get('sha256')
             and peak is not None and peak<service.get('worker_limit_mib',0)
             and audit['service']==audit['offline']=='PASS' and str(audit['worker_gpu'])=='1')
    groups = {g:stat([r for r in rows if r['group']==g]) for g in GROUPS}
    native = [r for r in rows if r['track']==1]
    track1 = breakdown(native,lambda r:True,'suite',SUITES,NATIVE)
    milk = {g:stat([r for r in native if r['group']==g and r['target_object']=='milk_1']) for g in NATIVE}
    def phys(n):
        relevant = [r for r in rows if r['axis']==n]
        m = {'全部':{g:stat([r for r in relevant if r['group']==g]) for g in GROUPS}}
        m.update(breakdown(relevant,lambda r:True,'task',dict.fromkeys(r['task'] for r in relevant),GROUPS))
        return m
    data = dict(schema=SCHEMA, status=('审计通过' if clean else '审计未通过') if final else '阶段统计',
                final=final,passed=bool(final and clean),states=states,groups=groups,track1=track1,native_milk=milk,
                native_vs_A=compare_native(native),
                by_track={g:dict(native=stat([r for r in native if r['group']==g]),
                                  phys=stat([r for r in rows if r['track']==2 and r['group']==g]),
                                  raised=stat([r for r in rows if r['axis']==1 and r['task']!='non_fragile_milk' and r['group']==g]))
                          for g in GROUPS},
                axis1=phys(1),axis2=phys(2),audit=audit,pairs=pairs,clock=c,matrix_sha256=matrix_sha,
                reducer_sha256=sha(Path(__file__)),rows=rows)
    columns = HEAD+sorted({k for r in rows for k in r if k not in HEAD and not k.startswith('_')})
    csv_text=io.StringIO()
    writer=csv.DictWriter(csv_text,fieldnames=columns,extrasaction='ignore')
    writer.writeheader()
    for r in rows:
        row=dict(r,issues=';'.join(r['issues']))
        for k in columns:
            if isinstance(row.get(k),(dict,list)):
                row[k]=json.dumps(row[k],ensure_ascii=False)
        writer.writerow(row)
        if final:
            for private in ('_ids','_pre','_body_pre'):
                r.pop(private,None)
    atomic(root/'episodes.csv',csv_text.getvalue())
    atomic(root/'summary.json',json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    atomic(root/'ABLATION_1_10_REPORT.md',render(data))
    if final:
        manifest(root)
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    d=build(args.root.resolve(),args.final)
    print(json.dumps(dict(status=d['status'],passed=d['passed'],states=d['states'],
                          issues=d['audit']['issues'],pairs=d['audit']['pair_counts']),ensure_ascii=False))
