"""Single stream per invocation. Each episode has fresh process-local tool hooks."""
import json, os, subprocess, sys, time, traceback
from contextlib import nullcontext
from pathlib import Path
from settings import ROOT, BASE, ARMS, episode_spec
from XPolicyLab.policy.Libero_Agent_Lento import slow_prompt_memory, slow_lora_ttt_v2_1 as pairs
from XPolicyLab.policy.Libero_Agent_Lento.control_plane_v3 import StreamControl
from XPolicyLab.policy.Libero_Agent_Lento.slow_ttt_v3 import SlowTTTV3
from XPolicyLab.policy.Libero_Agent_Lento.io_neural_v4_2 import atomic_json
from entry_v4_3_1 import update


def bindings(cfg):
    pairs.CPU_URL=f"http://127.0.0.1:{cfg.ports['cpu']}"
    slow_prompt_memory.PLANNER_URL=f"http://127.0.0.1:{cfg.ports['planner']}"


def route_audit(ep, model, cfg, rounds):
    rows=[]
    for log in ep.glob('trajectories/*/planners.jsonl'):
        for row in pairs.rows(log):
            r=row['response']['data']
            req=row['request']['data']['model']['name']
            if req!=model or r.get('model_name')!=model or r.get('provider_url','').rstrip('/')!=f"http://127.0.0.1:{cfg.ports['planner']}/v1":
                raise ValueError('Planner route mismatch')
            rows.append(r['provider_response_id'])
    if not rows or not all(rows) or len(set(rows))!=len(rows) or len(rows)!=rounds:
        raise ValueError('Missing or duplicate Planner responses')
    return rows


def run(cfg, plan):
    bindings(cfg)
    first=plan[0]
    stream=first.root
    stream.mkdir(parents=True,exist_ok=False)
    base=dict(model=BASE,version=0,checkpoint=None)
    control=manager=None
    if first.arm.slow=='lora':
        control=StreamControl(cfg.root,first.stream_id)
        control.register(stream,first.group)
        cold=control.reset()
        if any(cold[k]!=v for k,v in base.items()):raise RuntimeError('not a cold stream')
        atomic_json(stream/'COLD.json',cold)
    if first.arm.slow!='off':
        manager=SlowTTTV3(cfg.root,first.stream_id,stream,first.group)
    ids=set()
    failed=False
    for a in plan:
        ep=a.output
        result=dict(start_ns=time.monotonic_ns(),episode=a.episode,init=a.init_id,seed=a.seed,
                    group=a.group,stream=a.stream_id,worker_s=0,update='off')
        try:
            with control.inference() if control else nullcontext(base) as lease:
                active=control.state() if control else base
                if active['model']!=lease['model']:raise RuntimeError('lease mismatch')
                job=stream/f'job{a.episode}.json'
                atomic_json(job,dict(task=a.task,native=a.native,group=a.group,sid=a.stream_id,episode=a.episode,
                    init=a.init_id,seed=a.seed,active=active))
                with (stream/f'ep{a.episode}.log').open('x') as f:
                    result['exit']=subprocess.run([sys.executable,'-B','-u',str(ROOT/'src/runner.py'),str(job)],
                        stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode
            # Do not read the evaluator's report for learning, including stop reasons.
            evidence=json.loads((ep/'termination.json').read_text())
            routes=route_audit(ep,active['model'],cfg,evidence['planner_rounds'])
            if ids.intersection(routes):raise RuntimeError('repeated response_id')
            ids.update(routes)
            result.update(model=active['model'],response_ids=routes,termination=evidence)
            if manager:
                result['update_start_ns']=time.monotonic_ns()
                u=update(manager,a.episode,ep,evidence)
                result.update(update=u['status'],worker_s=u['lora_update_s'],rollback=u['rollback'],
                              update_end_ns=time.monotonic_ns())
                failed |= u['rollback']
            failed |= result['exit']!=0
        except Exception:
            result['error']=traceback.format_exc()
            failed=True
        finally:
            result['end_ns']=time.monotonic_ns()
            atomic_json(stream/f'account{a.episode}.json',result)
        if 'error' in result:break
    return int(failed)


if __name__=='__main__':
    from settings import settings
    from episode import run as execute
    cfg=settings()
    bindings(cfg)
    job=json.loads(Path(sys.argv[1]).read_text())
    active=job.pop('active')
    spec=episode_spec(cfg,**job)
    if spec.root!=Path(sys.argv[1]).resolve().parent:raise ValueError('wrong job root')
    raise SystemExit(execute(spec,active))
