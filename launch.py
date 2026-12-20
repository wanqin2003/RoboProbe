"""v4.3.2. 'plan' and 'verify' are offline. No implicit service startup."""
import argparse, hashlib, json, os, secrets, sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from settings import settings, service_config, ARMS, TASKS, episode_spec

def verify():
    lock=json.loads((ROOT/'RELEASE_V4_3_2_MANIFEST.json').read_text())
    packaged={str(p.relative_to(ROOT)) for folder in ('src','prompts','environment','tests/fixtures')
              for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    if packaged-set(lock['sha256']):raise RuntimeError('unexpected files under locked inputs')
    for name,digest in lock['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'locked file changed: {name}')
    if not json.loads((ROOT/'GATE_RESULTS.json').read_text())['passed']:
        raise RuntimeError('offline gate not passed')
    print('verified',len(lock['sha256']),file=sys.stderr)

def descriptor(cfg):
    return dict(worker_port=cfg.ports['worker'],planner_port=cfg.ports['planner'],max_loras=1,
                gpus=cfg.gpus,ports=cfg.ports,utilization=cfg.utilization,weights={k:str(p) for k,p in cfg.weights.items()},
                media=str(cfg.media),streams=str(cfg.streams))

def prepare(cfg):
    from XPolicyLab.policy.Libero_Agent_Lento.control_plane_v3 import write
    import yaml
    cfg.control.mkdir(parents=True,mode=0o700,exist_ok=False)
    write(cfg.control/'settings.json',dict(**descriptor(cfg),control_key=secrets.token_hex(32)))
    (cfg.control/'lento.yaml').write_text(yaml.safe_dump(service_config(cfg),sort_keys=False))

def environment(cfg):
    os.environ.update(V432_CONTROL=str(cfg.control),V432_STREAMS=str(cfg.streams),
        V432_WORKER_GPU=str(cfg.gpus['worker']),V432_LENTO_MODEL=str(cfg.weights['lento']),
        RUAINFER_STATE_DIR=str(cfg.root/'services/state'),RUAINFER_SHM_MEDIA_ROOT=str(cfg.media),
        VLLM_ALLOW_RUNTIME_LORA_UPDATING='1',PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=str(ROOT/'src')+os.pathsep+os.environ.get('PYTHONPATH',''))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','verify','prepare','serve','cpu','worker','run'])
    p.add_argument('--group',choices=list(ARMS))
    p.add_argument('--task',default='black_bowl',choices=[*TASKS,'native'])
    p.add_argument('--native',nargs=4,metavar=('SUITE','ID','TARGET','RECEIVER'))
    p.add_argument('--stream-id',default=os.getenv('V432_STREAM_ID'))
    p.add_argument('--init',type=int)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--episodes',type=int)
    args=p.parse_args()
    if not __debug__:p.error('run with assertions enabled')
    if args.action!='plan':verify()
    if args.action=='verify':return 0
    cfg=settings()
    if args.action in ('run','plan'):
        if not args.group or not args.stream_id:p.error('--group and --stream-id required')
        first,n=(0,1) if args.task=='native' else TASKS[args.task][-2:]
        if args.init is not None:first=args.init
        if args.episodes is not None:n=args.episodes
        if n<1:p.error('episodes must be positive')
        plan=[episode_spec(cfg,args.group,args.stream_id,args.task,i+1,first+i,args.seed+i,args.native) for i in range(n)]
        if args.action=='plan':
            print(json.dumps(dict(stack=descriptor(cfg),plan=plan),default=lambda v:str(v) if isinstance(v,Path) else vars(v),indent=2))
            return 0
    if args.action=='prepare':
        prepare(cfg)
        return 0
    environment(cfg)
    lock=json.loads((cfg.control/'settings.json').read_text())
    if any(lock.get(k)!=v for k,v in descriptor(cfg).items()):raise ValueError('deployment settings changed')
    import yaml
    if yaml.safe_load((cfg.control/'lento.yaml').read_text())!=service_config(cfg):
        raise ValueError('rendered deployment configuration changed')
    if args.action=='serve':
        cfg.media.mkdir(parents=True,exist_ok=True)
        (cfg.root/'services/state').mkdir(parents=True,exist_ok=True)
        os.environ.pop('CUDA_VISIBLE_DEVICES',None)
        os.execv(sys.executable,[sys.executable,'-B','-m','ruainfer.cli.main','serve','--config',
            str(cfg.control/'lento.yaml'),'--name',f'lento-v432-{cfg.lane}','--log-dir',
            str(cfg.root/'services/logs'),'--timeout','3600','--detach'])
    os.environ['CUDA_VISIBLE_DEVICES']=''
    if args.action=='cpu':
        os.execv(sys.executable,[sys.executable,'-B','-m','XPolicyLab.policy.Libero_Agent_Lento.lora_cpu_precheck_v2_1',
            '--root',str(cfg.root/'cpu'),'--port',str(cfg.ports['cpu'])])
    if args.action=='worker':
        os.environ['CUDA_VISIBLE_DEVICES']=str(cfg.gpus['worker'])
        from worker432 import serve
        return serve(cfg)
    from runner import run
    return run(cfg,plan)

if __name__=='__main__':raise SystemExit(main())
