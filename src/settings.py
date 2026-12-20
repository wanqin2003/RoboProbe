"""One host process group per independent Planner/Worker pair, no discovery RPC."""
from dataclasses import dataclass, asdict
from pathlib import Path
import os, re, json
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BASE = 'RLinf/Lento-1.0'
@dataclass(frozen=True)
class Arm:
    layer: str
    material: bool = False
    slow: str = 'off'

ARMS = {'A': Arm('off'), 'B': Arm('v3.2'), 'B+': Arm('v3.3', True),
        'D-Prompt': Arm('v3.3', True, 'prompt'), 'D-LoRA': Arm('v3.3', True, 'lora')}

# Target and receiver are used exclusively for scene setup and offline scoring.
TASKS = {
    'black_bowl': ('libero_spatial',0,'semantic','akita_black_bowl_1','plate_1',.300,.35,40,4),
    'high_wine': ('libero_goal',2,'fragile','wine_bottle_1','wooden_cabinet_1',.350,1.,0,2),
    'milk': ('libero_object',7,'native','milk_1','basket_1',None,1.,0,2),
}
def absolute(v):
    return Path(v).expanduser().resolve()

def settings(env=None):
    env=os.environ if env is None else env
    def value(key, default):
        return env.get('V432_'+key, default)
    lane=int(value('LANE',0))
    if not 0<=lane<=99: raise ValueError('invalid lane')
    ports={n:int(value(n.upper()+'_PORT',p+lane*100)) for n,p in
           dict(gateway=18080,planner=17600,molmo=17601,fastseg=17602,worker=18770,cpu=18772).items()}
    if len(set(ports.values()))!=6 or not all(1024<=p<=65535 for p in ports.values()):
        raise ValueError('port overlap or out of range')
    gpus={n:int(value(n.upper()+'_GPU',2*lane+(n!='planner'))) for n in ('planner','vision','worker')}
    if min(gpus.values())<0 or gpus['planner'] in (gpus['vision'],gpus['worker']):
        raise ValueError('dedicate one GPU to the Planner')
    utilization={key:float(value(key.upper()+'_UTIL',fraction)) for key,fraction in
                 dict(planner=.88,molmo=.4,fastseg=.08).items()}
    if not all(0<x<1 for x in utilization.values()) or utilization['molmo']+utilization['fastseg']>=1:
        raise ValueError('invalid service GPU utilization')
    workspace=absolute(value('ROOT', Path.home()/'v432_runs'/f'lane{lane}'))
    control=absolute(value('CONTROL',workspace/'control'))
    streams=absolute(value('STREAMS',workspace/'streams'))
    if control.name!='control' or not streams.is_relative_to(control.parent) or streams==control.parent:
        raise ValueError('control/ and streams must share a namespace parent')
    for sub in (control,control.parent/'worker',control.parent/'cpu',control.parent/'services'):
        if streams.is_relative_to(sub) or sub.is_relative_to(streams): raise ValueError('stream root overlap')
    if any(p.is_relative_to(ROOT) for p in (control.parent,streams)) or control.parent==Path('/'):
        raise ValueError('choose an external, dedicated runtime directory')
    models=absolute(value('MODELS',Path(env.get('LENTO_ROOT','/opt/lento'))/'models'))
    weights={n:absolute(value(n.upper()+'_MODEL',models/f)) for n,f in
             dict(lento='Lento-1.0',molmo='Molmo2-8B',fastsam='FastSAM-x.pt',siglip='SigLIP2').items()}
    return SimpleNamespace(root=control.parent,streams=streams,control=control,ports=ports,gpus=gpus,utilization=utilization,
        weights=weights,media=absolute(value('MEDIA',f'/dev/shm/lento-v432-{lane}/media')),lane=lane)

def episode_spec(cfg, group, sid, task, episode, init, seed, native=None):
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,90}',sid):raise ValueError('invalid stream_id')
    if min(episode-1,init,seed)<0:raise ValueError('negative episode, init or seed')
    if task=='native':
        if not native or len(native)!=4:raise ValueError('native requires SUITE ID TARGET RECEIVER')
        suite,tid,target,receiver=native
        tid=int(tid)
        if tid<0 or not suite.startswith('libero_') or not target or not receiver:
            raise ValueError('invalid native task')
        kind,mass,friction='native',None,1.
    else:
        if native:raise ValueError('native overrides require --task native')
        suite,tid,kind,target,receiver,mass,friction,_,_=TASKS[task]
    stream=cfg.streams/sid
    if stream.is_symlink():raise ValueError('refuse stream symlink')
    return SimpleNamespace(root=stream,output=stream/f'ep{episode}',arm=ARMS[group],group=group,stream_id=sid,
        task=task,native=native,episode=episode,init_id=init,seed=seed,suite=suite,task_id=tid,kind=kind,target_object=target,
        receiver_object=receiver,mass_kg=mass,friction_factor=friction,record_video=False,image_size=256,
        warmup_steps=15,pear_native=True,max_steps=10000,gateway=f"http://127.0.0.1:{cfg.ports['gateway']}")

def service_config(cfg):
    import yaml
    data=yaml.safe_load((ROOT/'src/scene_template.yaml').read_text())
    data['name']=f'lento-v432-{cfg.lane}'
    data['gateway']['port']=cfg.ports['gateway']
    for key,section in data['endpoints'].items():
        planner=key=='lento'
        section['gpu_memory_utilization']=cfg.utilization['planner' if planner else key]
        section['port']=cfg.ports['planner' if planner else key]
        section['gpus']=[cfg.gpus['planner' if planner else 'vision']]
        if key!='fastseg':section['model']=str(cfg.weights[key])
    data['endpoints']['lento']['args']['allowed_local_media_path']=str(cfg.media)
    data['endpoints']['fastseg']['options'].update(detector_checkpoint=str(cfg.weights['fastsam']),
                                                   matcher_checkpoint=str(cfg.weights['siglip']))
    return data
