"""Score-free replay. One reference per B+ placement before any other scale."""
from pathlib import Path
import sys,os,subprocess as sp, json,hashlib,concurrent.futures as cf,time
A=Path(__file__).resolve().parent
R=A.parent
OLD=Path(os.environ['OLD'])
def read(p):return json.loads(p.read_text())
def run(job):
    label,p,m=job
    print('start',label,m,flush=True)
    for scale in [1.,0.75,0.5,0.]:
        dest=A/'replays'/f'{label}-{scale:g}'
        if label=='old44' and scale==1 and (A/'reference44/metrics.json').exists():dest=A/'reference44'
        if not (dest/'metrics.json').exists():
            if dest.exists():
                print('retained',dest.name,flush=True)
                return False
            with (A/'replays'/(dest.name+'.log')).open('x') as log:
                try:
                    rc=sp.run([sys.executable,'-Bu',str(A/'replay_ff.py'),str(p),str(dest),str(scale),str(m)],
                             stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,timeout=1450).returncode
                except sp.TimeoutExpired:rc=124
                if rc:
                    print('failed',label,scale,rc,flush=True)
                    return False
        x=read(dest/'metrics.json')
        assert x['scale']==scale and x['macro']==m and x['source']==p.parent.name+'/'+p.name
        assert x['logged_sha256']==hashlib.sha256((p/'env_steps.jsonl').read_bytes()).hexdigest()
        if scale==1.:assert 'full_baseline_max_error' in x and x['baseline_force_error_N']<1.e-5
        print('done',label,scale,x['event'],round(x['peak_N'],3),flush=True)
    return True

def jobs(batch):
    root=OLD if batch=='old' else R
    for j in read(root/'matrix.json'):
        if j['group']!='B+' or j['task']!='black_bowl':continue
        for k in range(1,5):
            p=root/'streams'/j['id']/f'ep{k}'
            if not (p.parent/f'account{k}.json').is_file():continue
            ff=read(p/'MG_FF_AUDIT.json')
            active=next((n for n,v in enumerate(ff['rows']) if v['active']),None)
            if active is None:continue
            m=next(n for n,z in enumerate(map(json.loads,(p/'force_macros.jsonl').open()),1) if z['physics_start']<=active<z['physics_end'])
            yield batch+str(j['init']+k-1),p,m

if __name__=='__main__':
    (A/'replays').mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        cases=[j for batch in sys.argv[1:] for j in jobs(batch)]
        print('jobs',[(x[0],x[2]) for x in cases],flush=True)
        outcomes=list(ex.map(run,cases))
    print('complete',len(outcomes),sum(outcomes),flush=True)
