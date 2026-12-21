"""Offline-only request/response and training-context verification. Does not publish model inputs."""
import hashlib,json,sys,collections,struct
from pathlib import Path

def read(f):return json.loads(f.read_text())
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def weight_info(path):
    with path.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]
        assert size<8*1024**2
        names=set(json.loads(f.read(size)))-{'__metadata__'}
    return dict(tensors=len(names),text_qv_only=all('language_model' in k and ('.q_proj.' in k or '.v_proj.' in k) for k in names))

def run(old,new=None):
    refs={}
    checks=[]
    for tag,r in [('old',old),('new',new)]:
        if r is None:continue
        for j in sorted(read(r/'matrix.json'),key=lambda x:x['group']):
            if j['group'] not in ('B','B+','D-LoRA') or j['task']!='black_bowl':continue
            s=r/'streams'/j['id']
            for no in range(1,5):
                p=s/f'ep{no}'
                if not (s/f'account{no}.json').exists():continue
                q=read(p/'report.json')
                sysmsg=(p/'system_prompt.txt').read_text()
                i=q['init_id']
                if tag=='old' and j['group']=='B':refs[i]=sysmsg
                a=dict(batch=tag,group=j['group'],init_id=i,system_sha256=digest(sysmsg),identical_to_B=sysmsg==refs[i],
                       rounds=0,only_expected_system=0,rounds_with_centered_hint=0,request_response_models_match=True,
                       rounds_with_proprio=0,rounds_with_empty=0,rounds_with_slip=0,model=q['model'],
                       model_calls_by_role=q['model_calls_by_role'],model_errors=len(q['model_errors']))
                for fn in sorted(p.glob('trajectories/*/planners.jsonl')):
                    for line in fn.open():
                        d=json.loads(line)
                        messages=d['request']['data']['messages']
                        systems=[part['content'] for m in messages for part in m['parts'] if part.get('part_kind')=='system-prompt']
                        rest=[part.get('content') for m in messages if m.get('kind')!='response' for part in m['parts'] if part.get('part_kind') not in ('system-prompt','text','thinking')]
                        text=str(rest).lower()
                        a['rounds']+=1
                        a['only_expected_system']+=int(systems==[sysmsg])
                        a['rounds_with_centered_hint']+=int('deeper centered grasp' in text)
                        a['rounds_with_proprio']+=int('proprioceptive feedback' in text)
                        a['rounds_with_empty']+=int('grasp_empty' in text)
                        a['rounds_with_slip']+=int('slip_dropped' in text)
                        a['request_response_models_match'] &= d['request']['data']['model']['name']==d['response']['data']['model_name']==q['model']
                a['all_calls_checked']=a['only_expected_system']==a['rounds']==q['planner_rounds']
                u=s/'updates'/p.name
                if (u/'sample/sample.json').exists():
                    system=[v['content'] for v in read(u/'sample/sample.json')['messages'] if v['role']=='system']
                    a['training_prompt_matches']=system==[sysmsg]
                w=u/'training/adapter/adapter_model.safetensors'
                if w.exists():a.update(weight_info(w))
                checks.append(a)
    return checks

if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
