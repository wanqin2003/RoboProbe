"""In-process transaction checks. No server, GPU, model load or optimizer."""
import json,shutil,threading
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from XPolicyLab.policy.Libero_Agent_Lento import control_plane_v3 as pc, slow_ttt_v3 as slow
from XPolicyLab.policy.Libero_Agent_Lento.slow_prompt_memory import make_injection,MemoryBank
from entry_v4_3_1 import update

class TokenStub:
    def encode(self,text):return text.split()
    def decode(self,ids):return ' '.join(ids)
    def count(self,text):return len(self.encode(text))

def train_stage(root,fixture,prompt):
    group='D-Prompt' if prompt else 'D-LoRA'
    stream=root/'streams'/group
    ep=stream/'ep1'
    shutil.copytree(fixture,ep)
    cfg=dict(control_key='offline-mock',planner_port=23100,worker_port=23101,max_loras=1)
    pc.write(root/'control/settings.json',cfg)
    trace=[]
    def fake_train(job):
        assert job['config']==vars(slow.ConfigV2())
        adapter=str(Path(job['output'])/'adapter')
        return dict(completed=True,migration_passed=True,adapter=adapter,simulated=True)
    device=NS(lock=threading.Lock(),select=lambda _:None,train=fake_train)
    namespaced=pc.NamespacedWorker(device,root,cfg['control_key'])
    def transport(port,path,data,headers=None):
        trace.append(path)
        if port==23101:
            return dict(status=200,body=namespaced.dispatch(path,data,headers))
        assert port==23100 and data.get('lora_name',data.get('model','')).startswith('v3-test-')
        if path=='/v1/load_lora_adapter':return dict(status=200)
        assert path=='/v1/chat/completions' and not data['chat_template_kwargs']['enable_thinking']
        call=dict(function=dict(name='python',arguments=json.dumps(dict(code='robo.ground(query="fixture")'))))
        return dict(status=200,body=dict(choices=[dict(message=dict(tool_calls=[call]),finish_reason='tool_calls')]))
    with patch.object(pc,'http',transport),patch.object(slow,'http',transport),patch.object(slow,'TokenCounter',TokenStub),patch.object(slow,'cpu_precheck',return_value={'divergent_neg_tokens':1}):
        m=slow.SlowTTTV3(root,'test',stream,group)
        if not prompt:
            m.control.register(stream,group)
            assert m.control.reset()['version']==0
        u=update(m,1,ep,dict(planner_rounds=17,truncated=False,error=False))
        assert u['status']=='accepted' and not u['rollback'],u.get('error')
        if prompt:
            assert not trace
            block=make_injection('demo',MemoryBank(stream/'memory_bank.json'),TokenStub())
            assert block['memory_count']==1 and block['memory_block'] in block['user_message']
        else:
            assert m.control.state()['version']==1
            with m.control.inference() as lease:
                assert lease['model']=='v3-test-ep1-g1'
            assert trace==['/v3/register','/reset','/train','/v1/load_lora_adapter','/v1/chat/completions','/select']
    return dict(in_process_doubles=True,real_training=False,logical_calls=trace)
