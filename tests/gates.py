"""Offline gates. Deny network and environment creation before importing the candidate."""
import os,sys,json,time,traceback,unittest,shutil,itertools,hashlib
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
T=Path(__file__).resolve().parent
D=T.parent
FIX=T/'fixtures'
out=T/('run_'+str(time.monotonic_ns()))
out.mkdir()
violations=[]
def no_network(event,args):
    if event in ('socket.connect','socket.bind','socket.sendto','socket.getaddrinfo','subprocess.Popen','os.system'):
        violations.append(event)
        raise RuntimeError('offline-only: '+event)
import platform
import numpy.testing
platform.processor()
sys.addaudithook(no_network)
if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('offline CPU assertions required')
import test_force_layer_v3_2 as force, test_runtime
import numpy as np
import episode, settings, runner, material_prompt, budget, worker432, guard432
from entry_v4_3_1 import update
import attribution_gate_v4_3 as gate
from XPolicyLab.policy.Libero_Agent_Lento import slow_ttt_v3 as slow, cooldown432 as cool
from XPolicyLab.policy.Libero_Agent_Lento import force_bridge,control_plane_v3,slow_lora_train_v2,lora_cpu_precheck_v2_1
from XPolicyLab.policy.Libero_Agent_Lento.slow_lora_ttt_v2 import ConfigV2
from force_layer_v3_3_wrapper import eligible, Mode
from material_bridge import Latch, placing, normalize
from budget import local,servo,motion
def read(path):return json.loads(path.read_text())
def save(path,item):
    with path.open('x') as f:json.dump(item,f,indent=2,allow_nan=False)
records=[]
def case(group,name,fn,*args):
    t=time.monotonic_ns()
    try:
        value=fn(*args)
        r=dict(passed=True,details=value)
    except Exception:
        r=dict(passed=False,traceback=traceback.format_exc())
    r.update(group=group,name=name,elapsed_ns=time.monotonic_ns()-t)
    records.append(r)
    print(group,name,r.get('traceback','OK'),flush=True)
    with (out/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')

def replay(key):
    source=FIX/key
    meta=read(FIX/'index.json')[key]
    number=int(key[-1]) if key!='material' else 1
    stream=out/key
    ep=stream/f'ep{number}'
    shutil.copytree(source,ep)
    stages=['physical_receipts']
    assert not (ep/'ttt_updates.jsonl').exists()
    assert len(gate.pair.rows(ep/'force_macros.jsonl'))==meta['count']>0
    def trace(rows):
        assert stages==['physical_receipts'] and rows
        stages.append('runtime_lineage')
        return original_trace(rows)
    def signals(p):
        assert stages[-1]=='runtime_lineage'
        assert (p/'LINEAGE.json').exists()
        assert len(gate.pair.rows(p/'ttt_updates.jsonl'))==meta['count']
        stages.append('derived_receipts_ready')
        return cool.signals(p)
    def decide(*a,**kw):
        assert stages[-1]=='derived_receipts_ready'
        stages.append('attribution_and_cooldown')
        return original_decide(*a,**kw)
    original_trace=gate.lineage
    original_decide=gate.decide
    ctrl=dict(planner_rounds=meta['rounds'],error=False,truncated=False)
    with patch.object(slow,'StreamControl',return_value=NS(state=lambda:dict(version=0))):
        manager=slow.SlowTTTV3(out,key,stream,'D-LoRA')
    with patch.object(gate,'lineage',trace),patch.object(gate,'decide',decide),patch.object(slow,'physical_signals',signals),patch.object(slow,'cpu_precheck',return_value={'divergent_neg_tokens':0}) as offline:
        u=update(manager,number,ep,ctrl)
    assert not u['rollback'] and stages[-1]=='attribution_and_cooldown',u.get('error')
    assert u['lora_update_s']==0 and offline.call_count==int(u['attribution']['route']=='slow_candidate')
    try:update(manager,number,ep,ctrl)
    except FileExistsError:pass
    else:raise AssertionError('duplicate accepted')
    s=u['physical_signals']
    if 'expected' in meta:
        expected=meta['expected']
        assert u['attribution']['route']==expected['route'] and meta['count']==expected['receipts_before_read']
    if key=='cool3':
        assert s['first_grasp_confirmed'] and s['first_lift_index']==4 and s['first_lift_valid']
        assert u['status']=='skipped_cooldown' and u['attribution']['cooldown']['stable']
    if key=='cool4':
        assert s['first_grasp_confirmed'] and s['first_lift_index']==4 and s['first_lift_event']=='GRASP_EMPTY'
        assert not s['first_lift_valid'] and u['status']!='skipped_cooldown' and not cool.cooldown_decision(ctrl,s,True)['stable']
        assert any(r['stable_lift_tare'] for r in gate.pair.rows(ep/'ttt_updates.jsonl')[5:])
    if key=='material':
        assert s['first_grasp_confirmed'] and s['first_lift_valid']
        assert any(r['action']['requested'].get('fragile') is True for r in gate.pair.rows(ep/'ttt_updates.jsonl'))
    return dict(sequence=stages,receipts=meta['count'],route=u['attribution']['route'],status=u['status'],signals=s,duplicate_blocked=True)
def trial(name,frag=True,held=True,enter=4,kp=52.5,phase='during_descent',total=10000,n=120,stop=None):
    output=out/'offline'/name;output.mkdir(parents=True)
    b=NS(facade=NS(steps=NS(count=0),args=NS(max_steps=total)),latch=NS(holding_fragile=frag),scope=[],
         adapter=NS(ctrl=NS(kp=[150,150,kp]),_in_recovery=False),
         layer=NS(expectation=NS(mode=Mode.FREE_SPACE,phase=phase),detector=NS(holding=held),early=False),current={},output=output)
    def step(action):
        b.facade.steps.count+=1
        if b.facade.steps.count>=enter:b.layer.expectation.mode=Mode.EXPECTED_CONTACT
        b.scope.append((frag,frag and held and b.facade.steps.count>=enter and kp==52.5 and phase=='during_descent'))
        if b.facade.steps.count==stop:p.env.terminated=True
    p=NS(env=NS(terminated=False,truncated=False,raw_obs=lambda:dict(robot0_eef_pos=[0.,0.,1.],robot0_gripper_qpos=[0.,0.])),_step_env=step)
    mv=local(motion.move_delta_lento,move_to_lento=servo(motion.move_to_lento,b))
    r=mv(p,[0.,0.,-.05],max_steps=n)
    assert r['steps_used']==b.facade.steps.count
    return b.current['step_budget']
def scaled(name,opts,n):
    result=trial(name,**opts)
    assert result['used']==n,result
    assert result['effective']==(360 if name=='terminal' else n)
    return result

def checks():
    for k,f in vars(force).items():
        if k.startswith('test_'):case('frozen_force',k,f)
    for name in unittest.defaultTestLoader.getTestCaseNames(test_runtime.LineageTest):
        case('lineage',name,getattr(test_runtime.LineageTest(name),name))
    for k in read(FIX/'index.json'):
        case('cooldown' if k.startswith('cool') else 'interface' if k=='material' else 'ordering',k,replay,k)
    for name,opts,target in [('regular',dict(frag=False),120),('free',dict(enter=121),120),('unheld',dict(held=False),120),
          ('hard',dict(kp=150.),120),('transit',dict(phase='during_transit'),120),('terminal',dict(stop=141),141),
          ('soft',dict(),360),('total',dict(total=135),135),('clip',dict(n=400),1000)]:
        case('budget',name,scaled,name,opts,target)

def make_bridge():
    det=force.detector()
    backend=force.Backend()
    layer=force.ActiveForceLayer(det,backend)
    applied=[]
    ctrl=NS(kp=np.array([150,150,52.5]),kd=np.array([25,25,14.49]))
    data=NS(time=0.,ctrl=np.zeros(7))
    ad=NS(layer=layer,ctrl=ctrl,inner=NS(_pre_action=lambda a,policy:applied.append(a.copy())),
          sim=NS(data=data),jp=np.eye(3,7),vi=np.arange(7),ai=np.arange(7),
          nominal=NS(actuator_ctrlrange=np.tile([-30.,30.],(7,1)),actuator_ctrllimited=np.ones(7)),
          _in_recovery=False,approach_speed=.03)
    def setup(self,*args,**kw):
        self.layer=layer
        self.adapter=ad
    with patch.object(force_bridge.ForceBridge,'__init__',setup):
        b=budget.BudgetBridge(None,None,None)
    return b,applied

def actuation():
    b,applied=make_bridge()
    d=b.layer.detector
    b.layer.begin_macro(force.Expectation())
    a=b.adapter
    slow=ff=total=0
    for flags in itertools.product([False,True],repeat=8):
        fragile,held,soft,k,down,z,ready,valid=flags
        b.latch.holding_fragile=fragile
        d.holding=held;d.tare_ready=ready;d.payload_kg=1.7 if valid else 0.
        b.layer.expectation=force.Expectation(Mode.EXPECTED_CONTACT if soft else Mode.FREE_SPACE,
                                              phase='during_descent' if down else 'during_transit')
        a.ctrl.kp[2]=52.5 if k else 150
        a.sim.data.ctrl[:]=0
        action=np.array([.03,-.09,-.4 if z else .4,0.,0.,0.,1.])
        a.inner._pre_action(action,True)
        wanted=all((fragile,held,soft,k,down,z))
        allowed=all((held,soft,k,ready,valid))
        total+=1;slow+=wanted;ff+=allowed
        expected=action.copy()
        if wanted:expected[2]=-.012*a.ctrl.kd[2]/52.5/.05
        np.testing.assert_allclose(applied[-1],expected)
        assert b.scope[-1][1]==wanted
        force_z=9.80665 if allowed else 0.
        assert b.ff_rows[-1]['force_requested_N']==force_z
        np.testing.assert_allclose(a.sim.data.ctrl,[0,0,force_z,0,0,0,0])
    for m in [0,-1,float('nan'),float('inf')]:
        d.payload_kg=m
        assert not eligible(a,d)
    d.payload_kg=.337
    a.jp[2]=np.arange(1.,8.)
    a.sim.data.ctrl[:]=0
    a.inner._pre_action(action,True)
    np.testing.assert_allclose(a.sim.data.ctrl,.337*9.80665*a.jp[2])
    a._in_recovery=True
    assert not eligible(a,d)
    a._in_recovery=False;b.layer.early=True
    assert not eligible(a,d)
    return dict(combinations=total,slow=slow,gravity=ff,free_max_N=0.,wrong_slow=0)

def safety(fragile,soft):
    b,_=make_bridge()
    d=b.layer.detector
    b.latch.event('close',0,fragile)
    b.layer.begin_macro(force.Expectation(phase='during_lift'))
    events=[]
    count=0
    def feed(n,gap,z,torque):
        nonlocal count
        for _ in range(n):
            pt=np.array([0.,0.,z])
            sample=force.sample(count*.002,closing=True,ee_position=pt,target_position=pt,finger_gap=gap,
                finger_effort=np.ones(2)*12,motor_torque=np.array([0.,0.,torque,0.,0.,0.,0.]))
            stop=b.layer.observe(sample)
            count+=1
            if b.layer.last_detection.grasp_event:events.append(b.layer.last_detection.grasp_event)
            if stop:break
    feed(150,.04,0.,0)
    assert d.holding and b.latch.holding_fragile==fragile and d.hold_gap is not None
    feed(300,.04,.10,3.)
    assert d.tare_ready and d.payload_kg>0,(d.tare_ready,d.payload_kg)
    mass=d.payload_kg
    b.layer.finish_macro()
    b.layer.begin_macro(force.Expectation(Mode.EXPECTED_CONTACT if soft else Mode.FREE_SPACE,
                        phase='during_descent' if soft else 'during_transit'))
    feed(100,.001,.10,3.)
    assert b.layer.early and 'SLIP_DROPPED' in events and not b.latch.holding_fragile
    assert len(b.observed)==count and all(x[0]==i*.002 for i,x in enumerate(b.observed))
    return dict(frames=count,detector_calls=len(b.observed),events=events,tare_kg=mass)
def collision(flag):
    b,_=make_bridge()
    b.latch.holding_fragile=flag
    b.layer.begin_macro(force.Expectation(phase='during_transit'))
    for j in range(250):
        stop=b.layer.observe(force.sample(j*.002,closing=True,target_position=np.array([0.,0.,.1]),
                           motor_torque=np.array([0.,0.,-12.,0.,0.,0.,0.])))
        if stop:break
    assert b.layer.early and b.layer.event=='UNEXPECTED_COLLISION' and len(b.observed)==j+1
    return dict(event=b.layer.event,frames=j+1,detector_calls=len(b.observed))

def prompt():
    template=D/'prompts'
    src=(template/'PROMPT_ORIGINAL.txt').read_text()
    expected=(template/'PROMPT_MATERIAL_FRAGILE.txt').read_text()
    assert material_prompt.modify(src)==expected
    policy=NS(render_stateless_code_prompt=lambda p,variables:src)
    shim=NS(CELL_GUARD=force_bridge.CELL_GUARD)
    material_prompt.install(policy,shim,out,template)
    assert policy.render_stateless_code_prompt(NS(full_feedback_layout='full_feedback.history_first.v1'),variables={})==expected
    log=[]
    obj=NS(set_gripper=lambda **kw:log.append(normalize(kw)))
    with patch.object(force_bridge,'CELL_GUARD',shim.CELL_GUARD):
        for code in ['"close",fragile=True','"open"','state="close"','gripper=-1,steps=20','+1,steps=12,fragile=True']:
            exec(force_bridge.guard_source('robo.set_gripper('+code+')'),dict(robo=obj))
    assert log==[({'gripper':1},True),({'gripper':-1},False),({'gripper':1},False),({'gripper':-1,'steps':20},False),({'gripper':1,'steps':12},True)]
    for invalid in [dict(state='close',fragile='True'),dict(state='close',gripper=1)]:
        try:normalize(invalid)
        except TypeError:pass
        else:raise AssertionError
    return log

def latch():
    for flag,cause in itertools.product((True,False),('open','reset','GRASP_EMPTY','SLIP_DROPPED')):
        l=Latch();l.event('close',0,flag)
        assert not l.holding_fragile
        l.event('GRASP_CONFIRMED',1)
        assert l.holding_fragile==flag
        l.event(cause,2)
        assert not l.holding_fragile and l.pending is None
    l=Latch();l.event('close',0,True);l.event('GRASP_EMPTY',1)
    assert not l.holding_fragile and l.pending is None
    return 9

def negative_tests():
    c=dict(planner_rounds=10,truncated=False,error=False)
    s=dict(first_lift_valid=True,first_grasp_confirmed=True,opening_collision_empty=False,physical_surprise_count=0,slip_count=0)
    for k,v in [('truncated',True),('error',True),('planner_rounds',26)]:
        assert not cool.cooldown_decision(dict(c,**{k:v}),s,False)['stable']
    for k,v in [('first_lift_valid',False),('slip_count',1),('opening_collision_empty',True),('first_grasp_confirmed',False)]:
        assert not cool.cooldown_decision(c,dict(s,**{k:v}),False)['stable']
    for m in [0,-1,None,float('inf'),float('nan'),True]:
        assert not cool.first_lift_valid(dict(stable_lift_tare=True,tared_payload_kg_est=m))
    assert not cool.first_lift_valid({})
    for k in ('gt_mass','native_success','stop_reason'):
        try:cool.cooldown_decision(dict(c,**{k:True}),s,False)
        except ValueError:pass
        else:raise AssertionError
    manager=NS(stream_root=out)
    ep=out/'missing';ep.mkdir()
    try:update(manager,1,ep,c)
    except ValueError:pass
    else:raise AssertionError
    return 'missing evidence, invalid mass, slip, truncation and supervision fields rejected'

def smoke(group):
    cfg=settings.settings(dict(V432_LANE='3',V432_ROOT='/scratch/run3'))
    spec=settings.episode_spec(cfg,group,'demo','black_bowl',1,40,7)
    bridge,policy=episode.assemble(spec.arm)
    assert bridge=={'A':None,'B':force_bridge.ForceBridge}.get(group,budget.BudgetBridge)
    assert (policy==episode.Prompt432)==(group=='D-Prompt')
    assert issubclass(policy,episode.TraceMixin)
    runner.bindings(cfg)
    assert spec.gateway.endswith(':18380') and runner.pairs.CPU_URL.endswith(':19072')
    assert spec.output==Path('/scratch/run3/streams/demo/ep1')
    assert spec.arm.slow=={'D-LoRA':'lora','D-Prompt':'prompt'}.get(group,'off')
    return vars(spec.arm)

def portability():
    ports=[];gpus=[]
    for lane in range(4):
        cfg=settings.settings(dict(V432_ROOT='/scratch/'+str(lane),V432_LANE=lane,V432_MODELS='/m'))
        data=settings.service_config(cfg)
        assert data['endpoints']['lento']['model']=='/m/Lento-1.0'
        assert data['endpoints']['fastseg']['options']['matcher_checkpoint']=='/m/SigLIP2'
        assert data['endpoints']['lento']['args']['default_chat_template_kwargs']['enable_thinking'] is False
        ports+=list(cfg.ports.values())
        gpus+=[cfg.gpus['planner'],cfg.gpus['worker']]
    assert len(set(ports))==24 and sorted(gpus)==list(range(8))
    for bad in [dict(V432_MOLMO_UTIL='nan'),dict(V432_CPU_PORT=18080),dict(V432_WORKER_GPU=0),dict(V432_GATEWAY_PORT=100000)]:
        try:settings.settings(bad)
        except ValueError:pass
        else:raise AssertionError
    cfg=settings.settings({'V432_ROOT':'/scratch/v432'})
    for bad in ['../other','bad/id','']:
        try:settings.episode_spec(cfg,'B',bad,'milk',1,0,7)
        except ValueError:pass
        else:raise AssertionError
    assert not any('fast_ttt' in name for name in sys.modules)
    assert (ConfigV2().validate().steps,ConfigV2().unlikelihood_coefficient)==(10,.5)
    assert len(force_bridge.frozen_audit()['source_sha256'])==6
    return dict(ports=ports,gpus=gpus)

def deployment():
    import importlib.util
    module=importlib.util.spec_from_file_location('launch432',D/'launch.py')
    launch=importlib.util.module_from_spec(module)
    module.loader.exec_module(launch)
    # Exercise the exact same descriptors with fake storage confined to this test.
    cfg=settings.settings({'V432_ROOT':'/scratch/mock','V432_MOLMO_UTIL':'.22','V432_LANE':'3',
                          'V432_MODELS':'/model-root','V432_FASTSAM_MODEL':'/custom/file.pt'})
    cfg.root=out/'prepare_test';cfg.control=cfg.root/'control';cfg.streams=cfg.root/'streams'
    with patch.object(launch.secrets,'token_hex',return_value='test-placeholder'):
        launch.prepare(cfg)
    conf=read(cfg.control/'settings.json')
    assert all(conf[k]==v for k,v in launch.descriptor(cfg).items())
    import yaml
    rendered=yaml.safe_load((cfg.control/'lento.yaml').read_text())
    assert rendered==settings.service_config(cfg)
    assert rendered['endpoints']['fastseg']['options']['detector_checkpoint']=='/custom/file.pt'
    assert rendered['endpoints']['molmo']['gpu_memory_utilization']==.22
    try:launch.prepare(cfg)
    except FileExistsError:pass
    else:raise AssertionError
    assert settings.episode_spec(cfg,'B','custom','native',1,0,7,['libero_object','7','milk_1','basket_1']).mass_kg is None
    return dict(port=rendered['gateway']['port'],deploy_only=True)

def run():
    checks()
    case('interface','render_and_lock_settings',deployment)
    from transactions import train_stage
    for flag in (False,True):case("transaction_stubs","prompt" if flag else "lora",train_stage,out/("mock_"+str(flag)),FIX/"black_bowl1",flag)
    case('physical','actuation',actuation)
    case('physical','latch',latch)
    case('interface','prompt',prompt)
    for flag in (False,True):
        for soft in (False,True):case('physical',f'slip_and_tare_{flag}_{soft}',safety,flag,soft)
        case('physical',f'free_collision_{flag}',collision,flag)
    case('interface','negative',negative_tests)
    for group in settings.ARMS:case('ablation',group,smoke,group)
    case('interface','portability',portability)
    groups={}
    for r in records:
        g=groups.setdefault(r['group'],dict(passed=0,total=0))
        g['total']+=1;g['passed']+=int(r['passed'])
    expected=dict(frozen_force=10,lineage=4,ordering=6,cooldown=2,interface=5,
                  budget=9,transaction_stubs=2,physical=8,ablation=5)
    passed=all(r['passed'] for r in records) and not violations and {k:v['total'] for k,v in groups.items()}==expected
    report=dict(passed=passed,groups=groups,passed_count=sum(r['passed'] for r in records),
                total=len(records),run=out.name,network_or_process_attempts=violations,
                episodes=0,worker_requests=0,records=records)
    print(groups)
    save(out/'GATE_RESULTS.json',report)
    return int(not passed)
if __name__=='__main__':raise SystemExit(run())
