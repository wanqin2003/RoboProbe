"""v4.3.2 episode runner derived from v3. No post-hoc retry or replacement."""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import time
import traceback
import numpy as np
from XPolicyLab.policy.Libero_Agent_Lento.adapter import RoboProbeFacade, official_client, write_json
from XPolicyLab.policy.Libero_Agent_Lento.deploy import snapshot
from XPolicyLab.policy.Libero_Agent_Lento.force_verify_run import ForcePolicy
from XPolicyLab.policy.Libero_Agent_Lento.force_bridge import ForceBridge
from XPolicyLab.policy.Libero_Agent_Lento.physical_scene_v3 import OfflineEvaluationV3
import material_prompt
from XPolicyLab.policy.Libero_Agent_Lento import force_bridge as frozen_bridge

from XPolicyLab.policy.Libero_Agent_Lento.slow_prompt_memory import observed_injection
from XPolicyLab.policy.Libero_Agent_Lento.slow_lora_ttt import rows

from XPolicyLab.policy.Libero_Agent_Lento import policy as shared_policy


from settings import ROOT
from XPolicyLab.policy.Libero_Agent_Lento.prompt_memory_policy_fixed import PromptMemoryPolicyFixed
from budget import BudgetBridge

def assemble(arm):
    bridge={'off':None, 'v3.2':ForceBridge, 'v3.3':BudgetBridge}[arm.layer]
    if arm.material != (bridge is BudgetBridge) or (arm.slow!='off' and not arm.material):
        raise ValueError('inconsistent ablation')
    policy=Prompt432 if arm.slow=='prompt' else Policy432
    return bridge,policy

def run(args,active):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    bridge_cls,policy_cls=assemble(args.arm)
    if args.arm.material:
        material_prompt.install(shared_policy,frozen_bridge,output,ROOT/'prompts')
    if args.record_video:raise ValueError('video disabled')
    sink=None
    shared_policy.MODEL_ID=active['model']
    report=dict(schema='release.v4.3.2',status='starting',group=args.group,
        episode=args.episode,init_id=args.init_id,seed=args.seed,scene=args.kind,stream_id=args.stream_id,
        real_mass_kg=args.mass_kg,gripper_friction_factor=args.friction_factor,attempts=1,
        planner_limit=25,enable_thinking=False,model=active['model'],base_model='RLinf/Lento-1.0',lora_start=active,
        full_feedback_layout='full_feedback.history_first.v1',observer=False,
        record_video=args.record_video,gt_used_for_online_decisions=False,
        native_success=False,success=False,force_layer=args.arm.layer,
        fast_ttt=False,slow_ttt=args.arm.slow!='off',calibration_actions=0,calibration_cost_s=0.,surface_adaptation_enabled=False,video_frames=0)
    write_json(output/'report.json',report)
    started=time.perf_counter();timing=Counter();facade=bridge=policy=evaluation=None
    @contextmanager
    def phase(name):
        start=time.perf_counter()
        try:yield
        finally:timing[name]+=time.perf_counter()-start
    def timeout(signum,frame):raise TimeoutError('Registered episode wall limit 1800s exhausted; attempt retained')
    previous=signal.signal(signal.SIGTERM,timeout);signal.signal(signal.SIGALRM,timeout);signal.alarm(1800)
    try:
        with phase('environment_create_reset_s'):facade=RoboProbeFacade(args,output)
        facade._rpc['env.get_pad_contacts']=lambda:{'available':False,'scope':'GT annotations reserved for offline evaluation'}
        with phase('scene_setup_s'):
            nominal,scene=configure(facade,args.kind,args.target_object,args.receiver_object,args.mass_kg,output)
            write_json(output/'scene_setup.json',scene)
        # The scoring object is installed only as an AFTER-step sink. Neither
        # ForceBridge nor the slow updater is given it or its return values.
        with phase('offline_evaluation_init_s'):evaluation=OfflineEvaluationV3(facade.env,nominal,args.target_object,args.receiver_object,fragile=args.kind=='fragile')
        if bridge_cls:
            with phase('force_init_s'):
                sink=Offline500Hz(facade,output,nominal,args.target_object,args.receiver_object)
                bridge=bridge_cls(facade,output,nominal,truth_sink=sink)
        client=official_client(facade)
        with phase('warmup_reset_s'):client.reset()
        with phase('policy_init_s'):
            extra={'memory_root':args.root} if args.arm.slow=='prompt' else {}
            policy=policy_cls(client,output,bridge=bridge,gateway=args.gateway,max_turns=25,**extra)
            policy.toolkit.state.get_task().config.data.update(force_layer=args.arm.layer,fast_ttt=False,slow_ttt=args.arm.slow!='off',
                lora_model=active['model'],surface_adaptation_enabled=False,calibration_actions=0)
        with phase('snapshots_s'):initial=snapshot(client,output,'initial')
        original_after=facade.steps.after_step
        video_during_solve=0.
        def after_step(action,result):
            if original_after is not None:original_after(action,result)
            evaluation.after_step(action,result)
        facade.steps.after_step=after_step
        first_model=len(policy.meter.rows);first_env=len(facade.steps.durations)
        gt_before=evaluation.elapsed_s
        if sink:sink.in_solve=True
        t0=time.monotonic_ns()
        try:
            with phase('solve_wall_s'):result=policy.solve()
        finally:
            t1=time.monotonic_ns()
            if sink:sink.in_solve=False
            fine=sink.solve_elapsed_s if sink else 0.
            write_json(output/'CLOCK.json',dict(start_ns=t0,end_ns=t1,coarse_s=evaluation.elapsed_s-gt_before,fine_s=fine,
              pure_s=(t1-t0)/1e9-(evaluation.elapsed_s-gt_before)-fine))
        solve_models=policy.meter.rows[first_model:]
        planner=sum(r['elapsed_s'] for r in solve_models if r['role']=='planner')
        perception=sum(r['elapsed_s'] for r in solve_models if r['role']!='planner')
        env=sum(facade.steps.durations[first_env:])
        gt=evaluation.elapsed_s-gt_before
        algorithm=timing['solve_wall_s']-gt-fine-video_during_solve
        report.update(algorithm_e2e_s=algorithm,planner_s=planner,perception_s=perception,env_s=env,
            harness_other_s=algorithm-planner-perception-env,
            evaluation_during_solve_s=gt+fine,video_during_solve_s=video_during_solve,
            latency_scope='solve wall minus write-only offline GT and optional extra video; startup/cleanup separate',
            native_success=bool(client.check_success()),stop_reason=result.stop_reason,
            stop_info=result.stop_info,error=result.error,planner_stats=result.stats)
        report['truncated']=result.stop_reason in ('cell_budget','wall_budget_exhausted','token_window_exceeded','response_truncated')
        report['success']=bool(report['native_success'] and result.error is None and not report['truncated'])
        report['status']='completed' if report['success'] else ('truncated' if report['truncated'] else 'failed')
        
        if args.arm.slow=='prompt':
            report['observed_memory_injection']=observed_injection(output,policy.injection,policy.memory_tokens)
        report['actual_planner_models']=sorted({r['request']['data']['model']['name'] for path in (output/'trajectories').glob('*/planners.jsonl') for r in rows(path)})
        with phase('snapshots_s'):snapshot(client,output,'final')
    except BaseException as exc:
        if policy:policy.exception=exc
        report.update(status='timeout' if isinstance(exc,TimeoutError) else 'failed',
            error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(),success=False)
    finally:
        signal.alarm(0);signal.signal(signal.SIGTERM,previous)
        if policy:
            with phase('policy_cleanup_s'):
                try:policy.close()
                except Exception as exc:report['policy_cleanup_error']=str(exc)
        if bridge:
            with phase('force_evaluation_s'):
                events=Counter()
                for row in bridge.adapter.rows:
                    for kind in ('grasp_event','arm_event'):
                        if row[kind]:events[row[kind]]+=1
                tare=[r['payload_kg'] for r in bridge.adapter.rows if r['tare_ready']]
                estimate=float(np.median(tare)) if tare else None
                report.update(force_events=dict(events),slip_count=events['SLIP_DROPPED'],empty_count=events['GRASP_EMPTY'],
                    tared_payload_kg_est=estimate,tare_error_percent=abs(estimate-args.mass_kg)/args.mass_kg*100 if estimate is not None and args.mass_kg else None,
                    early_stops=sum(bool(m['physical']['early_stopped']) for m in bridge.macros))
            with phase('force_log_write_s'):
                bridge.close()
                if bridge_cls is ForceBridge:sink.close(output)
        else:
            report.update(force_events=None,slip_count=None,empty_count=None,tare_error_percent=None,tared_payload_kg_est=None)
        if evaluation:
            with phase('evaluation_log_write_s'):report['offline_gt_diagnostic']=evaluation.close(output)
            report['evaluation_gt_total_s']=evaluation.elapsed_s
        if facade:
            report['env_steps']=facade.steps.count
            report['env_step_total_s']=sum(facade.steps.durations)
            with phase('environment_cleanup_s'):facade.close()
        with phase('metrics_read_s'):
            models=rows(output/'model_calls.jsonl');calls=rows(output/'code_policy/calls.jsonl')
            report.update(planner_rounds=sum(r['role']=='planner' for r in models),
                model_calls_by_role=dict(Counter(r['role'] for r in models)),primitive_calls=len(calls),
                model_errors=[r for r in models if not r['ok']],code_cell_exceptions=[],physical_cell_yields=0)
            for path in sorted((output/'code_policy').glob('cell_*.json')):
                cell=json.loads(path.read_text())
                if cell.get('exception'):report['code_cell_exceptions'].append(dict(path=str(path),exception=cell['exception']))
                report['physical_cell_yields']+=bool(cell.get('physical_cell_yielded'))
        # Partial attempts retain the same clock decomposition, including an
        # interrupted solve. No failure is dropped from aggregate means.
        if 'algorithm_e2e_s' not in report and 'solve_wall_s' in timing and policy:
            solve_models=policy.meter.rows[first_model:]
            planner=sum(r['elapsed_s'] for r in solve_models if r['role']=='planner')
            perception=sum(r['elapsed_s'] for r in solve_models if r['role']!='planner')
            env=sum(facade.steps.durations[first_env:])
            gt=evaluation.elapsed_s-gt_before
            algorithm=timing['solve_wall_s']-gt-fine-video_during_solve
            report.update(algorithm_e2e_s=algorithm,planner_s=planner,perception_s=perception,env_s=env,
                harness_other_s=algorithm-planner-perception-env,evaluation_during_solve_s=gt+fine,
                video_during_solve_s=video_during_solve)
        report['total_no_video_s']=time.perf_counter()-started
        report['timing']=dict(timing)
        report['root_timer_gap_s']=report['total_no_video_s']-sum(timing.values())
        report['videos']=[]
        report['no_extra_recording_renders']=True
        write_json(output/'termination.json',dict(planner_rounds=report['planner_rounds'],
                   truncated=bool(report.get('truncated',False)),error=bool(report.get('error') or
                   report.get('policy_cleanup_error') or report['code_cell_exceptions'])))
        write_json(output/'report.json',report)
        print(json.dumps(report,ensure_ascii=False,default=str),flush=True)
    return 0 if report['success'] else 1


from scene import configure as ood_scene

from runtime_lineage_v4_3 import RuntimeLineageRecorder
from XPolicyLab.policy.Libero_Agent_Lento.force_bridge import legacy_view
from XPolicyLab.policy.Libero_Agent_Lento.io_neural_v4_2 import atomic_json as write
write_json=write

class TraceMixin:
    @contextmanager
    def code_policy(self):
        with super().code_policy() as (code,variables):
            recorder=RuntimeLineageRecorder(self.output/'runtime.jsonl')
            original=recorder.wrap_toolkit(self.toolkit,lambda:(code._session.cell,code._calls))
            try:yield code,variables
            finally:self.toolkit.execute_tool=original
class Policy432(TraceMixin, ForcePolicy):pass
class Prompt432(TraceMixin, PromptMemoryPolicyFixed):pass
class Offline500Hz:
    """Write-only evaluation sink, run strictly after physical observation."""
    def __init__(self,facade,output,nominal,target,receiver):
        from XPolicyLab.tools.force_probe_wrapper import ContactTruthReader
        self.reader=ContactTruthReader(legacy_view(facade.env,nominal),target,[receiver],[])
        self.file=(output/'offline_gt_500hz.jsonl').open('x')
        self.elapsed_s=self.solve_elapsed_s=0.;self.in_solve=False;self.peak=0.;self.samples=self.contacts=0

    def __call__(self,stamp,control,physics):
        started=time.perf_counter();flags,forces=self.reader.read(stamp,control,physics)
        self.peak=max(self.peak,float(forces['gt_obj_surface_normal_force']))
        self.contacts+=int(flags['gt_obj_surface_contact']);self.samples+=1
        self.file.write(json.dumps(dict(time_s=stamp,control_step=control,physics_step=physics,**flags,**forces))+'\n')
        duration=time.perf_counter()-started;self.elapsed_s+=duration
        if self.in_solve:self.solve_elapsed_s+=duration
        return {}

    def close(self,output):
        started=time.perf_counter();self.file.close();self.elapsed_s+=time.perf_counter()-started
        write(output/'OFFLINE_500HZ_REPORT.json',dict(samples=self.samples,gt_receiver_peak_N=self.peak,
            contact_samples=self.contacts,elapsed_s=self.elapsed_s,solve_elapsed_s=self.solve_elapsed_s,
            online_return_fields=[],scope='Post-decision write-only scoring; never returned to learning or cooldown'))



def configure(facade,kind,target,receiver,mass,output):
 if kind in ('semantic','fragile'):return ood_scene(facade,kind,target,receiver,mass,output)
 assert kind=='native' and mass is None
 return facade.env.sim.model.get_xml(),dict(setup='unmodified_native',mass_override=None,friction_override=None)
