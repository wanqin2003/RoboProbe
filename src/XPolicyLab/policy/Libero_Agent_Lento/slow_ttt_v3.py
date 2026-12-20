"""V3 attribution and namespaced transactions; frozen v2.1 learning unchanged."""
from __future__ import annotations
from dataclasses import asdict
import json,time
from pathlib import Path
from .control_plane_v3 import StreamControl,http,write,file_lock
from .slow_lora_ttt_v2 import ConfigV2
from .slow_lora_ttt_v2_1 import PhysicsVerifiedPairBuilderV21,cpu_precheck,pre_worker_status,clean
from .slow_lora_ttt_v2_cool import pair_fingerprint
from .cooldown432 import signals as physical_signals
from .attribution_gate_v3 import decide_attribution
from .dual_lora_gate_hotload import payload,syntax
from .slow_prompt_memory import MemoryBank,TokenCounter,extract_lesson

class PromptState:
    def state(self):
        return dict(model='RLinf/Lento-1.0',version=0,checkpoint=None)

class SlowTTTV3:
    def __init__(self,root,stream_id,stream_root,group):
        self.root=Path(root);self.stream_root=Path(stream_root);self.stream_id=stream_id;self.group=group
        self.control=PromptState() if group=="D-Prompt" else StreamControl(root,stream_id);self.config=asdict(ConfigV2())
        self.seen_path=self.stream_root/'seen_recovery_pairs.json'
        self.seen=set(json.loads(self.seen_path.read_text())) if self.seen_path.exists() else set()
    def after_episode(self,episode,episode_output,control):
        clean(control);started=time.perf_counter();out=self.stream_root/f'updates/ep{episode}';out.mkdir(parents=True,exist_ok=False)
        previous=self.control.state();report=dict(episode=episode,stream_id=self.stream_id,group=self.group,
            previous=previous,active=previous,status='starting',lora_update_s=0.,cpu_precheck_s=0.,hotload_and_precheck_s=0.,rollback=False)
        try:
            signals=physical_signals(episode_output);report['physical_signals']=signals
            pair=PhysicsVerifiedPairBuilderV21().build(episode,self.stream_root/'ttt_experience_buffer.jsonl',episode_output,out/'sample')
            report['sample']=pair;sample=json.loads(Path(pair['path']).read_text()) if pair['status']=='ready' else None
            fingerprint=pair_fingerprint(pair['path']) if sample else None
            decision=decide_attribution(sample,control,signals,pair_new=fingerprint not in self.seen)
            report['attribution']=decision
            if decision['route']!='slow_candidate':report.update(status=decision['status'],reason=decision['reason'])
            else:
                t=time.perf_counter()
                with file_lock(self.root/'control/cpu_precheck.lock'):
                    pre=cpu_precheck(pair['path'],out/'cpu_precheck')
                report['cpu_precheck_s']=time.perf_counter()-t
                report['cpu_precheck']=pre
                if pre_worker_status(pre)!='ready':report.update(status='skipped_no_divergence')
                elif self.group=='D-Prompt':
                    bank=MemoryBank(self.stream_root/'memory_bank.json');tokens=TokenCounter()
                    lesson=extract_lesson(sample,bank.state['next_number'],tokens)
                    report.update(bank.add(lesson,episode,fingerprint));report['memory']=bank.state
                elif self.group=='D-LoRA':
                    t=time.perf_counter()
                    try:trained=self.control.worker('/train',dict(sample=pair['path'],output=str(out/'training'),previous_adapter=previous['checkpoint'],config=self.config,gate=False))
                    finally:report['lora_update_s']=time.perf_counter()-t
                    report['training']=trained
                    if not trained.get('completed') or not trained.get('migration_passed'):report.update(status='rejected',rollback=True,rejection_stage='frozen_difference_token_guard')
                    else:
                        t=time.perf_counter();name=previous['prefix']+f'ep{episode}-g{previous["generation"]}'
                        try:
                            with self.control.inference(candidate=(name,trained['adapter'])) as lease:
                                request=payload(Path(pair['path']),lease['model']);write(out/'SYNTAX_REQUEST.json',request)
                                response=http(self.control.settings['planner_port'],'/v1/chat/completions',request);write(out/'SYNTAX_RESPONSE.json',response)
                                verdict=syntax(response);write(out/'SYNTAX_VERDICT.json',verdict)
                            self.control.commit(name,trained['adapter'],previous['generation']);report.update(status='accepted',rollback=False)
                        except Exception:
                            self.control.unload_candidate(name);raise
                        finally:report['hotload_and_precheck_s']=time.perf_counter()-t
                else:raise ValueError('This ablation cannot wake the slow layer')
                self.seen.add(fingerprint);write(self.seen_path,sorted(self.seen))
        except Exception as exc:report.update(status='rejected',rollback=True,error=dict(type=type(exc).__name__,message=str(exc)))
        report['active']=self.control.state();report['lora_pipeline_s']=time.perf_counter()-started
        report['management_s']=report['lora_pipeline_s']-sum(report[k] for k in ('lora_update_s','cpu_precheck_s','hotload_and_precheck_s'))
        write(out/'UPDATE_REPORT.json',report)
        with (self.stream_root/'update_history.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
        return report
