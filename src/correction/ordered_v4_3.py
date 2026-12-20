from pathlib import Path
import json
def read(path):return json.loads(path.read_text())
from attribution_gate_v4_3 import record,extensions,decide,slow,pair,lineage


from XPolicyLab.policy.Libero_Agent_Lento.io_neural_v4_2 import atomic_json
from contextlib import contextmanager


@contextmanager
def ordered(episode,ep,stream):
    # The physical evidence must exist BEFORE either signals or builder read it.
    buffer=stream/'ttt_experience_buffer.jsonl'
    assert not (ep/'ttt_updates.jsonl').exists()
    trace=record(ep,episode,buffer)
    assert len(pair.rows(ep/'ttt_updates.jsonl'))==len(pair.rows(ep/'force_macros.jsonl'))>0
    with extensions():
        original=slow.PhysicsVerifiedPairBuilderV21
        class Prepared(pair.PhysicsVerifiedPairBuilderV21):
            def build(self,episode,experience_path,episode_output,output):
                assert Path(episode_output)==ep and Path(experience_path)==buffer
                res=super().build(episode,experience_path,episode_output,output)
                if res['status']=='ready':
                    path=Path(res['path']);sample=read(path)
                    phys=[r for r in trace if r['tool'] in pair.PHYSICAL]
                    sample['executed_lineage']={k:phys[sample['slice'][k+'_start']]['ancestor'] for k in ['negative','positive']}
                    pair.clean(sample);atomic_json(path,sample)
                return res
        slow.PhysicsVerifiedPairBuilderV21=Prepared
        try:yield
        finally:slow.PhysicsVerifiedPairBuilderV21=original

