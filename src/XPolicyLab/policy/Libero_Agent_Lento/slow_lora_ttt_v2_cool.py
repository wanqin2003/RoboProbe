"""Task-independent cooldown. No simulator or evaluator imports."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from .slow_lora_ttt import rows,write,assert_no_gt


def cooldown_decision(control,signals,pair_ready,pair_new=True):
    """Use the user's permitted non-truncation branch, never GT success."""
    allowed={'planner_rounds','stop_reason','truncated','error'}
    if set(control)-allowed:raise ValueError('Only non-GT harness termination fields may enter cooldown')
    no_limit=(not control.get('truncated',False) and not control.get('error')
        and control['planner_rounds']<=25
        and control.get('stop_reason') not in ('cell_budget','wall_budget_exhausted','token_window_exceeded','response_truncated'))
    stable=bool(no_limit and signals['slip_count']==0 and not signals['opening_collision_empty'] and signals['first_grasp_confirmed'])
    valid_new=bool(pair_ready and pair_new and signals['physical_surprise_count']>0)
    if stable:return dict(skip=True,reason='stable_nontruncated_first_grasp_without_slip_or_opening_empty',stable=True,would_update_v2=valid_new)
    if not valid_new:return dict(skip=True,reason='no_new_valid_physics_verified_recovery_pair',stable=False,would_update_v2=False)
    return dict(skip=False,reason='new_physical_surprise_with_verified_recovery',stable=False,would_update_v2=True)

def pair_fingerprint(sample):
    content=json.loads(Path(sample).read_text());assert_no_gt(content)
    images={r['path']:r['sha256'] for r in content['images']}
    for message in content['messages']:
        if not isinstance(message['content'],list):continue
        for item in message['content']:
            if item.get('type')=='image':item['image_path']=images[item['image_path']]
    data=dict(messages=content['messages'],tools=content['tools'],positive=content['positive_code'],negative=content['negative_code'],
        images=[r['sha256'] for r in content['images']])
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

