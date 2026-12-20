"""Physical-event supervision, compact real context, and transactional hot LoRA.

No simulator/evaluator import is permitted here. Only physical experience,
accepted model code, real planner requests and their image artifacts are read.
"""
from __future__ import annotations
import ast
from dataclasses import asdict,dataclass
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import os
import subprocess
import time


SURPRISE=frozenset(('UNEXPECTED_COLLISION','GRASP_EMPTY','SLIP_DROPPED'))
PHYSICAL=frozenset(('move_pose','move_delta','set_gripper'))
FORBIDDEN=('gt_plate_normal_force','gt_body_z','gt_gripper_obj_contact','height_offset_m','broken_force_threshold_N')


@dataclass(frozen=True)
class SlowConfig:
    rank:int=8
    alpha:int=16
    steps:int=6
    learning_rate:float=2e-4
    unlikelihood_coefficient:float=.15
    gradient_clip:float=1.
    def validate(self):
        if (self.rank,self.alpha)!=(8,16) or not 5<=self.steps<=8:raise ValueError('Unregistered LoRA configuration')
        if not 1.5e-4<=self.learning_rate<=2e-4 or not .1<=self.unlikelihood_coefficient<=.2:raise ValueError('Unregistered update strength')
        return self


def write(path,data):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def rows(path):
    path=Path(path)
    return [json.loads(s) for s in path.read_text().splitlines() if s] if path.exists() else []


def assert_no_gt(data):
    if isinstance(data,dict):
        for k,v in data.items():
            if k.startswith('gt_') or k in FORBIDDEN:raise ValueError('GT field supplied to the online updater')
            assert_no_gt(v)
    elif isinstance(data,(list,tuple)):
        for v in data:assert_no_gt(v)


def task_from_text(text):
    values=[]
    for match in re.finditer(r'"task"\s*:\s*',text):
        try:value=json.JSONDecoder().raw_decode(text[match.end():])[0]
        except json.JSONDecodeError:continue
        if isinstance(value,str):values.append(value)
    if not values or len(set(values))!=1:raise ValueError('Missing or ambiguous real task instruction')
    return values[0]


def same_real_program(accepted_source,emitted):
    tree=ast.parse(accepted_source)
    if any(isinstance(n,ast.ClassDef) and n.name=='_LentoPhysicalYield' for n in tree.body):
        tail=tree.body[-1]
        if not isinstance(tail,ast.Try) or not any(isinstance(h.type,ast.Name) and h.type.id=='_LentoPhysicalYield' for h in tail.handlers):
            raise ValueError('Unrecognized physical early-yield wrapper')
        tree=ast.Module(body=tail.body,type_ignores=[])
    return ast.dump(tree,include_attributes=False)==ast.dump(ast.parse(emitted),include_attributes=False)


def compact_request(request,trajectory,output):
    systems=[];content=[];images=[];task=None;caption=None;original_chars=0
    for message in request['messages']:
        for part in message['parts']:
            kind=part['part_kind'];value=part.get('content')
            if kind=='system-prompt':systems.append(dict(role='system',content=value));continue
            if kind!='user-prompt':raise ValueError('Do not silently discard an unsupported real message')
            for item in value if isinstance(value,list) else [value]:
                if isinstance(item,str):
                    original_chars+=len(item)
                    if 'FULL_FEEDBACK ' in item:task=task_from_text(item)
                    elif item.startswith('Current camera:'):caption=item
                elif isinstance(item,dict) and item.get('kind')=='binary':
                    source=(trajectory/item['data']['path']).resolve()
                    if not source.is_relative_to(trajectory.resolve()):raise ValueError('Unsafe image artifact path')
                    destination=output/f'image-{len(images)}.png';shutil.copyfile(source,destination)
                    images.append(dict(source=str(source),path=str(destination),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
                    if caption:content.append(dict(type='text',text=caption));caption=None
                    content.append(dict(type='image',image_path=str(destination)))
                else:raise ValueError('Unsupported real observation content')
    if len(images)!=2 or not systems or not task:raise ValueError('A real system, task and two current images are required')
    messages=systems+[dict(role='user',content=[dict(type='text',text='Task: '+task)]+content)]
    tools=[dict(type='function',function=dict(name=t['name'],description=t['description'],parameters=t['parameters_json_schema']))
        for t in request['model_request_parameters']['function_tools']]
    return messages,tools,images,dict(task=task,original_user_text_chars=original_chars,
        compact_user_text_chars=sum(len(p['text']) for p in messages[-1]['content'] if p['type']=='text'),
        system_sha256=[hashlib.sha256(m['content'].encode()).hexdigest() for m in systems],
        history_and_state_table_removed=True,live_inference_context_unchanged=True)


def negative_divergent_mask(positive_ids,negative_ids):
    mask=[True]*len(negative_ids)
    for _,b,length in difflib.SequenceMatcher(a=list(positive_ids),b=list(negative_ids),autojunk=False).get_matching_blocks():
        mask[b:b+length]=[False]*length
    return mask


def migration_passed(before,after):
    finite=all(__import__('math').isfinite(v) for d in (before,after) for v in d.values() if isinstance(v,(int,float)))
    return bool(finite and after['positive_mean_logp']>before['positive_mean_logp']
        and after['negative_mean_logp']<before['negative_mean_logp'])


