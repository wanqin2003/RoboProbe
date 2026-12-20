"""Versioned v2 supervision/client. The v1 module and fast layer stay unchanged."""
from __future__ import annotations
import ast
from dataclasses import dataclass,asdict
import difflib
import hashlib
import json
import math
from pathlib import Path
import time
import urllib.error
import urllib.request
from .slow_lora_ttt import rows,write,assert_no_gt
@dataclass(frozen=True)
class ConfigV2:
    rank:int=8
    alpha:int=16
    steps:int=10
    learning_rate:float=2e-4
    unlikelihood_coefficient:float=.50
    gradient_clip:float=1.
    loss_formulation:str='positive SFT + divergent negative-token alternatives in the same positive forward'
    def validate(self,gate=False):
        if (self.rank,self.alpha,self.gradient_clip,self.learning_rate)!=(8,16,1.,2e-4):raise ValueError('Immutable v2 model configuration changed')
        if not (10<=self.steps<=(15 if gate else 12)):raise ValueError('Unregistered step count')
        if not .35<=self.unlikelihood_coefficient<=(.60 if gate else .50):raise ValueError('Unregistered UL coefficient')
        return self


def migration_v2(before,after):
    margin=after['normalized_logp_margin']-before['normalized_logp_margin']
    divergent=after['negative_divergent_mean_logp']-before['negative_divergent_mean_logp']
    return bool(math.isfinite(margin) and math.isfinite(divergent) and margin>0 and divergent<0)


def alternatives(positive,negative):
    """Map only differing negative tokens to their positive-prefix positions."""
    pairs=[]
    for tag,a,b,c,d in difflib.SequenceMatcher(a=list(positive),b=list(negative),autojunk=False).get_opcodes():
        if tag=='equal':continue
        for j in range(c,d):
            position=min(a+min(j-c,max(b-a-1,0)),len(positive)-1)
            if position>=0 and negative[j]!=positive[position]:pairs.append((position,int(negative[j])))
    return list(dict.fromkeys(pairs))


def full_request(request,trajectory,images):
    """Preserve every real opening text item and both images, in original order."""
    messages=[];image_index=0;proof=[]
    for message in request['messages']:
        for part in message['parts']:
            kind=part['part_kind'];value=part.get('content')
            if kind=='system-prompt':messages.append(dict(role='system',content=value));proof.append(value)
            elif kind=='user-prompt':
                content=[]
                for item in value if isinstance(value,list) else [value]:
                    if isinstance(item,str):content.append(dict(type='text',text=item));proof.append(item)
                    elif isinstance(item,dict) and item.get('kind')=='binary':
                        source=(trajectory/item['data']['path']).resolve();image=images[image_index];image_index+=1
                        if str(source)!=image['source'] or hashlib.sha256(source.read_bytes()).hexdigest()!=image['sha256']:
                            raise ValueError('Opening image is not the exact real artifact')
                        content.append(dict(type='image',image_path=image['path']))
                    else:raise ValueError('Unsupported real message part; cannot silently drop context')
                messages.append(dict(role='user',content=content))
            else:raise ValueError('Unsupported real message kind')
    if image_index!=2:raise ValueError('Exactly two real opening images are required')
    text='\n'.join(proof)
    if 'full_feedback.history_first.v1' not in text:raise ValueError('Wrong context layout')
    for forbidden in ('"gt_plate_normal_force"','"gt_body_z"','"gt_gripper_obj_contact"','"height_offset_m"'):
        if forbidden in text:raise ValueError('GT fields in real opening request')
    return messages,dict(exact_original_text_items=True,text_item_sha256=[hashlib.sha256(s.encode()).hexdigest() for s in proof],
        real_text_chars=sum(len(s) for s in proof),all_opening_state_and_map_rows_preserved=True,
        history_truncation=False,images_byte_exact=True)


