"""Conservative event/affordance attribution; no evaluator or simulator access."""
from __future__ import annotations
import re
from .slow_prompt_memory import code_queries
from .slow_lora_ttt_v2_1 import clean
from .slow_lora_ttt_v2_cool import cooldown_decision

REGIONS={
    'boundary':{'rim','edge','lip','border'},'interior':{'interior','inside','inner','floor'},
    'handle':{'handle','grip'},'neck':{'neck'},'side':{'side','face','panel'},
    'top':{'top','upper','lid','cap'},'base':{'bottom','base'},'center':{'center','centre','middle','central'}}

def affordance(query):
    subject=re.split(r'\b(?:below|above|between|not|beside|behind|in front of|next to)\b',query.casefold(),maxsplit=1)[0]
    words=set(re.findall(r'[a-z]+',subject))
    for name in ['handle','neck','boundary','interior','side','top','base','center']:
        if words&REGIONS[name]:return name
    return 'unknown'

def semantic_affordance(query):
    region=affordance(query)
    return 'exterior_surface' if region in ('top','side','base','center') else region

def subject_words(query):
    subject=re.split(r'\b(?:below|above|between|not|beside|behind|in front of|next to)\b',query.casefold(),maxsplit=1)[0]
    stop=set('the a an of in on at to from and with image wrist agentview left right leftmost rightmost topmost bottommost directly patterned'.split())
    regions=set().union(*REGIONS.values())
    return set(re.findall(r'[a-z]+',subject))-stop-regions

def anchor_key(query):
    text=' '.join(re.findall(r'[a-z0-9]+',query.casefold()))
    return affordance(query)+':'+text

def decide_attribution(sample,control,signals,*,pair_new=True,geometry_update=None):
    clean(control);clean(signals)
    ready=sample is not None
    cooling=cooldown_decision(control,signals,ready,pair_new)
    if cooling['skip']:return dict(route='silent',status='skipped_cooldown',reason=cooling['reason'],cooldown=cooling)
    clean(sample)
    failed=code_queries(sample['negative_code']);recovered=code_queries(sample['positive_code'])
    a=failed[-1] if failed else '';b=recovered[-1] if recovered else ''
    fa,fb=semantic_affordance(a),semantic_affordance(b);event=sample['evidence']['surprise']
    geo_explains=bool(geometry_update and geometry_update.get('updated'))
    if geo_explains:return dict(route='fast',status='continuous_geometric_residual',reason='same-anchor bounded micro-recovery identified a geometric residual',failed_query=a,recovered_query=b)
    if event=='SLIP_DROPPED':return dict(route='fast',status='load_slip_boundary',reason='Load/slip evidence is assigned to the dynamics head, not weight updates',failed_query=a,recovered_query=b)
    if fa!='unknown' and fb!='unknown' and fa!=fb:
        return dict(route='slow_candidate',status='discrete_affordance_recovery',failed_query=a,recovered_query=b,
            failed_affordance=fa,recovered_affordance=fb,reason='Distinct semantic target affordance plus physically verified recovery; CPU token gate still required')
    if event in ('SLIP_DROPPED','GRASP_EMPTY') or (a and b and fa==fb):
        return dict(route='fast',status='continuous_load_or_same_anchor_adjustment',failed_query=a,recovered_query=b,
            reason='No verified discrete affordance change; no LoRA job')
    return dict(route='silent',status='unresolved_attribution',reason='Insufficient semantic evidence; do not manufacture a slow-layer label',failed_query=a,recovered_query=b)
