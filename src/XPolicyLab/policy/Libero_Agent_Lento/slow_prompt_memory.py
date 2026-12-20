"""Physical-event episodic memory: CPU parsing only, no model/GT/worker calls."""
from __future__ import annotations
import ast,hashlib,json,re,sys,time,urllib.request
from pathlib import Path
from .slow_lora_ttt import rows,write
from .slow_lora_ttt_v2_1 import PhysicsVerifiedPairBuilderV21,clean

PLANNER_URL=None
BASE='RLinf/Lento-1.0'
LESSON_TOKENS=60
MAX_MEMORIES=3
HEADER='\n\n[Physics-Verified Episodic Memory]\n'
FOOTER='\n[End Physics-Verified Episodic Memory]'

class TokenCounter:
    """The hot Planner's CPU tokenizer endpoints; never chat generation."""
    def __init__(self):self.cache={};self.rpc_count=0
    def call(self,path,data):
        self.rpc_count+=1
        req=urllib.request.Request(PLANNER_URL+path,data=json.dumps(dict(model=BASE,**data)).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=30) as response:return json.load(response)
    def encode(self,text):
        if text not in self.cache:self.cache[text]=self.call('/tokenize',dict(prompt=text,add_special_tokens=False))['tokens']
        return self.cache[text]
    def decode(self,tokens):return self.call('/detokenize',dict(tokens=tokens))['prompt']
    def count(self,text):return len(self.encode(text))

def literal(node,names):
    if isinstance(node,ast.Name):return names.get(node.id)
    try:return ast.literal_eval(node)
    except (ValueError,TypeError):return None

def code_queries(code):
    """Ordered literal targets, including safe local dict/name aliases."""
    tree=ast.parse(code);names={};result=[]
    for statement in tree.body:
        if isinstance(statement,ast.Assign):
            value=literal(statement.value,names)
            for target in statement.targets:
                if isinstance(target,ast.Name):names[target.id]=value
        calls=sorted((n for n in ast.walk(statement) if isinstance(n,ast.Call)),key=lambda n:(n.lineno,n.col_offset))
        for call in calls:
            if not (isinstance(call.func,ast.Attribute) and isinstance(call.func.value,ast.Name) and call.func.value.id=='robo'):continue
            if call.func.attr not in ('ground','move_pose'):continue
            args={}
            for kw in call.keywords:
                value=literal(kw.value,names)
                if kw.arg:args[kw.arg]=value
                elif isinstance(value,dict):args.update(value)
            q=args.get('query') if call.func.attr=='ground' else args.get('target',{}).get('query') if isinstance(args.get('target'),dict) else None
            if isinstance(q,str) and q.strip():result.append(' '.join(q.split()))
    return result

def lesson_text(number,failed,recovered,event):
    return f'[Physics-Verified Lesson #{number}]: Targeting "{failed}" caused {event}; switching directly to "{recovered}" achieved stable grasp and lift. Prefer the verified strategy from the first attempt.'

def clipped(text,budget,tokens):
    ids=tokens.encode(text)
    if len(ids)<=budget:return text
    head=max(1,(budget-1+1)//2);tail=max(1,(budget-1)//2)
    return tokens.decode(ids[:head]).rstrip()+' … '+tokens.decode(ids[-tail:]).lstrip()

def extract_lesson(sample,number,tokens):
    clean(sample)
    evidence=sample['evidence'];kind=evidence['surprise']
    if kind not in ('UNEXPECTED_COLLISION','GRASP_EMPTY','SLIP_DROPPED') or not evidence.get('grasp_confirmed') or not evidence.get('stable_lift_tare'):
        raise ValueError('A physical surprise and clean grasp/tare recovery are mandatory')
    links=sample['executed_lineage']
    negative,positive=([links[k]['query']] if (links.get(k) or {}).get('query') else [] for k in ('negative','positive'))
    if not negative or not positive:return dict(status='skipped_no_query',reason='No literal decision target in the causal pair')
    failed,recovered=negative[-1],positive[-1]
    normalize=lambda s:' '.join(s.casefold().split())
    if normalize(failed)==normalize(recovered):return dict(status='skipped_no_query_divergence',reason='Identical queries do not support a targeting lesson')
    budgets=[len(tokens.encode(failed)),len(tokens.encode(recovered))]
    for _ in range(sum(budgets)+1):
        shown=[clipped(failed,budgets[0],tokens),clipped(recovered,budgets[1],tokens)]
        text=lesson_text(number,*shown,kind);count=tokens.count(text)
        if count<=LESSON_TOKENS:break
        longest=max(range(2),key=lambda i:budgets[i])
        if budgets[longest]<=3:raise ValueError('Fixed lesson template cannot fit the registered token limit')
        budgets[longest]-=1
    else:raise ValueError('Lesson token bounding did not converge')
    identity=hashlib.sha256(json.dumps([normalize(failed),normalize(recovered),kind]).encode()).hexdigest()
    return dict(status='ready',key=identity,number=number,text=text,tokens=count,
        failed_query=failed,recovered_query=recovered,shown_failed_query=shown[0],shown_recovered_query=shown[1],
        queries_shortened=shown!=[failed,recovered],physical_event=kind,
        verified_events=['GRASP_CONFIRMED','stable_lift_tare'],
        negative_code_sha256=hashlib.sha256(sample['negative_code'].encode()).hexdigest(),
        positive_code_sha256=hashlib.sha256(sample['positive_code'].encode()).hexdigest())

class MemoryBank:
    def __init__(self,path):
        self.path=Path(path)
        self.state=json.loads(self.path.read_text()) if self.path.exists() else dict(schema='physics_verified_episodic_memory.v1',next_number=1,memories=[],seen_pair_fingerprints=[])
        clean(self.state)
        if self.state['schema']!='physics_verified_episodic_memory.v1' or len(self.state['memories'])>MAX_MEMORIES:raise ValueError('Invalid memory state')
    def block(self):
        memories=self.state['memories']
        return HEADER+'\n'.join(m['text'] for m in memories)+FOOTER if memories else ''
    def add(self,lesson,episode,pair_key):
        if lesson['status']!='ready':return dict(status=lesson['status'],changed=False)
        if any(m['key']==lesson['key'] for m in self.state['memories']):return dict(status='skipped_duplicate',changed=False)
        note=dict(lesson,source_episode=episode)
        self.state['memories']=(self.state['memories']+[note])[-MAX_MEMORIES:]
        self.state['next_number']+=1;self.state['seen_pair_fingerprints'].append(pair_key)
        clean(self.state);write(self.path,self.state)
        return dict(status='accepted',changed=True,lesson=note)

def make_injection(instruction,bank,tokens):
    start=time.perf_counter();block=bank.block();augmented=instruction+block
    base=tokens.count(instruction) if block else None
    count=tokens.count(augmented) if block else None
    memories=bank.state['memories']
    if any(tokens.count(m['text'])>LESSON_TOKENS for m in memories):raise ValueError('Stored memory exceeds the locked token budget')
    return dict(memory_count=len(memories),memory_block=block,original_instruction=instruction,user_message=augmented,
        lesson_token_counts=[m['tokens'] for m in memories],memory_block_tokens=tokens.count(block) if block else 0,
        added_user_tokens=count-base if block else 0,
        token_scope='Exact vLLM base tokenizer, add_special_tokens=False; full opening user instruction with vs without memory',
        source_episodes=[m['source_episode'] for m in memories],bank_snapshot=bank.state,prepare_s=time.perf_counter()-start)

def observed_injection(output,injection,tokens):
    files=list(Path(output).glob('trajectories/*/planners.jsonl'))
    if not files:return dict(observed=False,reason='No planner request was made')
    first=rows(files[0])[0];request=first['request']['data'];texts=[]
    for message in request['messages']:
        for part in message['parts']:
            if part['part_kind']!='user-prompt':continue
            value=part['content'];texts.extend(x for x in (value if isinstance(value,list) else [value]) if isinstance(x,str))
    block=injection['memory_block'];occurrences=sum(t.count(block) for t in texts) if block else 0
    if block and occurrences!=1:raise ValueError('Memory was not injected exactly once into the real opening user request')
    delta=sum(tokens.count(t)-tokens.count(t.replace(block,'')) for t in texts if block and block in t)
    return dict(observed=True,planner_id=first['planner_id'],request_model=request['model']['name'],memory_occurrences=occurrences,
        actual_memory_block=block,actual_added_user_text_tokens=delta,lesson_count=injection['memory_count'],
        token_scope='Actual first-request user text items with memory versus the same items with the exact block removed',
        user_text_sha256=[hashlib.sha256(t.encode()).hexdigest() for t in texts])
