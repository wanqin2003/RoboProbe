"""Limit prompt edits to the set_gripper declaration and two appended sentences."""
import difflib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RULES='''When closing on a fragile object (e.g., a glass bottle, ceramic bowl, or mug), call set_gripper("close", fragile=True) once at grasp time.
For non-fragile objects (e.g., cartons, milk cartons, plastic bottles, or wooden blocks) or when opening the gripper, keep the default fragile=False.'''
def modify(text):
 line=next(x for x in text.splitlines() if x.startswith('API REFERENCE: '))
 obj=json.loads(line[len('API REFERENCE: '):])
 assert sorted(obj['methods'])==['finish','ground','move_delta','move_pose','set_gripper']
 old=obj['methods']['set_gripper']
 new=dict(old)
 new['description']='set_gripper(state: str, fragile: bool = False). '+old['description']
 new['properties']=dict(state=dict(type='string',enum=['open','close']),fragile=dict(type='boolean',default=False),**old['properties'])
 del new['required']
 new['oneOf']=[{'required':['state']},{'required':['gripper']}]
 orig=json.dumps(old,ensure_ascii=False)
 assert text.count(orig)==1
 return text.replace(orig,json.dumps(new,ensure_ascii=False))+'\n'+RULES
def install(policy,force,output,reference):
 render=policy.render_stateless_code_prompt
 def wrapped(prompt,*,variables):
  original=render(prompt,variables=variables)
  assert prompt.full_feedback_layout=='full_feedback.history_first.v1'
  (output/'runtime_original.txt').write_text(original)
  expected=(reference/'PROMPT_ORIGINAL.txt').read_text()
  # Only the task instruction in the rendered System Prompt varies by scene.
  def template(text):
   import re
   return re.sub(r"^TASK: .*?$","TASK: {instruction}",text,flags=re.M)
  new=modify(original)
  if template(expected)!=template(original) or template(new)!=template((reference/'PROMPT_MATERIAL_FRAGILE.txt').read_text()):
   raise ValueError("Unexpected full_feedback template drift")
  return new
 policy.render_stateless_code_prompt=wrapped
 # Normalize positional parameters before RPent's keyword-only RPC; keep the abort/yield guard.
 marker='    def __getattr__(self,name):'
 assert force.CELL_GUARD.count(marker)==1
 force.CELL_GUARD=force.CELL_GUARD.replace(marker,'''    def set_gripper(self,*args,**kwargs):
        if len(args)>2:raise TypeError("set_gripper takes at most two positional arguments")
        if args:
            key='state' if isinstance(args[0],str) else 'gripper'
            if key in kwargs:raise TypeError("duplicate gripper command")
            kwargs[key]=args[0]
        if len(args)>1:
            key='fragile' if isinstance(args[1],bool) else 'steps'
            if key in kwargs:raise TypeError("duplicate argument")
            kwargs[key]=args[1]
        return self.__getattr__('set_gripper')(**kwargs)
'''+marker)
def normalize(args):
 raw=dict(args);flag=raw.pop('fragile',False)
 if type(flag) is not bool:raise TypeError('fragile must be a bool')
 if 'state' in raw:
  if 'gripper' in raw:raise TypeError('duplicate gripper command')
  raw['gripper']=raw.pop('state')
 v=raw['gripper']
 if isinstance(v,str):v={'close':1,'open':-1,'hold':0}[v]
 if isinstance(v,bool) or not isinstance(v,(float,int)) or not -1<=v<=1:raise ValueError('invalid gripper state')
 raw['gripper']=v
 return raw,flag
