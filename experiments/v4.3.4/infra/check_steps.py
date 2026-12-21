from pathlib import Path
import json,statistics,collections
rows=json.load(open('summary.json'))['rows']
for g in ('B','B+','D-LoRA'):
 allclose=[]
 for r in rows:
  if r['group']!=g or r['task']!='black_bowl':continue
  p=Path(r['source']);cmd=p/'commands.json'
  rt=[v['arguments'] for v in map(json.loads,open(p/'runtime.jsonl')) if v['tool']=='set_gripper' and v['arguments'].get('gripper') in (1,'close')]
  macros=[v for v in map(json.loads,open(p/'force_macros.jsonl')) if v['tool']=='set_gripper' and v['arguments'].get('gripper') in (1,'close')]
  if cmd.exists():assert rt==[c['arguments'] for c in json.load(open(cmd)) if c['state']=='close']
  calls=[v.get('steps') for v in rt]
  assert calls==[m['arguments'].get('steps') for m in macros]
  print(g,r['init_id'],cmd.exists(),calls,[m['env_end']-m['env_start'] for m in macros], [i.get('fragile') for i in rt] if g!='B' else '')
  allclose+=rt
 print(g,'all',collections.Counter(c.get('steps') for c in allclose),'fragile',collections.Counter(c.get('steps') for c in allclose if c.get('fragile')))
