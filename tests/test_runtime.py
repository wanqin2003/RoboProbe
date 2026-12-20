import json,tempfile,unittest
from pathlib import Path
from runtime_lineage_v4_3 import RuntimeLineageRecorder

class Tools:
    def __init__(self):self.calls=[]
    def execute_tool(self,name,args):
        self.calls.append((name,args));return {'result':{'grounding':{'query':args.get('query'),'world_xyz':[.1,.2,.3]}},'physical':{'event_type':'FREE_DONE'}}

class LineageTest(unittest.TestCase):
 def test_if_else_only_executed_branch(self):
  r=RuntimeLineageRecorder();t=Tools();r.wrap_toolkit(t,lambda:(3,1))
  if True:t.execute_tool('ground',{'query':'rim'})
  else:t.execute_tool('ground',{'query':'interior'})
  self.assertEqual([x['query'] for x in r.records],['rim'])
 def test_loop_and_function(self):
  r=RuntimeLineageRecorder();t=Tools();r.wrap_toolkit(t,lambda:(4,2))
  def wrapped(q):return t.execute_tool('ground',{'query':q})
  for q in ('rim-a','rim-b'):wrapped(q)
  self.assertEqual([x['query'] for x in r.records],['rim-a','rim-b'])
  self.assertEqual([x['sequence'] for x in r.records],[1,2])
 def test_multicell_pose_reference(self):
  r=RuntimeLineageRecorder();t=Tools();r.wrap_toolkit(t,lambda:(1,1))
  pose=t.execute_tool('ground',{'query':'rim'})['result']['grounding']
  with r.invocation(2,1):t.execute_tool('move_pose',{'target':pose,'query':'rim'})
  self.assertEqual(r.records[0]['query'],'rim');self.assertEqual(r.records[1]['query'],'rim')
  self.assertIsNotNone(r.records[0]['result_pose'])
 def test_atomic_runtime_log(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'calls.jsonl';r=RuntimeLineageRecorder(p);t=Tools();r.wrap_toolkit(t,lambda:(8,7))
   t.execute_tool('set_gripper',{'gripper':1})
   x=json.loads(p.read_text());self.assertEqual((x['cell'],x['call']),(8,7))

if __name__=='__main__':unittest.main(verbosity=2)
