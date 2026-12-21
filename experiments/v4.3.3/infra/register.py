"""Catalog only, never pass the manifest to the controller."""
import os,json
from pathlib import Path
def register():
    from settings import TASKS
    rows=json.loads((Path(os.environ['V432_ROOT'])/'matrix.json').read_text())
    for r in rows:
        val=tuple(r[k] for k in ('suite','task_id','kind','target_object','receiver_object','mass_kg','friction_factor','init','episodes'))
        if r['task'] in TASKS and TASKS[r['task']][:7]!=val[:7]:raise ValueError('scene alias')
        TASKS.setdefault(r['task'],val)
