import os,json
from pathlib import Path
from XPolicyLab.policy.Libero_Agent_Lento.control_plane_v3 import PlannerControlGuard

class Guard(PlannerControlGuard):
    def __init__(self,app):
        control=Path(os.environ['V432_CONTROL'])
        super().__init__(app,json.loads((control/'settings.json').read_text())['control_key'],control.parent)
