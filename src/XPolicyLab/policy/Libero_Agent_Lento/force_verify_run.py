from contextlib import contextmanager
from .policy import LentoPolicy
from .force_bridge import install_cell_guard
class ForcePolicy(LentoPolicy):
    def __init__(self,*args,bridge=None,**kwargs):
        self.bridge=bridge
        super().__init__(*args,**kwargs)
        if bridge is not None:
            bridge.attach_toolkit(self.toolkit)
            self.toolkit.state.get_task().config.data['force_layer']='frozen_v3.2'
    @contextmanager
    def code_policy(self):
        with super().code_policy() as (code,variables):
            if self.bridge is not None:install_cell_guard(code,self.bridge)
            yield code,variables


