
class _LentoPhysicalYield(BaseException):
    pass
def _lento_has_yield(x):
    if isinstance(x,dict):
        return x.get('force_abort_cell') is True or any(_lento_has_yield(v) for v in x.values())
    if isinstance(x,(list,tuple)):
        return any(_lento_has_yield(v) for v in x)
    return False
class _LentoForceRobo:
    def __init__(self, original):
        self.original=original
    def __getattr__(self,name):
        fn=getattr(self.original,name)
        def checked(**kwargs):
            result=fn(**kwargs)
            if _lento_has_yield(result):
                raise _LentoPhysicalYield()
            return result
        return checked
robo=_LentoForceRobo(robo)
try:
    r = robo.move_delta(dxyz=[0, 0, 0.1], gripper=-1)
    r = robo.ground(query='center of the black bowl interior immediately above the red-rimmed plate in agentview, not the separate bowl at far right', camera='agentview')
except _LentoPhysicalYield:
    print('[LENTO_PHYSICAL_YIELD] remaining cell statements skipped; replan from the physical receipt')
