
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
    r = robo.move_pose(target={'query': "leftmost yellow rim of the central black patterned bowl in the wrist image, at the nine o'clock point on its circular edge, not the partial bowl at bottom left", 'camera': 'wrist', 'offset_xyz': [0, 0, 0.025]}, gripper=-1)
except _LentoPhysicalYield:
    print('[LENTO_PHYSICAL_YIELD] remaining cell statements skipped; replan from the physical receipt')
