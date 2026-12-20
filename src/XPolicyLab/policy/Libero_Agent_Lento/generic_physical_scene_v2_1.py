"""Unified evaluation names, kept outside every online detector and updater."""
from __future__ import annotations
import sys
from .generic_physical_scene import configure_scene,GenericStreamEvaluation
from .force_bridge import ROOT,legacy_view

def support_geometries(names):
    available=set(names)
    return [name for name in ('table_collision','floor') if name in available]

class UnifiedStreamEvaluation(GenericStreamEvaluation):
    def __init__(self,env,nominal_xml,target_object,receiver_object):
        # The previous evaluation implementation already isolates its data
        # behind an AFTER-step callback. Only scene-name resolution is unified.
        super().__init__(env,nominal_xml,target_object,receiver_object)
        self.support_geoms=support_geometries(env.sim.model.geom_names)
        self.target_object=target_object;self.receiver_object=receiver_object

class PreflightFailure(RuntimeError):pass

def launch_after_checks(checks,launch):
    for name,check in checks:
        value=check()
        if not value:raise PreflightFailure('Required preflight failed: '+name)
    return launch()

def require_passed(manifest,expected_slots=None):
    if not manifest.get('passed'):raise PreflightFailure('Integration manifest did not pass')
    if manifest.get('LLM_calls')!=0:raise PreflightFailure('Integration manifest is not zero-LLM')
    if expected_slots is not None and manifest.get('checked_slots')!=expected_slots:
        raise PreflightFailure('Integration manifest does not cover the formal slots')
