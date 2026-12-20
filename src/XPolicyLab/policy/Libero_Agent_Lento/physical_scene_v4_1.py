"""Preregistered physical OOD only; no visual calibration translation."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from .physical_scene_v3 import configure_v3


def configure_physical_v41(facade, kind, target, receiver, mass, *, output):
    # The immutable v3 scene constructor establishes verified inertia,
    # contact priority and collision-only height. Restore the ORIGINAL RPC
    # callable, rather than adding an inverse numerical camera translation.
    original_camera_rpc = facade._rpc['env.get_camera_meta']
    nominal, scene = configure_v3(facade, kind, target, receiver, mass)
    if kind == 'continuous':
        facade._rpc['env.get_camera_meta'] = original_camera_rpc
        scene['projection'] = dict(world_projection_translation_m=[0.,0.,0.],
            rgb_depth_pixels_modified=False, original_camera_RPC_restored=True)
    if kind == 'fragile':
        path=Path(__file__).resolve().parents[3]/'collision_cache_r3.py'
        spec=importlib.util.spec_from_file_location('derived_cache_v41', path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        scene['collision_cache_refresh']=module.refresh_collision_cache(facade,Path(output)/'collision_cache')
    scene['schema']='physical_scene.v4.1'
    return nominal,scene
