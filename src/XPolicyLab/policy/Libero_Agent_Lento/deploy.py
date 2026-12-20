"""Run one audited official or RoboProbe-bridged, model-driven episode."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import traceback

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from .adapter import RoboProbeFacade, StepAudit, official_client, json_value, write_json


def snapshot(client, output, label):
    from robots.libero.lento.observation import convert_libero_rgbd
    raw=client.raw_obs()
    data={k:np.asarray(raw[k]) for k in ('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos')}
    for camera in ('agentview','robot0_eye_in_hand'):
        rgb,depth=client.render_camera(camera,height=512,width=512,depth=True)
        meta=client.get_camera_meta(camera,height=512,width=512)
        rgb,depth,world,k,ext=convert_libero_rgbd(rgb,depth,meta)
        for key,arr in [('rgb',rgb),('depth',depth),('world',world),('K',k),('extrinsic',ext)]:
            data[f'{camera}_{key}']=arr
        Image.fromarray(rgb).save(output/f'{label}_{camera}.png')
    np.savez_compressed(output/f'{label}.npz',**data)
    return data


