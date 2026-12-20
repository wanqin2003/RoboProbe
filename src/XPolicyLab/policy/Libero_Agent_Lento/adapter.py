"""RoboProbe environment initialization, official RPent env client contract.

All primitive control reaches StepAudit.step; a future controller can replace
before_step without hiding, batching, or bypassing the underlying env.step.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
import uuid
from types import SimpleNamespace
from typing import Callable

import numpy as np

from rpent.components.env.facade import BaseEnvFacade
from robots.libero.env_client import LiberoEnvClient
from XPolicyLab.policy.Libero_Agent_L3_Inspect_EEF.deploy import create_environment, write_json
from XPolicyLab.utils.process_data import get_robot_action_dim_info


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


class StepAudit:
    """One visible interception point for every real simulator step."""

    def __init__(self, step: Callable, output: Path, *, before_step=None, after_step=None):
        self._step = step
        self.before_step = before_step
        self.after_step = after_step
        self.count = 0
        self.durations = []
        self.output = output
        output.parent.mkdir(parents=True, exist_ok=True)
        self._log = output.open('x', encoding='utf-8')

    def step(self, action):
        proposed = np.asarray(action, dtype=np.float64).copy()
        applied = proposed.copy() if self.before_step is None else np.asarray(self.before_step(proposed.copy()))
        if applied.shape != proposed.shape or not np.isfinite(applied).all():
            raise ValueError('Invalid action from the control interception hook')
        started = time.perf_counter()
        result = self._step(applied)
        elapsed = time.perf_counter() - started
        self.count += 1
        self.durations.append(elapsed)
        observation = result[0]
        proprio = observation.get('states')
        if proprio is None and 'robot0_eef_pos' in observation:
            from rlinf.envs.sim.libero.utils import quat2axisangle
            proprio = np.concatenate([observation['robot0_eef_pos'],
                quat2axisangle(np.asarray(observation['robot0_eef_quat']).copy()),
                observation['robot0_gripper_qpos']]).astype(np.float32)
        self._log.write(json.dumps({'step': self.count, 'proposed': proposed, 'applied': applied,
                                   'elapsed_s': elapsed, 'post_step_proprio': proprio}, default=json_value) + '\n')
        self._log.flush()
        if self.after_step is not None:
            self.after_step(applied.copy(), result)
        return result

    def close(self):
        self._log.close()


class RoboProbeFacade(BaseEnvFacade):
    """Expose RoboProbe's real LIBERO environment using RPent's five-tuple API."""

    def __init__(self, args, output: Path, *, before_step=None, after_step=None):
        self.args = args
        from components.sim.libero.reset_seed import SeededWorker, seed_legacy_rngs, RESET_PROTOCOL_SEEDED
        seed_legacy_rngs(args.seed)
        self.env, self.raw, self.metadata = create_environment(args)
        # Official opt-in deterministic protocol also restores static fixture
        # transforms, which LIBERO qpos init-state files alone do not encode.
        self.env = SeededWorker(self.env, initial_seed=args.seed, mode='seeded')
        self.env.seed(args.seed)
        self.env.reset()
        from libero.libero import benchmark
        state = benchmark.get_benchmark_dict()[args.suite]().get_task_init_states(args.task_id)[args.init_id]
        self.raw = self.env.set_init_state(state)
        self.metadata['reset_protocol'] = RESET_PROTOCOL_SEEDED
        self.steps = StepAudit(self.env.step, output/'env_steps.jsonl',
                               before_step=before_step, after_step=after_step)
        self._reset_done = False
        self._contact_namespace = uuid.uuid4().hex
        robot = self.env.robots[0]
        # robosuite 1.5 exposes a per-arm controller inside a composite robot.
        controller = getattr(robot, 'controller', None)
        gripper = robot.gripper
        if controller is None:
            arm = robot.arms[0]
            controller = robot.part_controllers[arm]
            gripper = gripper[arm]
        dimensions = get_robot_action_dim_info('libero_osc',
            robot=SimpleNamespace(controller=controller, gripper=gripper))
        self.action_dim = sum(dimensions['arm_dim']) + sum(dimensions['ee_dim'])
        if self.action_dim != self.env.env.action_dim:
            raise ValueError('Shared action dimensions disagree with LIBERO')
        self.gripper_dim = sum(dimensions['ee_dim'])
        self.metadata.update(action_dimensions=dimensions, warmup_steps=args.warmup_steps,
                             controller='OSC_POSE', control_freq=20,
                             coordinate_contract='world metres, official RPent Lento primitives')
        write_json(output/'environment.json', self.metadata)
        super().__init__()
        self._rpc.update({'env.raw_obs': self.raw_obs, 'env.check_success': self.check_success,
                          'env.get_pad_contacts': self.get_pad_contacts})

    def get_env_meta(self):
        return {'suite': self.args.suite, 'task_id': self.args.task_id, 'init_id': self.args.init_id}

    def _observation(self):
        # This is RLinf's legacy recording/proprio packet, not the Lento VLM
        # RGB-D input. LentoObservationCache renders raw images independently
        # and applies the official single vertical flip to aligned RGB-D.
        from rlinf.envs.sim.libero.utils import get_libero_image, get_libero_wrist_image, quat2axisangle
        return {'main_images': np.ascontiguousarray(get_libero_image(self.raw)),
                'wrist_images': np.ascontiguousarray(get_libero_wrist_image(self.raw)),
                'states': np.concatenate([self.raw['robot0_eef_pos'],
                    quat2axisangle(np.asarray(self.raw['robot0_eef_quat']).copy()),
                    self.raw['robot0_gripper_qpos']]).astype(np.float32)}

    def reset(self):
        # create_environment already restored the requested benchmark state.
        # Toolkit initialization must settle it exactly once, like RLinf.
        if not self._reset_done:
            no_op = np.zeros(self.action_dim)
            no_op[-self.gripper_dim:] = -1
            for _ in range(self.args.warmup_steps):
                self.raw, *_ = self.env.step(no_op)
            self._reset_done = True
        elif self.steps.count:
            raise RuntimeError('Create a new episode instead of resetting an audited trajectory')
        return self._observation(), {}

    def step(self, action):
        if self.steps.count >= self.args.max_steps:
            raise RuntimeError('The environment step budget is exhausted')
        self.raw, reward, _, info = self.steps.step(action)
        success = self.check_success()
        return self._observation(), reward, success, self.steps.count >= self.args.max_steps, info

    def chunk_step(self, actions, *, return_all_frames=False):
        raise RuntimeError('The five Lento primitives use individually intercepted env.step calls')

    def raw_obs(self):
        return self.raw

    def check_success(self):
        return bool(self.env.check_success())

    def get_task_language(self):
        return self.metadata['instruction']

    def render_camera(self, camera_name='agentview', height=512, width=512, depth=False):
        return self.env.sim.render(width=width, height=height, camera_name=camera_name, depth=depth)

    def get_camera_meta(self, camera_name='agentview', height=512, width=512):
        from robosuite.utils import camera_utils
        sim = self.env.sim
        return {'camera_name': camera_name, 'height': height, 'width': width,
                'intrinsic_K': camera_utils.get_camera_intrinsic_matrix(sim, camera_name, height, width).tolist(),
                'extrinsic_cam2world': camera_utils.get_camera_extrinsic_matrix(sim, camera_name).tolist(),
                'depth_near': float(sim.model.vis.map.znear)*float(sim.model.stat.extent),
                'depth_far': float(sim.model.vis.map.zfar)*float(sim.model.stat.extent)}

    def get_pad_contacts(self):
        # Reuse the official read-only contact measurement, never Force Layer.
        from components.sim.libero.contacts import read_pad_contacts, unwrap_robosuite_sim
        return read_pad_contacts(unwrap_robosuite_sim(self.env), self._contact_namespace)

    def close(self):
        self.steps.close()
        self.env.close()


class LocalTransport:
    """Keep official client semantics; dispatch serially to the local facade."""

    def __init__(self, facade):
        self.facade = facade
        self.lock = threading.RLock()

    def call(self, name, args=None, kwargs=None, **unused):
        with self.lock:
            return self.facade._rpc[name](*(args or ()), **(kwargs or {}))


def official_client(facade):
    return LiberoEnvClient(LocalTransport(facade), expected_meta=facade.get_env_meta(), reset_on_connect=False)
