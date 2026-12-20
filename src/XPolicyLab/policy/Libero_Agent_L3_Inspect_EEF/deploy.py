"""Run the original RoboProbe EEF decision loop directly against LIBERO."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image

def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist()), encoding="utf-8")
    temp.replace(path)


def create_environment(args):
    # Set rendering before importing MuJoCo/PyOpenGL. Model inference runs in
    # the separate PEAR service; the environment needs no CUDA context.
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    config = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home()/".libero"))
    if not (config/"config.yaml").is_file():
        raise RuntimeError("Set LIBERO_CONFIG_PATH to an existing LIBERO config directory")
    try:
        from libero import benchmark, get_libero_path
        from libero.envs import OffScreenRenderEnv
    except ImportError:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
    suites = benchmark.get_benchmark_dict()
    if args.suite not in suites:
        raise ValueError(f"Unknown LIBERO suite: {args.suite}")
    suite = suites[args.suite]()
    if not 0 <= args.task_id < suite.n_tasks:
        raise ValueError("Task id is outside this suite")
    task = suite.get_task(args.task_id)
    states = suite.get_task_init_states(args.task_id)
    if not 0 <= args.init_id < len(states):
        raise ValueError("Initial-state id is outside this task")
    bddl = Path(get_libero_path("bddl_files"))/task.problem_folder/task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl), controller="OSC_POSE" if getattr(args, 'pear_native', False) else "JOINT_POSITION",
        camera_heights=args.image_size, camera_widths=args.image_size,
        control_freq=20, horizon=args.max_steps+args.warmup_steps,
    )
    try:
        env.seed(args.seed)
        env.reset()
        raw = env.set_init_state(states[args.init_id])
    except BaseException:
        env.close()
        raise
    metadata = {"suite": args.suite, "task_id": args.task_id, "task": task.name,
                "instruction": task.language, "init_id": args.init_id, "seed": args.seed,
                "bddl": str(bddl), "bddl_sha256": hashlib.sha256(bddl.read_bytes()).hexdigest(),
                "init_state_sha256": hashlib.sha256(np.asarray(states[args.init_id]).tobytes()).hexdigest(),
                "suite_class": f"{type(suite).__module__}.{type(suite).__name__}",
                "libero_source": str(Path(benchmark.__file__).resolve()),
                "benchmark_source_sha256": hashlib.sha256(Path(benchmark.__file__).read_bytes()).hexdigest()}
    metadata["runtime_versions"] = {}
    for distribution in ("libero", "robosuite", "mujoco", "numpy", "openai"):
        try:
            metadata["runtime_versions"][distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            metadata["runtime_versions"][distribution] = "source checkout (not packaged)"
    return env, raw, metadata


