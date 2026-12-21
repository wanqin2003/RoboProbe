"""Read-only host8 preflight. No changes to the checkout, services or GPUs."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys

PORTS = dict(gateway=18080, planner=17600, molmo=17601, fastseg=17602, worker=18770, cpu=18772)


def lane_ports(lane):
    ports = {k:int(os.environ.get("V432_"+k.upper()+"_PORT", p+100*lane)) for k,p in PORTS.items()}
    if len(set(ports.values())) != len(ports) or any(not 1024 <= p <= 65535 for p in ports.values()):
        raise ValueError("Conflicting or invalid service ports")
    return ports


def choose(start):
    if not 0 <= start < 100:
        raise ValueError("Expected lane 0..99")
    blocked = []
    for d in range(100):
        lane = (start+d) % 100
        ports = lane_ports(lane)
        with contextlib.ExitStack() as handles:
            for name, port in ports.items():
                try:
                    s = handles.enter_context(socket.socket())
                    s.bind(("127.0.0.1", port))
                except OSError as e:
                    blocked.append([name, port, e.errno])
                    if "V432_"+name.upper()+"_PORT" in os.environ:
                        raise RuntimeError(f"Explicit {name} port unavailable: {port}") from e
                    break
            else:
                return dict(lane=lane, ports=ports, skipped=blocked)
    raise RuntimeError("No available six-port lane")


def audit(repo):
    root = repo/".host8"
    roles = {
        "robot": ["mujoco", "robosuite", "torch", "numpy"],
        "serving": ["ruainfer", "torch", "torchvision", "vllm", "transformers"],
        "qlora": ["peft", "torch", "torchvision", "bitsandbytes", "transformers"],
        "fastseg-v434": ["torch", "torchvision", "ultralytics", "opencv-python-headless", "matplotlib", "httpx2", "ruainfer"],
    }
    versions = {}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1")
    code = ("import json,sys,importlib.metadata as m;"
            "print(json.dumps(dict(python=sys.version.split()[0],"
            "packages={n:m.version(n) for n in sys.argv[1:]})))")
    for role, packages in roles.items():
        exe = root/"envs"/role/"bin/python"
        versions[role] = json.loads(subprocess.check_output(
            [str(exe), "-I", "-B", "-c", code, *packages], env=env, text=True, timeout=70))
    manifest = json.loads((repo/"host8/model-lock.json").read_text())
    if json.loads((root/"models.ready").read_text()) != {k:v["revision"] for k,v in manifest.items()}:
        raise RuntimeError("Model revisions do not match the deployment lock")
    checked = 0
    for name, meta in manifest.items():
        folder = repo/"models"/name.split("/")[-1]
        for source, (size, _) in meta["files"].items():
            if (folder/source).stat().st_size != size:
                raise ValueError(f"Model size mismatch: {name}/{source}")
            checked += 1
    if (repo/"models/FastSAM-x.pt").stat().st_size < 10000000:
        raise RuntimeError("Short FastSAM checkpoint")
    if not (root/"robot/libero-config/config.yaml").is_file():
        raise RuntimeError("Missing LIBERO configuration")
    free = shutil.disk_usage(repo).free
    if free < 20*1024**3:
        raise RuntimeError("Less than 20 GiB of disk space free")
    return dict(versions=versions, model_sizes_checked=checked, disk_free_gib=free//1024**3,
                nofile=resource.getrlimit(resource.RLIMIT_NOFILE))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=int, default=34)
    ap.add_argument("--lane-only", action="store_true", help="Only find a free lane, omit environment checks")
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    args = ap.parse_args()
    if args.lane_only:
        print(choose(args.start)["lane"])
    else:
        print(json.dumps(dict(**audit(args.repo.resolve()), **choose(args.start)), indent=2))
