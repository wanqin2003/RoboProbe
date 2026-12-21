"""Build the portable v4.3.4 variant in a fresh directory, without editing v4.3.2/3."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
PREV = HERE.parent / "v4.3.3"
LAYER = {
    "src/material_prompt.py", "src/XPolicyLab/policy/Libero_Agent_Lento/control_plane_v3.py",
    "tests/gates.py", "tests/test_switch.py", "GATE_RESULTS.json",
}


def build(dest):
    manifest = HERE / "manifest.json"
    files = json.loads(manifest.read_text())["sha256"]
    sources = {}
    for name, digest in files.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        root = HERE if name in LAYER else PREV if name in ("src/budget.py", "tests/budget433.py") else BASE
        path = root / name
        if not path.is_file() or root not in path.resolve().parents:
            raise FileNotFoundError(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Frozen input mismatch: " + name)
        sources[name] = path
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, src in sources.items():
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dest / name)
    for version in ("4_3_4", "4_3_2"):  # launch.py still looks up the original filename.
        shutil.copyfile(manifest, dest / ("RELEASE_V" + version + "_MANIFEST.json"))
    shutil.copyfile(BASE / "LICENSE", dest / "LICENSE")
    subprocess.run([sys.executable, "-B", "launch.py", "verify"], cwd=dest, check=True)
    print(dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path, help="new, nonexistent output directory")
    build(ap.parse_args().output.expanduser().resolve())
