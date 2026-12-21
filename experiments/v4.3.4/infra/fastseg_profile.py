"""Create a separate startup config pointing only the FastSeg service to its isolated Python."""
import argparse
from pathlib import Path
import os
import yaml

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--repo", type=Path, default=Path.cwd())
    args = cli.parse_args()
    py = args.repo.resolve()/".host8/envs/fastseg-v434/bin/python"
    if not py.is_file() or not os.access(py, os.X_OK):
        raise FileNotFoundError(py)
    if args.input.resolve().parent != args.output.resolve().parent:
        raise ValueError("Keep relative paths unchanged by placing the new file next to its source")
    data = yaml.safe_load(args.input.read_text())
    data["endpoints"]["fastseg"]["python"] = str(py)
    text = yaml.safe_dump(data, sort_keys=False)
    if yaml.safe_load(text) != data:
        raise ValueError("Configuration failed to round-trip")
    with os.fdopen(os.open(args.output, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), "w") as out:
        out.write(text)
