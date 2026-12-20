"""Import scored RoboProbe summaries and check the public results ledger. Stdlib only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
URL = "https://github.com/wanqin2003/RoboProbe"
FIELDS = ("group", "task", "init_id", "seed", "episode", "state", "success",
          "native_success", "stop_reason", "env_steps", "model_calls", "algorithm_e2e_s")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return (row["group"], row["task"], int(row["init_id"]), int(row["seed"]), int(row["episode"]))


def counts(rows):
    stats = {}
    for row in rows:
        entry = stats.setdefault(row["group"], {"scored": 0, "success": 0})
        entry["scored"] += 1
        entry["success"] += row["success"]
    return dict(sorted(stats.items()))


def index_text():
    lines = ["# 实验索引", "", "每行链接到独立批次。成功率按已评分回合计算。每批的代码提交记录在 run.json 中。", "",
             "| 批次 | 代码 | 成功 / 已评分 | 成功率 | 视频 | 下载 |",
             "|---|---|---:|---:|---:|---|"]
    for path in sorted(RESULTS.glob("*/run.json"), reverse=True):
        d = load(path)
        name, rev = d["run"], d["commit"]
        n, wins = d["episodes"], d["successes"]
        check(name == path.parent.name and re.fullmatch("[a-z0-9][a-z0-9-]{1,79}", name), path)
        check(re.fullmatch("[a-f0-9]{40}", rev) and n > 0 and 0 <= wins <= n, path)
        link = f"[下载]({URL}/releases/tag/{d['release']})" if d.get("release") else "—"
        lines.append(f"| [{name}]({name}/README.md) | [v{d['version']} · {rev[:8]}]({URL}/tree/{rev}) "
                     f"| {wins}/{n} | {wins/n:.1%} | {d['videos']} | {link} |")
    lines += ["", "[项目首页](../README.md) · [提交新结果](../CONTRIBUTING.md)", ""]
    return "\n".join(lines)


def verify(folder):
    info, summary = load(folder / "run.json"), load(folder / "summary.json")
    lines = (folder / "SHA256SUMS").read_text().splitlines()
    hashes = {line[66:]: line[:64] for line in lines if line[64:66] == "  "}
    files = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()}
    check(not any(p.is_symlink() for p in folder.rglob("*")), "symlink in results")
    check(len(lines) == len(hashes) and set(hashes) == set(files) - {"SHA256SUMS"},
          f"{folder.name}: checksum list does not match files (use a full checkout)")
    for name, expected in hashes.items():
        check(digest(files[name]) == expected, f"{folder.name}: wrong digest for {name}")
    rows = summary["rows"]
    episodes = table(folder / "episodes.csv")
    keyed = {key(r): r for r in rows}
    check(len(rows) == len(episodes) == len(keyed) == info["episodes"], "episode count or duplicate")
    check({key(r) for r in episodes} == set(keyed), "episode ID mismatch")
    check(all(r["state"] == "SCORED" and type(r["success"]) is bool for r in rows), "unscored row")
    for e in episodes:
        check(all(e[k] == str(keyed[key(e)][k]) for k in FIELDS), f"CSV mismatch: {key(e)}")
    wins = sum(r["success"] for r in rows)
    check(wins == info["successes"] and summary["states"] == {"SCORED": len(rows)}, "totals mismatch")
    stats = counts(rows)
    check(set(stats) == set(summary["groups"]), "wrong groups")
    for group, item in stats.items():
        check(all(summary["groups"][group][k] == v for k, v in item.items()), group)
    videos = table(folder / "videos.csv") if "videos.csv" in files else []
    linked = {v["video"] for v in videos}
    check(len(videos) == len(linked) == len({key(r) for r in videos}) == info["videos"], "video count")
    check(linked == {k for k in files if k.endswith(".mp4")}, "video file list")
    for v in videos:
        e = keyed[key(v)]
        check(v["sha256"] == hashes[v["video"]] and int(v["success"]) == e["success"]
              and v["stop_reason"] == e["stop_reason"] and int(v["env_steps"]) == e["env_steps"]
              and int(v["frames"]) + int(v["tare_hover_control_steps"]) == e["env_steps"],
              f"video mismatch: {v['video']}")
    print(f"{info['run']}  {wins}/{len(rows)}  {len(videos)} videos  {len(hashes)} SHA256 OK")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def add(args):
    name = args.run
    check(re.fullmatch("[a-z0-9][a-z0-9-]{1,79}", name), "use a lowercase slug")
    dest = RESULTS / name
    check(not dest.exists(), "run already exists")
    rev = args.commit or (args.summary.parent / "commit").read_text().strip()
    check(re.fullmatch("[a-f0-9]{40}", rev), "expected the full code commit")
    recorded = args.summary.parent / "commit"
    if recorded.exists():
        check(recorded.read_text().strip() == rev, "commit conflicts with recorded run")
    source = args.summary.read_bytes()
    raw = json.loads(source)
    rows = [{k: r[k] for k in FIELDS} for r in raw["rows"]]
    check(rows and raw["states"] == {"SCORED": len(rows)}, "only complete scored summaries can be imported")
    for r in rows:
        for k in ("group", "task", "stop_reason"):
            check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_+.-]{0,63}", r[k]), f"unsafe field: {k}")
        check(r["state"] == "SCORED" and all(type(r[k]) is bool for k in ("success", "native_success")), "status")
        check(all(type(r[k]) is int and r[k] >= 0 for k in ("episode", "seed", "init_id", "env_steps", "model_calls")), "counts")
        check(type(r["algorithm_e2e_s"]) in (int, float) and r["algorithm_e2e_s"] >= 0, "time")
    git = ["git", "-C", str(ROOT)]
    subprocess.run(git + ["merge-base", "--is-ancestor", rev, "HEAD"], check=True)
    version = json.loads(subprocess.check_output(git + ["show", rev + ":RELEASE_V4_3_2_MANIFEST.json"]))["version"]
    wins = sum(r["success"] for r in rows)
    groups = counts(rows)
    check(groups.keys() == raw["groups"].keys() and
          all(raw["groups"][g][k] == v for g in groups for k, v in groups[g].items()), "input totals mismatch")
    with tempfile.TemporaryDirectory(dir=RESULTS) as staging:
        folder = Path(staging) / name
        folder.mkdir()
        save(folder / "run.json", dict(run=name, commit=rev, version=version, episodes=len(rows),
                                       successes=wins, videos=0, source_sha256=hashlib.sha256(source).hexdigest()))
        save(folder / "summary.json", dict(groups=groups, states=raw["states"], rows=rows))
        with (folder / "episodes.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        lines = [f"# {name}", "", f"[代码 {rev[:8]}]({URL}/tree/{rev}) · [逐回合成绩](episodes.csv) · [汇总](summary.json)",
                 "", f"共 {len(rows)} 个已评分回合，成功 {wins} 个。", "",
                 "| 组别 | 成功 / 已评分 |", "|---|---:|"]
        lines += [f"| {g} | {v['success']}/{v['scored']} |" for g, v in groups.items()]
        (folder / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        sums = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(folder.iterdir()))
        (folder / "SHA256SUMS").write_text(sums)
        verify(folder)
        folder.rename(dest)
    (RESULTS / "README.md").write_text(index_text(), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    new = sub.add_parser("add")
    new.add_argument("run")
    new.add_argument("summary", type=Path)
    new.add_argument("--commit", help="Full SHA when no sibling commit file exists")
    args = parser.parse_args()
    if args.action == "add":
        add(args)
    else:
        runs = [p for p in RESULTS.iterdir() if p.is_dir() and not p.name.startswith(".")]
        check(runs, "no results found")
        for folder in sorted(runs):
            verify(folder)
        check(index_text() == (RESULTS / "README.md").read_text(encoding="utf8"), "stale index")


if __name__ == "__main__":
    main()
