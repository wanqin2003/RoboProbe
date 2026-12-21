#!/usr/bin/env python3
"""One-way offline scorer for the black_bowl prompt and LoRA replay. No app imports."""
import argparse
import ast
import csv
import hashlib
import io
import json
import os
import re
import statistics
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = Path(os.environ.get("OLD", ROOT.parent / "ablation_v4_3_3_10pct")).resolve()
BASE = "RLinf/Lento-1.0"
ARMS = ("B+", "D-LoRA")
OLD_ARMS = ("B", *ARMS)
INITS = range(40, 48)
HASHES = ("init_state_sha256", "agentview_rgb_sha256", "robot0_eye_in_hand_rgb_sha256")


def read(p):
    return json.loads(p.read_text(encoding="utf8")) if p.is_file() else {}


def lines(p):
    with p.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(name, text):
    tmp = ROOT / (".report-%d-%s" % (os.getpid(), name))
    tmp.write_text(text, encoding="utf8")
    tmp.replace(ROOT / name)


def check(row, ok, issue):
    if not ok and issue not in row["issues"]:
        row["issues"].append(issue)


def rgb_sha(f):
    sig = f.read(8)
    if sig not in [b"\x93NUMPY" + bytes([v, 0]) for v in (1, 2, 3)]:
        raise ValueError("NPY signature")
    n = int.from_bytes(f.read(2 if sig[6] == 1 else 4), "little")
    if n > 16384:
        raise ValueError("NPY header")
    a = ast.literal_eval(f.read(n).decode("ascii").strip())
    if a["descr"] != "|u1" or a["shape"] != (512, 512, 3) or a["fortran_order"]:
        raise ValueError("RGB shape")
    data = f.read(512 * 512 * 3 + 1)
    if len(data) != 512 * 512 * 3:
        raise ValueError("RGB length")
    return hashlib.sha256(data).hexdigest()


def close_calls(ep, row):
    def closing(args):
        v = args.get("gripper", args.get("state"))
        return v == "close" or (isinstance(v, (float, int)) and v > 0)
    def calls(log):
        return [m for m in log if m.get("tool") == "set_gripper" and closing(m["arguments"])]
    def steps(ms):
        return [m["arguments"].get("steps") for m in ms]
    runtime = list(lines(ep / "runtime.jsonl"))
    req = calls(runtime)
    macros = calls(lines(ep / "force_macros.jsonl"))
    check(row, steps(req) == steps(macros), "runtime_vs_force")
    if (ep / "commands.json").exists() or row["group"] != "B":
        cmds = [m for m in read(ep / "commands.json") if m["state"] == "close"]
        check(row, (ep / "commands.json").exists() and steps(req) == steps(cmds), "runtime_vs_commands")
        check(row, [m.get("fragile", False) for m in cmds] ==
              [m["arguments"].get("fragile", False) for m in req], "fragile_disagrees")
    row.update(close_requested=steps(req), close_actual=[m["env_end"] - m["env_start"] for m in macros],
               fragile_steps=steps([m for m in req if m["arguments"].get("fragile") is True]),
               close_events=[m.get("event") for m in req],
               first_query=next((m["query"] for m in runtime if m.get("query")), None))


def historical(issues):
    old = {}
    try:
        with (OLD / "episodes.csv").open(encoding="utf8") as f:
            for src in csv.DictReader(f):
                g, i = src["group"], int(src["init_id"])
                if src["task"] != "black_bowl" or g not in OLD_ARMS or i not in INITS:
                    continue
                if (g, i) in old:
                    issues.append(f"old_duplicate:{g}:{i}")
                    continue
                row = old[g, i] = dict(group=g, init_id=i, source=src["source"], seed=int(src["seed"]),
                                       issues=[], update=src["update"], model=src["model"],
                                       version=int(src["version"]), **{k: src[k] for k in HASHES})
                try:
                    ep = OLD / row["source"]
                    p = read(ep / "report.json")
                    strict = p["native_success"] is True and p["error"] is None and not p["truncated"]
                    row["success"] = strict and p["success"] is True
                    check(row, strict == p["success"] and str(strict) == src["success"], "old_score")
                    check(row, p["seed"] == row["seed"] == i - 33 and p["init_id"] == i
                          and p["group"] == g and p["model"] == row["model"], "old_identity")
                    check(row, all(re.fullmatch("[a-f0-9]{64}", row[k]) for k in HASHES), "old_hash")
                    close_calls(ep, row)
                except Exception as e:
                    row["issues"].append(type(e).__name__)
                if row["issues"]:
                    issues.append(f"old_evidence:{g}:{i}")
    except Exception as e:
        issues.append("old_csv:" + type(e).__name__)
    if len(old) != 24:
        issues.append("expected_24_historical")
    return old


def initial(ep, row, old):
    e = read(ep / "environment.json")
    check(row, e["suite"] == "libero_spatial" and e["task_id"] == 0 and e["init_id"] == row["init_id"]
          and e["seed"] == row["seed"], "environment")
    sc = read(ep / "scene_setup.json")
    check(row, sc["mass_after_kg"] == .30 and sc["friction_factor"] == .35 and
          sc["target_object"] == "akita_black_bowl_1", "scene_setup")
    row["init_state_sha256"] = e["init_state_sha256"]
    with zipfile.ZipFile(ep / "initial.npz") as z:
        for k in HASHES[1:]:
            with z.open(k[:-7] + ".npy") as f:
                row[k] = rgb_sha(f)
    row["matches_old"] = all(old.get((g, row["init_id"]), {}).get(k) == row[k]
                             for g in OLD_ARMS for k in (*HASHES, "seed"))
    check(row, row["matches_old"], "unpaired_initial_or_seed")


def verify_prompt(ep, row):
    system = (ep / "system_prompt.txt").read_text()
    raw = (ep / "runtime_original.txt").read_text()
    def template(s):
        return re.sub(r"^TASK: .*?$", "TASK: {instruction}", s, flags=re.M)
    frozen = (OLD / "release_v4_3_3/prompts/PROMPT_ORIGINAL.txt").read_text()
    ref = (ROOT / "release_v4_3_4/prompts/PROMPT_ORIGINAL.txt").read_text()
    row["system_sha256"] = sha(ep / "system_prompt.txt")
    row["original_prompt"] = (row["system_sha256"] == "f4baa93e8dd6711e28317676299df6c79c37d1805a00c517f50a7671a6d8064c"
                              and raw == system and ref == frozen and template(ref) == template(system)
                              and "fragile" not in system.lower())
    check(row, row["original_prompt"], "not_official_prompt")


def routes(ep, row, job, account, p, port):
    active = job["active"]
    row.update(version=active["version"], checkpoint=active["checkpoint"], response_ids=[])
    actual, systems = [], []
    system = (ep / "system_prompt.txt").read_text()
    for path in sorted(ep.glob("trajectories/*/planners.jsonl")):
        for msg in lines(path):
            q, r = msg["request"]["data"], msg["response"]["data"]
            row["response_ids"].append(r.get("provider_response_id"))
            actual.append((q["model"]["name"], r["model_name"]))
            systems.append([part.get("content") for m in q["messages"] for part in m["parts"]
                            if part["part_kind"] == "system-prompt"])
            check(row, r["provider_url"].rstrip("/") == f"http://127.0.0.1:{port}/v1", "provider_url")
    ids = row["response_ids"]
    row["planner_models"] = sorted(set(actual))
    row["prompt_request_matches"] = sum(system in prompts for prompts in systems)
    row["route_ok"] = bool(ids and all(ids) and len(ids) == len(set(ids)) == p["planner_rounds"]
                           and sorted(ids) == sorted(account["response_ids"])
                           and active["model"] == account["model"] == p["model"]
                           and all(req == res == p["model"] for req, res in actual)
                           and signature(active) == signature(p["lora_start"]))
    check(row, row["route_ok"], "planner_route")
    check(row, row["prompt_request_matches"] == len(ids), "planner_prompt")


def signature(state):
    return (state.get("model"), state.get("version"), state.get("checkpoint"))


def update(ep, row, job, a):
    here = signature(job["active"])
    cold = (BASE, 0, None)
    if row["group"] == "B+":
        check(row, here == cold and row["update"] == "off" and row["worker_s"] == 0, "B+_slow")
        return
    if row["episode"] == 1:
        check(row, signature(read(ep.parent / "COLD.json")) == here == cold, "cold_start")
    out = ep.parent / "updates" / ep.name
    u = read(out / "UPDATE_REPORT.json")
    after = signature(u["active"])
    row.update(active_after=after[0], version_after=after[1], checkpoint_after=after[2],
               update_error=(u.get("error") or {}).get("type"), rejection_stage=u.get("rejection_stage"),
               pipeline_s=u["lora_pipeline_s"])
    check(row, u["stream_id"] == row["sid"] and u["episode"] == row["episode"] and
          u["status"] == row["update"] and a["rollback"] == u["rollback"] and
          u["lora_update_s"] == row["worker_s"] and signature(u["previous"]) == here, "update_record")
    tr = u.get("training") or {}
    row.update(train_completed=tr.get("completed"), migration_passed=tr.get("migration_passed"),
               margin_delta=tr.get("normalized_margin_delta"), adapter_delta_l2=tr.get("adapter_delta_l2"))
    if tr:
        report = read(out / "training/TRAIN_REPORT.json")
        check(row, report and all(report.get(k) == tr.get(k) for k in
              ("completed", "adapter", "normalized_margin_delta", "migration_passed", "adapter_delta_l2"))
              and tr.get("previous_adapter") == here[2] and not tr.get("gt_reads"), "train_report")
    if u["status"] != "accepted":
        check(row, after == here, "unexpected_switch")
        check(row, not row["update_error"], "worker_or_hotload_exception")
        return
    expected = f"v3-{row['sid']}-ep{row['episode']}-g{u['previous']['generation']}"
    res = read(out / "SYNTAX_RESPONSE.json")
    row["syntax_id"] = res.get("body", {}).get("id")
    row["syntax_ok"] = (read(out / "SYNTAX_REQUEST.json").get("model") == expected and
                        res.get("status") == 200 and res["body"].get("model") == expected and
                        bool(row["syntax_id"]) and read(out / "SYNTAX_VERDICT.json").get("valid") is True)
    check(row, row["syntax_ok"], "syntax_check")
    adapter = out / "training/adapter"
    check(row, after == (expected, here[1] + 1, tr["adapter"]) and
          Path(tr["adapter"]).parts[-6:] == adapter.parts[-6:] and
          tr["completed"] and tr["migration_passed"] and tr["adapter_delta_l2"] > 0 and
          not a["rollback"], "commit")
    weights = adapter / "adapter_model.safetensors"
    check(row, weights.stat().st_size > 8 and (adapter / "adapter_config.json").is_file(), "adapter_files")
    row["accepted_sha256"] = sha(weights)


def collect(row, old, service, final):
    ep = ROOT / row["source"]
    index = row["episode"]
    a = read(ep.parent / f"account{index}.json")
    if not a:
        row["state"] = ("UNFINISHED" if final else "RUNNING") if ep.exists() else "MISSING" if final else "PENDING"
        check(row, not final, "missing_account")
        return
    row.update(state="INCOMPLETE", account_start_ns=a["start_ns"], account_end_ns=a["end_ns"],
               worker_s=a.get("worker_s"), update=a.get("update"), rollback=a.get("rollback"),
               exit_code=a.get("exit"))
    check(row, not a.get("error"), "runner_error")
    job = read(ep.parent / f"job{index}.json")
    p = read(ep / "report.json")
    for obj, sid, init in [(p, "stream_id", "init_id"), (a, "stream", "init"), (job, "sid", "init")]:
        check(row, obj.get(sid) == row["sid"] and obj.get(init) == row["init_id"] and
              all(obj.get(k) == row[k] for k in ("seed", "episode", "group")), "episode_identity")
    if not isinstance(p.get("success"), bool):
        row["issues"].append("missing_report")
        return
    row.update({k: p.get(k) for k in ("native_success", "truncated", "stop_reason", "model", "force_layer",
                "planner_rounds", "env_steps", "algorithm_e2e_s", "slip_count", "empty_count", "status")})
    strict = p["native_success"] is True and p["error"] is None and not p["truncated"]
    row.update(state="SCORED", success=strict and p["success"], episode_error=bool(p["error"]))
    check(row, strict == p["success"] and a.get("exit") == int(not row["success"]), "score_exit")
    check(row, p["planner_limit"] == 25 and 0 < p["planner_rounds"] <= 25 and p["attempts"] == 1
          and p["force_layer"] == "v3.3" and p["gt_used_for_online_decisions"] is False
          and p["base_model"] == BASE and p["enable_thinking"] is False, "protocol")
    check(row, a.get("termination") == read(ep / "termination.json") == {
        "planner_rounds": p["planner_rounds"], "truncated": p["truncated"], "error": bool(p["error"])},
          "termination")
    for fn, args in [(initial, (old,)), (verify_prompt, ()), (close_calls, ()),
                     (routes, (job, a, p, service.get("ports", {}).get("planner"))), (update, (job, a))]:
        try:
            fn(ep, row, *args)
        except Exception as e:
            row["issues"].append(fn.__name__ + ":" + type(e).__name__)


def clock(rows):
    stamps = [read(ROOT / (name + ".json")) for name in ("START", "EVAL_START", "EVAL_END", "END")]
    s, es, ee, e = stamps
    t = [m.get("monotonic_ns") for m in stamps]
    ok = (bool(s.get("boot_id")) and all(m.get("boot_id") == s["boot_id"] for m in stamps) and
          all(isinstance(n, int) for n in t) and t == sorted(t) and t[3]-t[0] == e.get("elapsed_ns")
          and t[2]-t[1] == e.get("eval_elapsed_ns"))
    if ok:
        for r in rows:
            if "account_start_ns" in r:
                check(r, t[1] <= r["account_start_ns"] <= r["account_end_ns"] <= t[2], "clock_bounds")
    return dict(verified=ok, start_utc=s.get("utc"), end_utc=e.get("utc"), timestamps_ns=t,
                elapsed_ns=t[3]-t[0] if ok else None, eval_elapsed_ns=t[2]-t[1] if ok else None)


def reconcile(rows, issues):
    seen, prev = set(), {}
    for r in sorted(rows, key=lambda x: (x["sid"], x["episode"])):
        ids = r.get("response_ids", [])
        check(r, not seen.intersection(ids), "reused_response_id")
        seen.update(ids)
        if r["group"] != "D-LoRA" or r["state"] != "SCORED":
            continue
        prior = prev.get(r["sid"])
        if r["episode"] > 1:
            check(r, prior and prior["episode"] == r["episode"]-1 and
                  (prior.get("active_after"), prior.get("version_after"), prior.get("checkpoint_after")) ==
                  signature(r), "stale_or_cross_stream_model")
        prev[r["sid"]] = r
    accepted = {r["active_after"]: r for r in rows if r.get("update") == "accepted" and r.get("active_after")}
    for r in rows:
        if r.get("version") and r["group"] == "D-LoRA":
            source = accepted.get(r["model"])
            if (source and source["sid"] == r["sid"] and source["episode"] < r["episode"]
                    and source.get("accepted_sha256") and source["checkpoint_after"] == r["checkpoint"]
                    and not source["issues"] and r.get("route_ok") and not r["issues"]):
                r["used_sha256"] = source["accepted_sha256"]
            else:
                check(r, False, "unverified_adapter")
    if len(accepted) != sum(r.get("update") == "accepted" for r in rows):
        issues.append("accepted_model_collision")
    used = [r for r in rows if r.get("used_sha256")]
    return dict(trained=sum(r.get("train_completed") is True for r in rows), accepted=len(accepted),
                rejected=sum(r.get("update") == "rejected" for r in rows),
                syntax_passed=sum(r.get("syntax_ok") is True for r in rows),
                updates=dict(Counter(r.get("update") for r in rows if r["group"] == "D-LoRA" and r.get("update"))),
                used_models=sorted({r["model"] for r in used}), used_episodes=len(used),
                used_planner_responses=sum(len(r["response_ids"]) for r in used),
                rollout_verified=bool(used), unique_planner_responses=len(seen))


def stats(rows):
    requested = [v for r in rows for v in r.get("close_requested", [])]
    steps = [v for v in requested if isinstance(v, int)]
    fragile = [v for r in rows for v in r.get("fragile_steps", [])]
    scored = [r for r in rows if isinstance(r.get("success"), bool)]
    return dict(scored=len(scored), success=sum(r["success"] for r in scored),
                success_rate=sum(r["success"] for r in scored)/len(scored) if scored else None,
                close_count=len(requested), steps_histogram=dict(Counter(str(v) for v in requested)),
                steps_5=steps.count(5), median_steps=statistics.median(steps) if steps else None,
                fragile=len(fragile), fragile_histogram=dict(Counter(str(v) for v in fragile)),
                initial_actual=[r["close_actual"][0] for r in rows if r.get("close_actual")])


def audit_probe(probe, rows, times):
    summary = {k: probe.get(k) for k in ("scope", "error", "switch_passed", "passed", "deltas")}
    summary.update(verified=False, overlap_with_rollout=[])
    if not probe.get("switch_passed"):
        return summary
    calls = probe.get("requests", [])
    if [c["label"] for c in calls] != ["base_before", "A", "B", "A_reload", "base_after"]:
        return summary
    a, b = calls[1:3]
    hashes = {a["weight_sha256"], b["weight_sha256"]}
    summary["overlap_with_rollout"] = sorted(hashes.intersection(r.get("used_sha256") for r in rows))
    summary["weight_sha256"] = sorted(hashes)
    deltas = probe["deltas"]
    summary["verified"] = bool(
        probe.get("passed") and probe.get("logical_states_unchanged")
        and probe.get("scope") == "current_accepted_pair" and len(hashes) == 2
        and all(c["http_status"] == 200 and c["returned_model"] == c["requested_model"] for c in calls)
        and calls[0]["returned_model"] == calls[4]["returned_model"] == BASE
        and calls[3]["weight_sha256"] == a["weight_sha256"]
        and calls[3]["requested_model"] == a["requested_model"]
        and all(any(c["requested_model"] == r.get("active_after") and
                    c["weight_sha256"] == r.get("accepted_sha256") for r in rows) for c in (a, b))
        and all(deltas[k]["max_abs_delta"] > .001 for k in ("base_A", "base_B", "A_B"))
        and all(deltas[k]["max_abs_delta"] <= 1e-5 for k in ("base_repeat", "A_repeat"))
        and times["verified"] and times["timestamps_ns"][2] <= probe["start_ns"] <=
        probe["end_ns"] <= times["timestamps_ns"][3])
    return summary


def build(final):
    issues, rows = [], []
    old = historical(issues)
    service = read(ROOT / "service_audit.json")
    plan = read(ROOT / "matrix.json")
    slots = {}
    for s in plan:
        if (s["task"] != "black_bowl" or s["group"] not in ARMS or s["episodes"] != 4 or
                s["init"] not in (40, 44) or s["seed"] != s["init"] - 33 or
                not re.fullmatch(r"[A-Za-z0-9_.-]+", s["id"]) or s["id"] in (".", "..")):
            issues.append("unexpected_plan")
            continue
        slots[s["group"], s["init"]] = s["id"]
    if len(plan) != 4 or len(slots) != 4 or len(set(slots.values())) != 4:
        issues.append("expected_four_streams")
    for g in ARMS:
        for i in INITS:
            n = (i-40) % 4 + 1
            sid = slots.get((g, i-n+1))
            row = dict(group=g, task="black_bowl", init_id=i, seed=i-33, episode=n, sid=sid, issues=[],
                       state="MISSING", source=f"streams/{sid}/ep{n}")
            rows.append(row)
            if sid is None:
                row["issues"].append("missing_slot")
                continue
            try:
                collect(row, old, service, final)
            except Exception as e:
                row["issues"].append("record:" + type(e).__name__)
    for label in ("account*.json", "ep*/report.json"):
        extras = set((ROOT / "streams").glob("*/" + label)) - {
            (ROOT / r["source"] / "report.json" if label.startswith("ep") else
             ROOT / "streams" / str(r["sid"]) / ("account%d.json" % r["episode"])) for r in rows}
        if extras:
            issues.append("unplanned:" + label)
    times = clock(rows)
    lora = reconcile(rows, issues)
    groups = {g: stats([r for r in rows if r["group"] == g]) for g in ARMS}
    historical_groups = {g: stats([r for (name, i), r in old.items() if name == g]) for g in OLD_ARMS}
    for g in ARMS:
        paired = [r for r in rows if r["group"] == g and r.get("matches_old") and
                  old.get((g, r["init_id"]), {}).get("success") is not None and "success" in r]
        delta = [int(r["success"]) - int(old[g, r["init_id"]]["success"]) for r in paired]
        groups[g].update(paired=len(delta), gained=delta.count(1), lost=delta.count(-1))
    scored = sum(r["state"] == "SCORED" for r in rows)
    try:
        probe = audit_probe(read(ROOT / "probe.json"), rows, times)
    except Exception as e:
        probe = dict(verified=False, error=type(e).__name__)
    gates = dict(offline=read(ROOT / "offline/audit.json").get("passed"), service=service.get("passed"),
                 probe=probe["verified"], clock=times["verified"], rollout=lora["rollout_verified"])
    if final:
        issues.extend("gate:" + k for k, v in gates.items() if v is not True)
    complete = scored == 16 and len(slots) == 4
    audit = complete and not issues and all(not r["issues"] for r in rows)
    return dict(schema="black_bowl_v4_3_4/1", final=final, complete=complete, scored=scored, planned=16,
                passed=bool(final and audit), issues=issues, groups=groups, rows=rows, gates=gates,
                clock=times, lora=lora, service=service, probe=probe, historical_groups=historical_groups,
                historical_rows=list(old.values()))


def render(data):
    rows, old = data["rows"], data["historical_rows"]
    table = {(r["group"], r["init_id"]): r for r in old}
    d, l, c, p = data["historical_groups"], data["lora"], data["clock"], data["probe"]
    def grade(flag):
        return {None: "待验", False: "未通过", True: "通过"}[flag]
    def result(row):
        return {True: "成功", False: "失败", None: "待计分"}[row.get("success")]
    def fmt(lst):
        return "/".join("默认" if x is None else str(x) for x in lst or []) or "—"
    def ratio(x):
        return f"{x['success']}/{x['scored']}" if x["scored"] else "—"
    def seconds(ns):
        return "—" if ns is None else f"{ns / 1e9:.3f} s"
    status = grade(data["passed"]) if data["final"] else "进行中"
    md = ["# 黑碗复测 · 官方原版 Prompt 与 LoRA 切换", "",
          f"实际计分 **{data['scored']}/16**。联合验收 **{status}**。"
          "每组两条独立四回合流，各从基座冷启动。失败、截断及异常均保留，未完成项不并入成功率。", "",
          "| 组 | v4.3.3 | 本轮已计分 | 配对数 | 失败转成功 | 成功转失败 |", "|---|---:|---:|---:|---:|---:|",
          f"| B · Force v3.2 | {ratio(d['B'])} | 仅历史对照 | — | — | — |"]
    for g, m in data["groups"].items():
        md.append(f"| {g} | {ratio(d[g])} | {ratio(m)} | {m['paired']} | {m['gained']} | {m['lost']} |")
    md += ["", "只比较相同种子、初态及双相机 SHA 一致的配对。B+ 保留 Force v3.3，去掉易碎提示及其 API 改写。"
           "D-LoRA 同时修复权重切换，不能将其变化单独归于 Prompt。八个初态不足以外推到其他任务。", "",
           "## 历史闭爪核对", "",
           "B 依据 runtime.jsonl 和 force_macros.jsonl，B+ 另核对 commands.json。表中每次闭爪均按执行顺序列出。", "",
           "| 初态 | B 请求 | B+ 请求 | B+ 标注易碎的请求 | B 实际 | B+ 实际 |",
           "|---:|---|---|---|---|---|"]
    for i in INITS:
        a, b = table.get(("B", i), {}), table.get(("B+", i), {})
        md.append(f"| {i} | {fmt(a.get('close_requested'))} | {fmt(b.get('close_requested'))} | "
                  f"{fmt(b.get('fragile_steps'))} | {fmt(a.get('close_actual'))} | {fmt(b.get('close_actual'))} |")
    for g in ("B", "B+"):
        m = d[g]
        md.append(f"\n{g} 共 {m['close_count']} 次闭爪，steps=5 共 {m['steps_5']} 次，"
                  f"中位数 {m['median_steps']} 步。fragile=True 共 {m['fragile']} 次，"
                  f"按步数计数 `{json.dumps(m['fragile_histogram'], sort_keys=True)}`。")
    md += ["", "## 权重证据", "",
           f"训练完成 {l['trained']} 次，接受 {l['accepted']} 次，拒绝 {l['rejected']} 次，"
           f"候选语法探针通过 {l['syntax_passed']} 次。"
           f"正式回合中有 {l['used_episodes']} 条使用了已接受的权重，"
           f"共 {l['used_planner_responses']} 条 Planner 回包。", "",
           "每次更新发生在本回合结束后。下一回合须与上一回合提交的版本、模型名及 checkpoint 一致，"
           "再核对每轮实际请求、响应模型、返回 ID、权重文件 SHA。流末接受的更新可能没有后续正式回合。", "",
           "| 流 | 回合 | 入场版本 | 实际模型 | 回包数 | 训练 Δ | 更新结果 | 出场版本 | 使用的权重 SHA 前 12 位 |",
           "|---|---:|---:|---|---:|---:|---|---:|---|"]
    for r in rows:
        if r["group"] == "D-LoRA":
            delta = r.get("margin_delta")
            delta = "—" if delta is None else f"{delta:+.5f}"
            actual = r.get("model") if r.get("route_ok") else "未核实"
            md.append(f"| {r['sid']} | {r['episode']} | {r.get('version','—')} | {actual} | "
                      f"{len(r.get('response_ids', []))} | {delta} | {r.get('update','—')} | "
                      f"{r.get('version_after','—')} | {r.get('used_sha256','—')[:12]} |")
    md += ["", f"同输入切换探针覆盖范围 `{p.get('scope') or '待验'}`。"
           f"切换探针{grade(p.get('switch_passed'))}，本轮两份已接受权重核对{grade(p.get('verified') if data['final'] else None)}。"
           f"其中 {len(p.get('overlap_with_rollout', []))} 份权重也进入正式回合。"
           "如使用历史候选补充探针，仅证明切换链路，不能视为本轮两个权重都在闭环中生效。"]
    if p.get("deltas"):
        md += ["", "同前缀共同 token 的最大绝对 logprob 差值如下。", ""]
        for k, values in p["deltas"].items():
            md.append(f"- {k} 为 {values.get('max_abs_delta')}，共 {values.get('matched_logprobs')} 项")
    if p.get("error"):
        md.append(f"\n探针异常 `{p['error']}`。")
    md += ["", "## 逐回合原始结果", "",
           "| 组 | 初态 | seed | 旧 → 新 | Planner 轮 | 闭爪请求 | 实际步数 | fragile 次数 | 终止原因 | 审计 |",
           "|---|---:|---:|---|---:|---|---|---:|---|---|"]
    for r in rows:
        g, i = r["group"], r["init_id"]
        reason = r.get("stop_reason") or r.get("status") or r["state"]
        audit = ", ".join(r["issues"]) or ("通过" if r["state"] == "SCORED" else "待验")
        md.append(f"| {g} | {i} | {r['seed']} | {result(table.get((g,i), {}))} → {result(r)} | "
                  f"{r.get('planner_rounds','—')} | {fmt(r.get('close_requested'))} | {fmt(r.get('close_actual'))} | "
                  f"{len(r.get('fragile_steps', []))} | {reason} | {audit} |")
    s = data["service"]
    md += ["", "## 完整性与时钟", "",
           f"- 原版系统提示逐字一致 {sum(bool(r.get('original_prompt')) for r in rows)}/16。"
           f"已核对 {sum(r.get('prompt_request_matches', 0) for r in rows)} 条 Planner 系统消息，"
           f"唯一响应 ID 共 {l['unique_planner_responses']} 个。",
           f"- 服务核验 {s.get('health_checks','—')} 次，Worker 卡号 {s.get('worker_gpu','—')}，"
           f"各卡采样峰值 MiB 为 `{s.get('peak_mib', {})}`。",
           f"- UTC 从 {c['start_utc']} 到 {c['end_utc']}。单调时钟总计 {seconds(c['elapsed_ns'])}，"
           f"评测窗口 {seconds(c['eval_elapsed_ns'])}，后置探针耗时计入总计。",
           f"- 门禁 `{json.dumps(data['gates'], ensure_ascii=False)}`。全局异常 `{data['issues']}`。",
           "- 完整模型名、响应 ID、闭爪序列及 SHA 见 episodes.csv 和 summary.json。原始证据按 source 路径定位。"]
    return "\n".join(md) + "\n"


def manifest():
    names = ("matrix.json", "START.json", "END.json", "EVAL_START.json", "EVAL_END.json",
             "queue.json", "events.jsonl", "service_audit.json", "probe.json", "summary.json",
             "episodes.csv", "REPORT.md")
    files = [ROOT / name for name in names]
    for base in ("infra", "offline", "plans", "release_v4_3_4", "streams"):
        folder = ROOT / base
        if folder.is_dir() and not folder.is_symlink():
            files.extend(folder.rglob("*"))
    files += [ROOT / "logs" / name for name in ("probe.log", "worker.log", "cpu.log", "resources.jsonl")]
    lines_out = []
    for p in sorted(files):
        if p.is_file() and not p.is_symlink() and "__pycache__" not in p.parts and ".git" not in p.parts:
            lines_out.append(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}\n")
    write("SHA256SUMS", "".join(lines_out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    final = parser.parse_args().final
    if ROOT == OLD:
        raise SystemExit("Refusing to write to the archive")
    if (ROOT / "SHA256SUMS").exists():
        raise SystemExit("Report already sealed")
    data = build(final)
    keys = sorted(set().union(*(r.keys() for r in data["rows"])))
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=keys)
    writer.writeheader()
    for r in data["rows"]:
        writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                         for k, v in r.items()})
    write("episodes.csv", out.getvalue())
    write("REPORT.md", render(data))
    write("summary.json", json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({k: data[k] for k in ("scored", "passed", "gates", "issues", "groups")}))
    if final:
        manifest()


if __name__ == "__main__":
    main()
