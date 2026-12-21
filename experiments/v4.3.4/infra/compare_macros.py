#!/usr/bin/env python3
"""Read-only, paired black_bowl macro audit. JSON goes to stdout. No project imports."""
import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

DEFAULT_OLD = Path.cwd().parent / "ablation_v4_3_3_10pct"
INITS = range(40, 48)
ARMS = ("B", "B+", "D-LoRA")
PHYSICAL = ("move_pose", "move_delta", "set_gripper")
HASHES = ("init_state_sha256", "agentview_rgb_sha256", "robot0_eye_in_hand_rgb_sha256")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]


def rpc(r):
    # Cross-arm comparisons remove only fragile, preserving any other difference.
    args = r["arguments"].copy()
    if r["tool"] == "set_gripper":
        args.pop("fragile", None)
    return {"tool": r["tool"], "arguments": args}


def native_rpc(r):
    # Match the normalizer used by material_prompt.py when checking force receipts.
    q = rpc(r)
    if q["tool"] == "set_gripper":
        a = q["arguments"]
        v = a.pop("state", a.get("gripper"))
        a["gripper"] = {"close": 1, "open": -1, "hold": 0}.get(v, v)
    return q


def grip(m):
    v = m["arguments"].get("gripper")
    return v if isinstance(v, (float, int)) else {"close": 1, "open": -1}.get(v, 0)


def event(m):
    return m["physical"]["event_type"]


def stable(m):
    e = m["physical"]
    return bool(e["grasped"] and e["payload_tare_ready"] and not e["early_stopped"]
                and m["phase"] == "during_lift")


def valid_lift(m):
    kg = m["physical"].get("tared_payload_kg_est")
    return bool(stable(m) and event(m) != "GRASP_EMPTY" and type(kg) in (float, int)
                and math.isfinite(kg) and kg > 0)


def first(values, start, end, predicate):
    return next((i for i in range(start, end) if predicate(values[i])), None)


def xyz(r):
    # RuntimeLineageRecorder gives grounding precedence over the actual EEF position.
    # Never label a successful image grounding's coordinates as the achieved EEF.
    if r["tool"] == "ground" or r.get("observation_id"):
        return None
    if r["tool"] == "move_pose" and r.get("query") and r.get("event") == "FREE_DONE":
        return None
    return (r.get("result_pose") or {}).get("xyz_m")


def delta(a, b):
    if a is None or b is None:
        return None
    return [round((y-x)*1000, 8) for x, y in zip(a, b)]


def dist(a, b):
    return round(math.dist(a, b)*1000, 8) if a is not None and b is not None else None


def examine(root, row):
    d = root / row["source"]
    report = read(d / "report.json")
    runtime = lines(d / "runtime.jsonl")
    m = lines(d / "force_macros.jsonl")
    physical = [r for r in runtime if r["tool"] in PHYSICAL]
    if len(m) != len(physical) or [r["sequence"] for r in runtime] != list(range(1, len(runtime)+1)):
        raise ValueError("runtime/force length or order")
    for j, (r, f) in enumerate(zip(physical, m)):
        if native_rpc(r) != rpc(f) or r.get("event") not in (None, event(f)):
            raise ValueError(f"runtime/force mismatch M{j+1}")
    if (d/"ttt_updates.jsonl").exists():
        receipts = lines(d/"ttt_updates.jsonl")
        if (len(receipts) != len(m) or any(t["macro_index"] != j or t["event"] != event(f)
                or t["stable_lift_tare"] != stable(f) for j,(t,f) in enumerate(zip(receipts,m)))):
            raise ValueError("ttt_updates discrepancy")
    if (any(row[k] != report[k] for k in ("seed", "group", "init_id", "episode", "success"))
            or row["seed"] != row["init_id"]-33):
        raise ValueError("episode identity or score")
    def point(j):
        if j is None:
            return None
        f, r = m[j], physical[j]
        return dict(M=j+1, cell=r["cell"], event=event(f), rpc=rpc(r), phase=f["phase"],
                    request_no=r["sequence"], valid_lift=valid_lift(f), target_m=f["target_world_m"],
                    eef_after_m=xyz(r), steps=f["env_end"]-f["env_start"])
    def is_lift(f):
        return f["phase"] == "during_lift" and f["tool"] in PHYSICAL[:2]
    attempts = []
    for j, f in enumerate(m):
        if f["tool"] != "set_gripper" or grip(f) <= 0:
            continue
        stop = first(m,j+1,len(m),lambda a: grip(a)<0 or (a["tool"]=="set_gripper" and grip(a)>0))
        stop = len(m) if stop is None else stop
        lift = first(m,j+1,stop,is_lift)
        # Distinguish an open-gripper retraction from an actual attempt to lift.
        approach = next((k for k in reversed(range(j)) if m[k]["tool"] in PHYSICAL[:2]),None)
        actual = xyz(physical[j-1]) if j else None
        target = m[approach]["target_world_m"] if approach is not None else None
        query = next((r["query"] for r in reversed(runtime[:physical[j]["sequence"]-1])
                      if r.get("query") and r["tool"] in ("move_pose","ground")),None)
        attempts.append(dict(close=point(j), explicit_fragile=physical[j]["arguments"].get("fragile"),
                             last_query=query, preceding_motion=point(approach), preclose_eef_m=actual,
                             preclose_error_mm=delta(target,actual) if approach==j-1 else None,
                             lift=point(lift), stable_lift=point(first(m,j+1,stop,valid_lift)),
                             until_release_events=[event(x) for x in m[j:stop]]))
    a = attempts[0] if attempts else {}
    close = a.get("close")
    start = close["M"] if close else len(m)
    first_stable = next((x["stable_lift"] for x in attempts if x["stable_lift"]), None)
    first_confirmed = next((x for x in attempts if x["close"]["event"]=="GRASP_CONFIRMED"),{})
    if (d.parent/"updates"/d.name/"UPDATE_REPORT.json").exists():
        sig = read(d.parent/"updates"/d.name/"UPDATE_REPORT.json").get("physical_signals",{})
        if sig and sig["first_lift_event"] != (a.get("lift") or {}).get("event"):
            raise ValueError("first lift event disagrees with update")
    result = {k:row.get(k) for k in ("group","init_id","seed","source","model","version","success",
              "stop_reason","planner_rounds","final_gripper_contact","final_receiver_contact",*HASHES)}
    result.update(first_query=next((r["query"] for r in runtime if r.get("query")),None),
                  first_rpc=rpc(runtime[0]) if runtime else None, first_motion=point(0) if m else None,
                  first_close_M=start if close else None, first_collision=point(first(
                      m, 0, len(m), lambda x:event(x)=="UNEXPECTED_COLLISION")),
                  first_close_query=a.get("last_query"), first_close_event=(close or {}).get("event"),
                  first_close_requested=(close or {}).get("rpc",{}).get("arguments",{}).get("steps"),
                  first_close_actual=(close or {}).get("steps"), first_lift_event=(a.get("lift") or {}).get("event"),
                  first_ascent_after_close=point(first(m,start,len(m),is_lift)),
                  first_confirmed_lift=(first_confirmed.get("lift") or {}).get("event"),
                  first_recovery_query=next((r["query"] for r in runtime[(close or {}).get("request_no",len(runtime)):]
                                             if r.get("query")),None), first_stable_lift=first_stable,
                  rounds_remaining_at_stable=(report["planner_limit"]-first_stable["cell"]
                                              if first_stable and first_stable["cell"] is not None else None),
                  recovery_events=dict(Counter(event(f) for f in m[start:])),
                  terminal=[point(j) for j in range(max(0,len(m)-3),len(m))],
                  counts=dict(rpc=len(runtime),physical=len(m),closes=len(attempts)),
                  attempts=attempts)
    return result, runtime, m


def mismatch(left, right, key):
    for i, (x, y) in enumerate(zip(left, right)):
        if key(x) != key(y):
            return i
    return min(len(left),len(right)) if len(left) != len(right) else None


def compare(a, b):
    left, rt1, m1 = a
    right, rt2, m2 = b
    def diff(rows1, rows2, key, start=0):
        i = mismatch(rows1[start:], rows2[start:], key)
        if i is None:
            return None
        i += start
        return {"number": i+1, "left": key(rows1[i]) if i<len(rows1) else None,
                "right": key(rows2[i]) if i<len(rows2) else None}
    def pre(s):
        return s["attempts"][0] if s["attempts"] else {}
    pa, pb = pre(left), pre(right)
    ia, ib = left["first_close_M"], right["first_close_M"]
    ca, cb = (pa.get("close") or {}).get("request_no"), (pb.get("close") or {}).get("request_no")
    first_diff = diff(rt1,rt2,rpc)
    prefix = (first_diff["number"]-1 if first_diff else len(rt1))
    phase = ("identical" if not first_diff else "unavailable" if ca is None or cb is None else
             "before_close" if prefix<min(ca,cb)-1 else "on_close" if prefix==ca-1==cb-1 else
             "different_close_time" if prefix < max(ca,cb) else "after_close")
    return dict(init_id=left["init_id"], success=[left["success"],right["success"]],
                pair_ok=all(left.get(k) and left[k]==right.get(k) for k in ("seed",*HASHES)),
                same_query=left["first_query"]==right["first_query"], same_first_rpc=left["first_rpc"]==right["first_rpc"],
                same_close_query=left["first_close_query"]==right["first_close_query"],
                common_rpc_count=prefix, first_rpc_difference=first_diff, divergence=phase,
                first_physical_rpc_difference=diff(m1,m2,rpc), first_event_difference=diff(m1,m2,event),
                first_target_difference=diff(m1,m2,lambda f:f["target_world_m"]),
                first_motion_target_mm=dist(left["first_motion"]["target_m"],right["first_motion"]["target_m"]),
                preclose_target_mm=dist((pa.get("preceding_motion") or {}).get("target_m"),
                                        (pb.get("preceding_motion") or {}).get("target_m")),
                preclose_actual_mm=dist(pa.get("preclose_eef_m"),pb.get("preclose_eef_m")),
                preclose_actual_delta_mm=delta(pa.get("preclose_eef_m"),pb.get("preclose_eef_m")),
                first_close_events=[left["first_close_event"],right["first_close_event"]],
                first_lift_events=[left["first_lift_event"],right["first_lift_event"]],
                same_recovery_query=left["first_recovery_query"]==right["first_recovery_query"],
                recovery_rpc_difference=diff(m1[ia:],m2[ib:],rpc) if ia and ib else None,
                recovery_event_difference=diff(m1[ia:],m2[ib:],event) if ia and ib else None,
                stable_lift_cells=[(x["first_stable_lift"] or {}).get("cell") for x in (left,right)])


def aggregate(rows):
    def counter(k):
        return dict(Counter(r[k] or "none" for r in rows))
    def by_init(fn):
        return sorted(r["init_id"] for r in rows if fn(r))
    def counts(group):
        return dict(sum((Counter(r["recovery_events"]) for r in group),Counter()))
    failures = [r for r in rows if not r["success"]]
    stable = [r for r in rows if r["first_stable_lift"]]
    cells = [r["first_stable_lift"]["cell"] for r in stable if r["first_stable_lift"]["cell"] is not None]
    return dict(n=len(rows), success=sum(r["success"] for r in rows),
                failed_inits=by_init(lambda r:not r["success"]), failed_reason=dict(Counter(r["stop_reason"] for r in failures)),
                collision_at_M2=by_init(lambda r:(r["first_collision"] or {}).get("M")==2),
                first_close=counter("first_close_event"), first_lift=counter("first_lift_event"),
                first_close_steps=dict(Counter(str(r["first_close_actual"]) for r in rows)),
                first_valid_lift_count=sum(bool((r["attempts"][0].get("lift") or {}).get("valid_lift"))
                                           for r in rows if r["attempts"]),
                first_confirmed_lift=counter("first_confirmed_lift"), recovery_events=counts(rows),
                failed_recovery_events=counts(failures), first_stable_lift_median_cell=statistics.median(cells) if cells else None,
                failed_despite_stable=by_init(lambda r:not r["success"] and r["first_stable_lift"]),
                never_stable=by_init(lambda r:not r["first_stable_lift"]),
                failed_after_stable_at_cell_22_or_later=by_init(lambda r:not r["success"] and
                    r["rounds_remaining_at_stable"] is not None and r["rounds_remaining_at_stable"]<=3),
                close_requests=sum(r["counts"]["closes"] for r in rows),
                failed_final_gripper_contact=by_init(lambda r:not r["success"] and r["final_gripper_contact"] is True))


def run(old, new):
    data, errors = {}, []
    for label, folder, arms in (("old",old,ARMS),("new",new,ARMS[1:])):
        if not (folder/"summary.json").is_file():
            if label=="old":
                raise FileNotFoundError(folder/"summary.json")
            continue
        for row in read(folder/"summary.json")["rows"]:
            if row.get("group") not in arms or row.get("task")!="black_bowl" or row.get("init_id") not in INITS:
                continue
            if row.get("state") not in ("SCORED",None) or type(row.get("success")) is not bool:
                continue
            key=label+"_"+row["group"]
            try:
                group=data.setdefault(key,{})
                if row["init_id"] in group:
                    raise ValueError("duplicate group/init")
                group[row["init_id"]]=examine(folder,row)
            except Exception as exc:
                errors.append([key,row["init_id"],type(exc).__name__,str(exc)])
    if any(len(data.get("old_"+g,{}))!=8 for g in ARMS):
        errors.append(["incomplete historical cohort"])
    comparisons={}
    for left, right in (("old_B","old_B+"),("old_B","old_D-LoRA"),("old_B+","old_D-LoRA"),
                         ("old_B","new_B+"),("old_B","new_D-LoRA"),("new_B+","new_D-LoRA"),
                         ("old_B+","new_B+"),("old_D-LoRA","new_D-LoRA")):
        ids=sorted(set(data.get(left,{})) & set(data.get(right,{})))
        if not ids:
            continue
        pairs=[compare(data[left][i],data[right][i]) for i in ids]
        diff=lambda k:[p["init_id"] for p in pairs if p.get(k) is False]
        comparisons[left+" vs "+right]=dict(n=len(pairs),unpaired=diff("pair_ok"),
            different_first_query=diff("same_query"),different_first_rpc=diff("same_first_rpc"),
            different_first_close_query=diff("same_close_query"),different_recovery_query=diff("same_recovery_query"),
            divergence=dict(Counter(p["divergence"] for p in pairs)),
            identical_preclose_eef=[p["init_id"] for p in pairs if p["preclose_actual_mm"]==0],
            pairs=pairs)
    return dict(errors=errors,method={
        "scope":"Existing reports only. No unscored or missing trajectories are imputed.",
        "alignment":"Init 40..47, seed=init-33. pair_ok checks initial-state and RGB digests from each summary.",
        "indices":"1-based. M indexes physical macros. RPC includes ground. Recovery comparison starts after each first close.",
        "rpc":"Ignore fragile only. String and numeric gripper conventions are not collapsed between arms.",
        "position":"World m. preclose error = EEF minus target in mm. EEF taken from preceding non-grounding runtime pose only.",
        "lift":"First during_lift before release or re-close (cooldown432). An open retraction is counted only under first_ascent_after_close.",
        "stable":"grasped + payload_tare_ready + no early stop + during_lift + positive finite payload estimate, per 4.3.3.",
        "timing":"First stable cell is the recorded code cell. Cells remaining use the 25-cell limit. Counts are descriptive, not causal."},
        summary={k:aggregate([r[0] for r in v.values()]) for k,v in data.items()},
        comparisons=comparisons,records={k:[v[i][0] for i in sorted(v)] for k,v in data.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", type=Path, default=DEFAULT_OLD)
    ap.add_argument("--new", type=Path, default=Path.cwd())
    args=ap.parse_args()
    if args.old.resolve()==args.new.resolve():
        ap.error("Historical and new roots must be distinct")
    report=run(args.old,args.new)
    json.dump(report,sys.stdout,ensure_ascii=False,allow_nan=False,indent=2)
    print()
    sys.exit(int(bool(report["errors"])))
