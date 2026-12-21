"""Post-evaluation LoRA switch check. Run once with R set, after EVAL_END and before stop."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

R = Path(os.environ["R"]).resolve()
OLD = Path(os.environ.get("R433", R.parent / "ablation_v4_3_3_10pct")).resolve()
sys.path.insert(0, str(R / "release_v4_3_4/src"))
from XPolicyLab.policy.Libero_Agent_Lento import control_plane_v3 as pc

FILES = ("adapter_model.safetensors", "adapter_config.json")
CHAT = dict(
    messages=[dict(role="user", content=(
        "Complete this Python line for grounding the rim of a black bowl. "
        "Return only the completed line.\nrobo.ground(query="
    ))],
    temperature=0.0, seed=7, max_tokens=8, logprobs=True, top_logprobs=8,
    chat_template_kwargs={"enable_thinking": False},
)


class ProbeError(Exception):
    """Only fixed, non-sensitive messages are included in the report."""


def require(condition, message):
    if not condition:
        raise ProbeError(message)


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stream_rows(root):
    rows = read(root / "matrix.json")
    return sorted((x for x in rows if x["group"] == "D-LoRA" and x["task"] == "black_bowl"),
                  key=lambda x: x["init"])


def discover(root, row, history):
    sid = pc.valid_id(row["id"])
    stream = root / "streams" / sid
    for ep in range(row["episodes"], 0, -1):
        report = stream / "updates" / f"ep{ep}" / "UPDATE_REPORT.json"
        if not report.is_file():
            continue
        update = read(report)
        training = update.get("training", {})
        status = update.get("status")
        info = dict(source="v433_supplement" if root == OLD else "current",
                    source_stream=sid, episode=ep, init=row["init"], status=status)
        history.append(info)
        accepted = status == "accepted" and update.get("rollback") is False
        # A v4.3.3 candidate may have trained successfully and then failed the old eviction.
        if not accepted and not (root == OLD and status == "rejected" and
                                 update.get("error", {}).get("message") == "Inactive adapter cache eviction failed"):
            continue
        require(update["stream_id"] == sid and update["group"] == "D-LoRA" and
                update["episode"] == ep and training.get("stream_id") == sid and
                training.get("completed") and training.get("migration_passed") and
                0 < float(training["adapter_delta_l2"]) < math.inf, "unverified_training")
        adapter = report.parent / "training/adapter"
        require(Path(training["adapter"]).resolve() == adapter.resolve(), "training_path_mismatch")
        if not all((adapter / f).is_file() for f in FILES):
            info["issue"] = "missing_adapter_files"
            if root != OLD:
                return None
            continue
        for f in FILES:
            pc.inside(adapter / f, stream)
        info.update(hashes={f: file_hash(adapter / f) for f in FILES},
                    training_delta_l2=training["adapter_delta_l2"], report_sha256=file_hash(report))
        if root != OLD:
            ctl = pc.StreamControl(R, sid)
            state = ctl.state()
            require(not state.get("leases") and state["group"] == "D-LoRA" and
                    Path(state["root"]).resolve() == stream.resolve() and
                    Path(state["checkpoint"]).resolve() == adapter.resolve() and
                    state["model"] == update["active"]["model"] and
                    state["version"] == update["active"]["version"], "active_commit_mismatch")
            info["model"] = state["model"]
            return ctl, None, info

        # Isolate the archived, never formally accepted candidates. No old registry is touched.
        probe_id = "probe434-" + sid
        dest = R / "runtime/probe" / probe_id
        dest.mkdir(parents=True, exist_ok=False)
        for f in FILES:
            shutil.copyfile(adapter / f, dest / f)
            require(file_hash(dest / f) == info["hashes"][f], "supplement_copy_mismatch")
        ctl = pc.StreamControl(R, probe_id)
        ctl.register(dest, "D-LoRA")
        info["model"] = f"v3-{probe_id}-ep{ep}-probe"
        return ctl, (info["model"], str(dest)), info
    return None


def measure(label, item, records):
    ctl, candidate, info = item
    base = label.startswith("base")
    expected = pc.BASE if base else info["model"]
    out = dict(label=label, requested_model=expected)
    records.append(out)
    with ctl.inference(candidate=(pc.BASE, None) if base else candidate, timeout_s=8) as lease:
        require(lease["model"] == expected, "wrong_lease")
        if not base:
            out["weight_sha256"] = file_hash(Path(lease["adapter_path"]) / FILES[0])
            require(out["weight_sha256"] == info["hashes"][FILES[0]], "leased_weight_mismatch")
        response = pc.http(ctl.settings["planner_port"], "/v1/chat/completions",
                           dict(CHAT, model=expected), timeout=30)
        out.update(http_status=response["status"], elapsed_s=response["elapsed_s"])
        require(response["status"] == 200, "generation_http_error")
        body = response["body"]
        out["returned_model"] = body.get("model")
        require(out["returned_model"] == expected, "wrong_response_model")
        content = (body["choices"][0].get("logprobs") or {}).get("content")
        require(content, "missing_token_logprobs")
        rows = []
        for pos in content:
            # Use token bytes when possible, to avoid conflating distinct UTF-8 fragments.
            def token_key(t):
                return bytes(t["bytes"]).hex() if t.get("bytes") else "text:" + t["token"]
            top = {token_key(t): float(t["logprob"]) for t in [*pos["top_logprobs"], pos]}
            require(all(math.isfinite(x) for x in top.values()), "nonfinite_logprob")
            rows.append(dict(chosen=token_key(pos), logp=top))
        out.update(logprobs=rows, logprobs_sha256=digest(rows), queue_s=lease["queue_s"])
        return rows


def compare(a, b):
    # Stop at the first divergent greedy token. Subsequent contexts would differ.
    diffs = []
    steps = 0
    for x, y in zip(a, b):
        steps += 1
        for token in x["logp"].keys() & y["logp"].keys():
            diffs.append(abs(x["logp"][token] - y["logp"][token]))
        if x["chosen"] != y["chosen"]:
            break
    return dict(common_context_steps=steps, matched_logprobs=len(diffs),
                max_abs_delta=max(diffs, default=None),
                mean_abs_delta=math.fsum(diffs) / len(diffs) if diffs else None,
                same_tokens=[x["chosen"] for x in a] == [x["chosen"] for x in b],
                same_topk=[sorted(x["logp"]) for x in a] == [sorted(x["logp"]) for x in b])


def check(out):
    require(R != OLD and (R / "EVAL_END.json").is_file(), "not_post_evaluation")
    cfg = read(R / "control/settings.json")
    require(int(cfg["max_loras"]) == 1 and Path(cfg["streams"]).resolve() == R / "streams",
            "wrong_control_namespace_or_slot_count")
    rows = stream_rows(R)
    require(len(rows) == 2 and len({x["id"] for x in rows}) == 2, "expected_two_streams")
    found = [discover(R, r, out["evidence"]) for r in rows]
    out["current_accepted_available"] = sum(x is not None for x in found)
    if None in found:
        out["scope"] = "supplemental_switch_only"
        if (OLD / "matrix.json").is_file():
            archived = stream_rows(OLD)
            for i, r in enumerate(rows):
                if found[i] is None:
                    old = next((s for s in archived if s["init"] == r["init"]), None)
                    if old:
                        found[i] = discover(OLD, old, out["evidence"])
    else:
        out["scope"] = "current_accepted_pair"
    out["adapters"] = [item[2] if item else None for item in found]
    require(None not in found, "fewer_than_two_real_adapters")
    a, b = found
    require(a[2]["hashes"][FILES[0]] != b[2]["hashes"][FILES[0]], "identical_adapter_weights")
    before = [ctl.state() for ctl, _, _ in found]
    sequence = [("base_before", a), ("A", a), ("B", b), ("A_reload", a), ("base_after", a)]
    x, y, z, yy, xx = [measure(label, item, out["requests"]) for label, item in sequence]
    out["logical_states_unchanged"] = before == [ctl.state() for ctl, _, _ in found]
    d = out["deltas"] = dict(base_A=compare(x, y), base_B=compare(x, z), A_B=compare(y, z),
                             base_repeat=compare(x, xx), A_repeat=compare(y, yy))
    repeats = [d[k] for k in ("base_repeat", "A_repeat")]
    require(out["logical_states_unchanged"], "logical_commit_changed")
    require(all(v["same_tokens"] and v["same_topk"] and v["matched_logprobs"] and
                v["max_abs_delta"] <= 1e-5 for v in repeats), "repeatability_not_verified")
    require(all(d[k]["matched_logprobs"] and d[k]["max_abs_delta"] > 1e-3
                for k in ("base_A", "base_B", "A_B")), "insufficient_logprob_separation")
    out["switch_passed"] = True
    out["passed"] = out["scope"] == "current_accepted_pair"


if __name__ == "__main__":
    path = R / "probe.json"
    if path.exists() or not (R / "EVAL_END.json").exists() or R == OLD:
        raise SystemExit("Refusing repeated or non-post-evaluation probe")
    out = dict(passed=False, switch_passed=False, start_ns=time.monotonic_ns(),
               evidence=[], requests=[], prompt=CHAT, prompt_sha256=digest(CHAT),
               repeat_max_abs_tolerance=1e-5, effect_min_max_abs_delta=1e-3)
    try:
        check(out)
    except Exception as exc:
        out["error"] = str(exc) if isinstance(exc, ProbeError) else type(exc).__name__
    out["end_ns"] = time.monotonic_ns()
    with path.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: out.get(k) for k in ("passed", "switch_passed", "scope", "error")}))
