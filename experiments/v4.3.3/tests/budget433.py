"""Offline-only. Use offline.sh tests/budget433.py [--legacy-gates | D_LO_RA_EP4 B_PLUS_EP4]."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("run with offline.sh, assertions on and GPUs masked")


def legacy():
    # Keep all old assertions, including soft, terminal, total and clip.
    # The v4.3.2 two-field fixture emits neither clipping nor encoder data.
    # Supply an explicitly synthetic descending encoder and run the real cap()
    # on each synthetic policy command. Never install this in production.
    import gates
    from material_bridge import cap

    class FixtureScope(list):
        def append(self, pair):
            frag, enabled = pair
            cmd = [0., 0., -.4]
            applied = cap(cmd, .03, 14.49, 52.5) if enabled else cmd
            super().append((frag, enabled, applied is not cmd, True, cmd[2],
                            applied[2], .03 if enabled else 0.))
            t = len(self) * .05
            self.adapter.rows.append(dict(time=t, position=(0., 0., 1. - .006*t)))

    def namespace(**data):
        if "scope" in data and "adapter" in data:
            assert data["scope"] == []
            data["scope"] = FixtureScope()
            data["scope"].adapter = data["adapter"]
            data["adapter"].rows = []
        return NS(**data)

    print("Fixture adapter only: synthetic 20 Hz encoder descent 6 mm/s and cap() clipping.")
    gates.trial = gates.local(gates.trial, NS=namespace)
    return gates.run()


def bridge(remaining, start=0):
    return NS(facade=NS(steps=NS(count=start), args=NS(max_steps=start+remaining)),
              latch=NS(holding_fragile=True), scope=[],
              adapter=NS(ctrl=NS(kp=[150., 150., 52.5]), rows=[], _in_recovery=False),
              layer=NS(expectation=NS(mode=Mode.EXPECTED_CONTACT, phase="during_descent"),
                       detector=NS(holding=True), early=False))


def synthetic():
    results = {}

    def trial(name, expected, dz=.0003, clip=True, n=20, remaining=2000,
              stall_at=None, release=False, prior=False, gap=False):
        b = bridge(remaining)
        if prior:
            b.scope.append((True, True, True, True, -.4, -.06, .03))
            b.adapter.rows.append(dict(time=0., position=(0., 0., 1.)))
        budget = Budget(b, n)
        for j in budget.steps(n):
            i = j + 1
            b.facade.steps.count = i
            if release and i == n:
                b.layer.detector.holding = False
            z = 1. - min(i, stall_at or i)*dz
            # Non-policy clipping cannot qualify a decision.
            b.scope.extend([(True, True, clip, True, -.4 if clip else -.05, -.05, .03),
                            (True, True, True, False, -.4, -.05, .03)])
            b.adapter.rows.extend([None, dict(time=.05*i, position=(0., 0., z))])
            if gap and i == n-1:
                b.adapter.rows[-1]["time"] = float("nan")
        meta = budget.finish()
        assert meta["used"] == meta["effective"] == expected, (name, meta)
        assert meta["extra_iterations"] == meta["extra_steps_used"] == max(0, expected-n)
        if not clip:
            assert meta["first_slow_frame"] is None and meta["clipped_ticks"] == 0
        if expected > n:
            assert meta["min_extra_progress_mm"] >= 1. - 1e-9
        results[name] = meta

    trial("no_policy_clip", 20, clip=False)
    trial("no_clip_carryover", 20, clip=False, prior=True)
    trial("stall_after_clip", 20, dz=0.)
    trial("upward", 20, dz=-.0003)
    trial("below_threshold", 20, dz=.0000999)
    trial("threshold_inclusive", 60, dz=.0001)
    trial("lost_hold", 20, release=True)
    trial("missing_sample", 20, gap=True)
    trial("short_window", 8, n=8)
    trial("stall_during_extension", 27, stall_at=20)
    trial("slowdown_1_5x", 30, dz=.001)
    trial("no_slowdown", 20, dz=.002)
    trial("remaining_below_n", 16, remaining=16)
    trial("remaining_cap", 28, remaining=28)
    trial("absolute_cap", 1000, n=400)
    return results


def replay(ep, stalled):
    paths = [ep / name for name in ("force_macros.jsonl", "material_500hz.jsonl", "physics_log.npz")]
    macro = json.loads(paths[0].read_text().splitlines()[13])  # M14, one-based
    old = macro["step_budget"]
    start, end = macro["physics_start"], macro["physics_end"]
    n, used = old["requested"], old["used"]
    assert n == 120 and used == macro["env_end"] - macro["env_start"]
    with paths[1].open() as f:
        rows = [json.loads(line) for line in itertools.islice(f, start, end)]
    with np.load(paths[2], allow_pickle=False) as z:
        pos, ts, kp, recovery = (z[key] for key in ("position", "time", "controller_kp", "recovery"))
    assert len(rows) == end-start == 25*used and start > 0
    for i, row in enumerate(rows):
        assert row["i"] == start+i and row["policy_tick"] == (i % 25 == 0)
        assert abs(float(ts[start+i]) - row["time_s"]) < 1e-5
        assert row["clipped"] == (row["cmd_z"] != row["applied_z"])
    enabled = sum(r["enabled"] for r in rows[::25])
    clipped = sum(r["clipped"] for r in rows[::25])
    b = bridge(old["remaining"], macro["env_start"])
    b.scope = [None]*start
    b.adapter.rows = [None]*(start-1) + [dict(position=pos[start-1], time=ts[start-1])]
    budget = Budget(b, n)
    loop = budget.steps(n)
    # One extra range() request can return from the servo before executing another step.
    # Reproduce only logged requests and never fabricate a follow-up control frame.
    requests = n + old["extra_iterations"]
    assert requests in (used, used+1)
    for j in range(requests):
        if next(loop, None) is None or j == used:
            break
        samples = rows[25*j:25*(j+1)]
        for r in samples:
            b.scope.append(tuple(r[k] for k in ("holding_fragile", "enabled", "clipped",
                                                 "policy_tick", "cmd_z", "applied_z", "nominal_mps")))
        r = samples[-1]
        k = r["i"]
        b.adapter.rows.extend([None]*24 + [dict(position=pos[k], time=ts[k])])
        b.adapter.ctrl.kp = kp[k]
        b.adapter._in_recovery = bool(recovery[k])
        b.latch.holding_fragile = r["holding_fragile"]
        b.layer.detector.holding = r["holding"]
        b.layer.expectation.mode = Mode.EXPECTED_CONTACT if r["mode"] == "MODE_EXPECTED_CONTACT" else Mode.FREE_SPACE
        b.layer.expectation.phase = r["phase"]
        b.facade.steps.count += 1
    loop.close()
    new = budget.finish()
    if stalled:
        assert (used, enabled, clipped, old["extra_iterations"]) == (360, 360, 0, 240)
        assert new["used"] == new["effective"] == n and new["last_progress_mm"] < 1.
        assert new["extra_iterations"] == new["clipped_ticks"] == 0
    else:
        assert (used, clipped, old["extra_iterations"]) == (166, 146, 47)
        assert new["used"] == used and new["extra_iterations"] == 47, new
        assert new["extra_steps_used"] == 46 and new["clipped_ticks"] == clipped
        assert new["min_extra_progress_mm"] >= 1. and new["effective"] <= 360
    return dict(ep=str(ep), macro=14, recorded_enabled_ticks=enabled, recorded_clipped_ticks=clipped,
                old=old, replay=new, sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-gates", action="store_true")
    parser.add_argument("episodes", nargs="*", type=Path)
    args = parser.parse_args()
    if args.legacy_gates:
        assert not args.episodes
        raise SystemExit(legacy())
    if len(args.episodes) != 2:
        parser.error("pass D-LoRA init 43 ep4 followed by B+ init 43 ep4")
    import itertools
    import platform
    import numpy as np
    platform.processor()
    def deny(event, args):
        if event in ("socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo", "subprocess.Popen", "os.system"):
            raise RuntimeError("offline only: "+event)
    sys.addaudithook(deny)
    from budget import Budget
    from force_layer_v3_3_wrapper import Mode
    cases = synthetic()
    a, b = replay(args.episodes[0], True), replay(args.episodes[1], False)
    print(json.dumps(dict(passed=True, passed_count=len(cases)+2, total=len(cases)+2,
                          synthetic=cases, D_LoRA_43_M14=a, B_plus_43_M14=b),
                     indent=2, allow_nan=False))
