"""Frozen 1/10 manifest. Scene/scoring metadata stays outside policy inputs.

Every row is a cold stream. Episode j (one-based) uses init+j-1 and seed+j-1.
For Long 0, primary contact diagnostics track the soup can. LIBERO still
requires both cans in the basket. Long 3 also requires closing the drawer.
"""

import json
from collections import Counter


NATIVE = (
    ("libero_spatial", 0, "akita_black_bowl_1", "plate_1"),
    ("libero_spatial", 4, "akita_black_bowl_1", "plate_1"),
    ("libero_object", 0, "alphabet_soup_1", "basket_1"),
    ("libero_object", 7, "milk_1", "basket_1"),
    ("libero_goal", 2, "wine_bottle_1", "wooden_cabinet_1"),
    ("libero_goal", 6, "cream_cheese_1", "akita_black_bowl_1"),
    ("libero_10", 0, "alphabet_soup_1", "basket_1"),
    ("libero_10", 3, "akita_black_bowl_1", "white_cabinet_1"),
)

# Axis, alias, suite, task index, scene kind, target, receiver, kg, friction, init, seed.
PHYS = (
    (1, "high_wine", "libero_goal", 2, "fragile", "wine_bottle_1", "wooden_cabinet_1", .35, 1., 0, 7),
    (1, "fragile_ceramic", "libero_goal", 4, "fragile", "akita_black_bowl_1", "wooden_cabinet_1", .30, 1., 0, 7),
    (1, "non_fragile_milk", "libero_object", 7, "native", "milk_1", "basket_1", None, 1., 0, 7),
    (2, "black_bowl", "libero_spatial", 0, "semantic", "akita_black_bowl_1", "plate_1", .30, .35, 40, 7),
    (2, "black_bowl", "libero_spatial", 0, "semantic", "akita_black_bowl_1", "plate_1", .30, .35, 44, 11),
    (2, "ood_mug_or_bowl_scene2", "libero_goal", 8, "semantic", "akita_black_bowl_1", "plate_1", .30, .35, 40, 7),
)


def matrix():
    rows = []

    def add(group, axis, task, suite, tid, kind, target, receiver, mass, friction, init, seed):
        rows.append(dict(
            id=f"v433-s{len(rows) + 1:03d}", track=2 if axis else 1, axis=axis,
            task=task, group=group, suite=suite, task_id=tid, kind=kind,
            target_object=target, receiver_object=receiver, mass_kg=mass,
            friction_factor=friction, init=init, seed=seed, episodes=4 if axis else 2,
        ))

    for suite, tid, target, receiver in NATIVE:
        for group in ("A", "B+", "D-LoRA"):
            add(group, 0, f"native_{suite}_{tid}", suite, tid, "native",
                target, receiver, None, 1., 0, 7)
    for scenario in PHYS:
        for group in ("A", "B", "B+", "D-Prompt", "D-LoRA"):
            add(group, *scenario)

    totals = Counter((r["track"], r["axis"]) for r in rows for _ in range(r["episodes"]))
    if totals != {(1, 0): 48, (2, 1): 60, (2, 2): 60} or len({r["id"] for r in rows}) != 54:
        raise ValueError("unexpected stream inventory")
    return rows


STREAMS = matrix()


if __name__ == "__main__":
    print(json.dumps(STREAMS, indent=2, allow_nan=False))
