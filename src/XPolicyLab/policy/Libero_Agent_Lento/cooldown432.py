"""The first attempt ends at release/re-close. A retry cannot repair its evidence."""
import math
from pathlib import Path
from .slow_lora_ttt import rows, assert_no_gt
from .slow_lora_ttt_v2_cool import cooldown_decision as original
from material_prompt import normalize


def grip(tool, args):
    if tool == 'set_gripper':
        return normalize(args)[0]['gripper']
    value = args.get('gripper')
    return value if type(value) in (float, int) else 0


def first_lift_valid(receipt):
    m = receipt.get('tared_payload_kg_est')
    return (receipt.get('event') != 'GRASP_EMPTY' and receipt.get('stable_lift_tare') is True
            and type(m) in (float, int) and math.isfinite(m) and m > 0)


def signals(output):
    events = rows(Path(output) / 'ttt_updates.jsonl')
    assert_no_gt(events)
    commands = [(r['action']['tool'], grip(r['action']['tool'], r['action']['requested']))
                for r in events]
    start = next((i for i, (_, g) in enumerate(commands) if g > 0), None)
    end = len(events)
    if start is not None:
        end = next((i for i, (tool, g) in enumerate(commands) if i > start and
                    (g < 0 or (tool == 'set_gripper' and g > 0))), end)
    window = events[start:end] if start is not None else []
    lift = next((r for r in window[1:] if r['phase'] == 'during_lift'
                 and r['action']['tool'] in ('move_pose', 'move_delta')), {})
    def has(seq, name):
        return any(e['event'] == name for e in seq)
    slip, empty, collision = [sum(e['event'] == name for e in events)
                              for name in ('SLIP_DROPPED', 'GRASP_EMPTY', 'UNEXPECTED_COLLISION')]
    return dict(slip_count=slip, empty_count=empty, collision_count=collision,
                first_grasp_confirmed=bool(window and window[0]['event'] == 'GRASP_CONFIRMED'),
                opening_collision_empty=has(events[:start], 'UNEXPECTED_COLLISION') and has(window, 'GRASP_EMPTY'),
                physical_surprise_count=slip + empty + collision, first_close_macro_index=start,
                first_attempt_end_macro_index=end, first_lift_valid=first_lift_valid(lift),
                first_lift_index=lift.get('macro_index'), first_lift_event=lift.get('event'),
                first_lift_kg=lift.get('tared_payload_kg_est'), source='ordered force receipts')


def cooldown_decision(control, signals, pair_ready, pair_new=True):
    if set(control) != {'planner_rounds', 'truncated', 'error'}:
        raise ValueError('Expected only the three non-evaluator harness fields')
    eligible = signals['first_grasp_confirmed'] and signals['first_lift_valid']
    return original(control, dict(signals, first_grasp_confirmed=eligible), pair_ready, pair_new)
