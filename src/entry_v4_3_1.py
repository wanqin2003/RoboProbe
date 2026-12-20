"""Post-lock correction. Use instead of the original 'with extensions()' update block."""
from pathlib import Path
from correction.ordered_v4_3 import ordered, pair

def update(manager, number, episode_dir, control):
    ep=Path(episode_dir)
    stream=Path(manager.stream_root)
    if ep.parent.resolve()!=stream.resolve():
        raise ValueError("Wrong stream")
    if (ep/'ttt_updates.jsonl').exists() or (stream/f'updates/ep{number}').exists():
        raise FileExistsError("Cannot replace a previous transaction")
    if not pair.rows(ep/'runtime.jsonl') or not pair.rows(ep/'force_macros.jsonl'):
        raise ValueError("Missing physical evidence or live calls")
    with ordered(number,ep,stream):
        receipts=pair.rows(ep/'ttt_updates.jsonl')
        if len(receipts)!=len(pair.rows(ep/'force_macros.jsonl')) or any((r['episode'],r['macro_index'])!=(number,i) for i,r in enumerate(receipts)):
            raise ValueError("Incomplete or misaligned receipts before signal read")
        return manager.after_episode(number,ep,control)
