# Dump logged history from local wandb run files (no network), one table per run.
#   python bench/dump_wandb_history.py <logging_dir> [key ...]      default keys: loss + the three grad metrics
# Also prints the grad_block/* keys of the step with the largest grad/norm.
import glob
import json
import os
import sys

from wandb.proto import wandb_internal_pb2


def records(path):
    """Yield record payloads from a .wandb file: a 7-byte header, then LevelDB-log framing in 32 KiB blocks
    (crc 4 bytes, length 2, type 1; types 1 full, 2 first, 3 middle, 4 last). A file still being written just ends early."""
    buf = open(path, "rb").read()
    pos, block, parts = 7, 32768, []
    while pos + 7 <= len(buf):
        left = block - pos % block
        if left < 7:
            pos += left
            continue
        length, kind = int.from_bytes(buf[pos + 4 : pos + 6], "little"), buf[pos + 6]
        chunk = buf[pos + 7 : pos + 7 + length]
        if len(chunk) < length or kind not in (1, 2, 3, 4):
            return
        pos += 7 + length
        parts.append(chunk)
        if kind in (1, 4):
            yield b"".join(parts)
            parts = []


def _parse(data):
    rec = wandb_internal_pb2.Record()
    rec.ParseFromString(data)
    return rec


root = sys.argv[1]
keys = sys.argv[2:] or ["loss/current", "grad/norm", "grad/mean_norm", "grad/max"]

for path in sorted({os.path.realpath(p) for p in glob.glob(f"{root}/**/run-*.wandb", recursive=True)}):  # latest-run symlinks
    name, rows = path, []
    for data in records(path):
        rec = wandb_internal_pb2.Record()
        rec.ParseFromString(data)
        kind = rec.WhichOneof("record_type")
        if kind == "run":
            name = rec.run.display_name or rec.run.run_id
        elif kind == "history":
            row = {}
            for item in rec.history.item:
                key = item.key or "/".join(item.nested_key)
                row[key] = json.loads(item.value_json)
            rows.append(row)
    print(f"\n== {name}  ({len(rows)} history rows)")
    if "--stats" in keys:  # system metrics sampled by wandb: mean / max over the last 60% of samples (past load + warmup)
        stats = [
            {i.key: json.loads(i.value_json) for i in json_items}
            for json_items in (r.stats.item for r in map(_parse, records(path)) if r.WhichOneof("record_type") == "stats")
        ]
        tail = stats[int(len(stats) * 0.4) :]
        print(f"{len(stats)} system samples, using the last {len(tail)}")
        for k in sorted({k for s in tail for k in s}):
            vals = [s[k] for s in tail if isinstance(s.get(k), (int, float))]
            if vals and (k.startswith("gpu.") or k in ("cpu", "memory_percent", "proc.memory.rssMB")):
                print(f"  {k:<44} mean {sum(vals) / len(vals):>12.5g}   max {max(vals):>12.5g}")
        continue
    if not rows:
        continue
    if "--keys" in keys:
        print(sorted({k for r in rows for k in r}))
        continue
    print("step  " + "  ".join(f"{k:>14}" for k in keys))
    for r in rows:
        if not any(k in r for k in keys):
            continue
        print(f"{r.get('_step', '?'):>4}  " + "  ".join(f"{r[k]:>14.5g}" if k in r else f"{'-':>14}" for k in keys))
    with_norm = [r for r in rows if "grad/norm" in r]
    if with_norm:
        worst = max(with_norm, key=lambda r: r["grad/norm"])
        blocks = sorted((k, v) for k, v in worst.items() if k.startswith("grad_block/"))
        print(f"blocks at step {worst.get('_step')} (largest grad/norm {worst['grad/norm']:.4g}):")
        print("  " + " ".join(f"{k.split('/')[1]}:{v:.3g}" for k, v in blocks))
