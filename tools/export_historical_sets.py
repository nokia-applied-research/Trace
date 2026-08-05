"""One-off exporter: freeze each boundary's historical action set into data/.

Run ONCE from the original research checkout, where the recorded AppWorld
trajectories are still on disk. ``boundaries.jsonl`` stores only the sha256 of
the historical action set, so without this export the standalone project cannot
recompute the exact-signature refetch counts from scratch -- it could only trust
the per-step hit flags the collector already wrote.

Every exported set is checked against ``historical_action_set_hash`` from
``boundaries.jsonl``, so a drifted or wrong trajectory file fails loudly here
rather than silently changing a score later.

    python tools/export_historical_sets.py \
        --trajectories /path/to/trajectories/<model>/<split>/_ext \
        --boundaries data/traindev_rollouts_full_v1/boundaries.jsonl \
        --out data/historical_action_sets.jsonl

This script is NOT needed to use the project; ``data/`` already ships the
export. It is kept so the derivation is auditable and repeatable.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace_cc import core  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", required=True,
                    help="dir holding <cell>/trajectories/<task_id>.json")
    ap.add_argument("--boundaries", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ext = Path(a.trajectories)
    bounds = core.read_jsonl(a.boundaries)
    cache: dict[str, dict] = {}
    rows, bad = [], []

    for b in bounds:
        cell, tid = b["trajectory_id"].split("::")
        if b["trajectory_id"] not in cache:
            p = ext / cell / "trajectories" / f"{tid}.json"
            if not p.exists():
                bad.append((b["boundary_id"], f"missing {p}"))
                continue
            cache[b["trajectory_id"]] = json.loads(p.read_text())
        d = cache[b["trajectory_id"]]

        num = core.steps(d["events"])
        prefix = [num[i] for i in sorted(num)
                  if i < b["compression_before_step"]]
        h_exact, h_func = core.historical_sets(prefix)
        got = core.sha({"exact": sorted(h_exact), "function": sorted(h_func)})
        if got != b["historical_action_set_hash"]:
            bad.append((b["boundary_id"], "hash drift"))
            continue
        rows.append({"boundary_id": b["boundary_id"],
                     "trajectory_id": b["trajectory_id"],
                     "compression_before_step": b["compression_before_step"],
                     "historical_action_set_hash": got,
                     "exact": sorted(h_exact), "function": sorted(h_func)})

    core.write_jsonl(a.out, rows)
    print(f"exported {len(rows)}/{len(bounds)} boundaries -> {a.out}")
    if bad:
        print(f"FAILED {len(bad)}:")
        for bid, why in bad[:20]:
            print(f"  {bid}: {why}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
