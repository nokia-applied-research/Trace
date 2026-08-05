"""Boundary construction from recorded AppWorld trajectories. Pure Python.

A boundary is one compaction event: at step ``b_step`` the agent's raw history
was replaced by a summary. Each boundary defines two renderings of the SAME
execution state:

  PRE   the control. For the first compaction this is the full raw prefix, and
        for a later compaction it is the PREVIOUS summary plus the raw suffix.
        No previous summary is ever fabricated -- that would compare a real
        compressor against a synthetic one.
  POST  the treatment: the real recorded summary, plus the single raw turn that
        ``preserve_last_k_turns = 1`` keeps.

Everything here is deterministic and hash-checkable, so ``verify_against`` can
confirm this code reproduces the shipped ``boundaries.jsonl`` exactly. Running
new rollouts is the part that needs AppWorld; constructing boundaries is not.
"""
from __future__ import annotations

from collections import Counter

from .. import core


def _turn(e) -> dict:
    """One recorded turn, as it enters a context hash.

    Observations are truncated at 4000 chars to match the collector. The
    truncation is part of the hashed identity, so changing it invalidates every
    recorded ``pre_context_hash``.
    """
    return {"code": e.get("code") or "",
            "observation": (e.get("observation") or "")[:4000],
            "reasoning": e.get("reasoning") or ""}


def build_for_trajectory(trajectory_id, events, *, cell=None, task_id=None,
                         split="train", outcome_label=None,
                         n_first=5, n_later=3) -> tuple[list[dict], list[dict]]:
    """(boundary rows, exclusion rows) for one recorded trajectory."""
    if cell is None or task_id is None:
        cell, task_id = trajectory_id.split("::")
    bnds = core.boundaries(events)
    num = core.steps(events)
    rows, excl = [], []

    for t in range(1, len(bnds) + 1):
        b_step, summary = bnds[t - 1]
        bid = f"{trajectory_id}#t{t}"
        first = (t == 1)
        base = {"trajectory_id": trajectory_id, "boundary_id": bid,
                "level": "boundary"}
        if not summary:
            excl.append({**base, "reason": "empty_recorded_summary"})
            continue

        hi = core.retained_turn(bnds, t)          # the preserved raw turn
        lo = core.absorbed_range(bnds, t)[0]
        missing = [i for i in range(lo, hi + 1) if i not in num]
        if missing:
            excl.append({**base,
                         "reason": f"raw_prefix_steps_missing: {missing[:8]}"})
            continue
        prefix = [num[i] for i in sorted(num) if i < b_step]
        if not prefix:
            excl.append({**base, "reason": "empty_prefix"})
            continue

        suffix = [num[i] for i in range(lo, hi + 1)]
        retained = [num[hi]]
        codes = [e.get("code") or "" for e in prefix]
        h_exact, h_func = core.historical_sets(prefix)

        pre_ctx = ({"mode": "native_raw", "summary": None,
                    "preserve": [_turn(e) for e in suffix]} if first else
                   {"mode": "summary_block", "summary": bnds[t - 2][1],
                    "preserve": [_turn(e) for e in suffix]})
        rows.append({
            "trajectory_id": trajectory_id, "boundary_id": bid, "cell": cell,
            "task_id": task_id, "split": split,
            "difficulty": cell.split("_")[2] if "_" in cell else None,
            "seed": cell.split("_")[-1] if "_" in cell else None,
            "outcome_label": outcome_label or "not_in_replay_rows",
            "boundary_type": "first_compaction" if first else "later_compaction",
            "pre_construction": "full_raw_prefix" if first
                                else "previous_summary_plus_raw_suffix",
            "compression_index": t, "n_boundaries_B": len(bnds),
            "compression_before_step": b_step,
            "raw_prefix_steps": [lo, hi],
            "retained_raw_turn_step": hi,
            "n_prefix_steps": len(prefix),
            "n_samples_per_rendering": n_first if first else n_later,
            # identity of the replayed environment state: same task, same split,
            # same code prefix => same state. NOT an AppWorld snapshot id.
            "replay_identity": core.sha({"task": task_id, "split": split,
                                         "b": b_step, "codes": codes}),
            "pre_context_hash": core.sha(pre_ctx),
            "post_context_hash": core.sha({"mode": "summary_block",
                                           "summary": summary,
                                           "preserve": [_turn(e) for e in retained]}),
            "historical_action_set_hash": core.sha(
                {"exact": sorted(h_exact), "function": sorted(h_func)}),
            "n_historical_exact": len(h_exact),
            "n_historical_function": len(h_func),
        })
    return rows, excl


def contexts_for_boundary(events, row) -> dict:
    """The literal PRE and POST contexts a rollout must be given.

    Returns ``prefix_codes`` (replayed into a fresh env with no LLM in the loop),
    plus a ``summary`` and ``preserve_turns`` per arm. The hashes are recomputed
    and asserted against ``row``, so a mismatched trajectory file fails here
    rather than silently producing an off-state rollout.
    """
    bnds = core.boundaries(events)
    num = core.steps(events)
    t = row["compression_index"]
    b_step = row["compression_before_step"]
    lo, hi = row["raw_prefix_steps"]
    first = row["boundary_type"] == "first_compaction"

    prefix = [num[i] for i in sorted(num) if i < b_step]
    suffix = [num[i] for i in range(lo, hi + 1)]
    retained = [num[hi]]

    pre = {"mode": "native_raw" if first else "summary_block",
           "summary": None if first else bnds[t - 2][1],
           "preserve": [_turn(e) for e in suffix]}
    post = {"mode": "summary_block", "summary": bnds[t - 1][1],
            "preserve": [_turn(e) for e in retained]}
    if core.sha(pre) != row["pre_context_hash"]:
        raise ValueError(f"PRE context drift at {row['boundary_id']}")
    if core.sha(post) != row["post_context_hash"]:
        raise ValueError(f"POST context drift at {row['boundary_id']}")

    return {"boundary_id": row["boundary_id"], "task_id": row["task_id"],
            "split": row["split"],
            "prefix_codes": [e.get("code") or "" for e in prefix],
            "replay_identity": row["replay_identity"],
            "PRE": pre, "POST": post}


def verify_against(reference_jsonl, load_events) -> dict:
    """Rebuild every boundary and compare all four hashes to the shipped file.

    ``load_events(trajectory_id) -> events`` supplies the recorded trajectory.
    Returns a report; ``ok`` is True only when every hash of every boundary
    matches, which is what makes this module trustworthy rather than merely
    plausible.
    """
    ref = core.read_jsonl(reference_jsonl)
    by_traj: dict[str, list[dict]] = {}
    for r in ref:
        by_traj.setdefault(r["trajectory_id"], []).append(r)

    fields = ["replay_identity", "pre_context_hash", "post_context_hash",
              "historical_action_set_hash", "compression_before_step",
              "raw_prefix_steps", "boundary_type", "n_historical_exact"]
    checked, mismatches, missing = 0, [], []
    for tid, refs in sorted(by_traj.items()):
        events = load_events(tid)
        if events is None:
            missing.append(tid)
            continue
        got = {r["boundary_id"]: r for r in
               build_for_trajectory(tid, events, split=refs[0]["split"])[0]}
        for r in refs:
            g = got.get(r["boundary_id"])
            if g is None:
                mismatches.append({"boundary_id": r["boundary_id"],
                                   "field": "*", "reason": "not rebuilt"})
                continue
            checked += 1
            for f in fields:
                if g.get(f) != r.get(f):
                    mismatches.append({"boundary_id": r["boundary_id"],
                                       "field": f, "expected": r.get(f),
                                       "got": g.get(f)})
    return {"n_reference": len(ref), "n_checked": checked,
            "n_trajectories_missing": len(missing),
            "trajectories_missing": missing[:20],
            "n_mismatches": len(mismatches), "mismatches": mismatches[:20],
            "by_type": dict(Counter(r["boundary_type"] for r in ref)),
            "ok": not mismatches and checked == len(ref)}
