"""Sanity checks on a collected rollout set. Pure Python, runs on frozen data.

These are the checks that decide whether a comparison is admissible at all. They
exist because each one guards against a way this experiment could look like it
worked while measuring nothing:

``paired_arms``       every boundary has both a PRE and a POST arm. Without the
                      control, POST behaviour is just agent noise.
``context_identity``  each rollout's ``context_hash`` equals the arm's hash from
                      ``boundaries.jsonl``. This is what proves PRE and POST
                      differ ONLY in the compression, and it is also what lets
                      rollouts be reused across runs.
``replay_identity``   PRE and POST of a boundary replayed the same code prefix,
                      so they started from the same environment state.
``no_teacher_forcing`` no executed action equals the recorded continuation the
                      agent was supposed to produce. If the harness leaked the
                      future, every result would be an artefact.
``historical_membership`` the refetch flags agree with recomputation from the
                      exported historical action sets.
``early_termination`` PRE and POST end for comparable reasons; a rate gap would
                      mean the horizons are not comparable.

    python -m trace_cc.collect.checks --data data
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .. import core
from ..verifier import MAX_PRIMARY_ACTIONS, is_error


def _load(data_dir, collection):
    d = Path(data_dir) / collection
    bounds = {b["boundary_id"]: b for b in core.read_jsonl(d / "boundaries.jsonl")}
    rolls = core.read_jsonl(d / "rollouts.jsonl")
    hist = {h["boundary_id"]: h for h in
            core.read_jsonl(Path(data_dir) / "historical_action_sets.jsonl")}
    return bounds, rolls, hist


def run(data_dir="data", collection="traindev_rollouts_full_v1",
        trajectories=None) -> dict:
    bounds, rolls, hist = _load(data_dir, collection)
    by: dict[str, dict[str, list]] = {}
    for r in rolls:
        by.setdefault(r["boundary_id"], {}).setdefault(r["rendering"], []).append(r)

    checks: dict[str, dict] = {}

    # --- 1. both arms present -------------------------------------------
    missing = [bid for bid in bounds
               if not (by.get(bid, {}).get("PRE") and by.get(bid, {}).get("POST"))]
    checks["paired_arms"] = {"n_boundaries": len(bounds),
                             "n_missing_an_arm": len(missing),
                             "examples": missing[:10],
                             "pass": not missing}

    # --- 2. context identity --------------------------------------------
    bad_ctx = []
    for r in rolls:
        b = bounds.get(r["boundary_id"])
        if b is None:
            continue
        want = b["pre_context_hash"] if r["rendering"] == "PRE" else b["post_context_hash"]
        if r.get("context_hash") != want:
            bad_ctx.append({"boundary_id": r["boundary_id"],
                            "rendering": r["rendering"],
                            "sample_index": r.get("sample_index")})
    checks["context_identity"] = {
        "_why": "PRE and POST must differ only in the compression",
        "n_rollouts": len(rolls), "n_wrong_context": len(bad_ctx),
        "examples": bad_ctx[:10], "pass": not bad_ctx}

    # --- 3. same replayed state for both arms ---------------------------
    bad_state = []
    for bid, arms in by.items():
        ids = {r.get("replay_identity") for rs in arms.values() for r in rs}
        want = bounds.get(bid, {}).get("replay_identity")
        if len(ids) != 1 or (want and ids != {want}):
            bad_state.append({"boundary_id": bid, "found": sorted(x or "" for x in ids)})
    checks["replay_identity"] = {
        "_why": "both arms must start from the same environment state",
        "n_boundaries": len(by), "n_mismatched": len(bad_state),
        "examples": bad_state[:10], "pass": not bad_state}

    # --- 4. no teacher forcing ------------------------------------------
    # The recorded continuation is compared against what the agent actually did.
    # Needs the original trajectories; skipped (not silently passed) without them.
    if trajectories:
        ext = Path(trajectories)
        leaks, compared = [], 0
        for bid, arms in by.items():
            b = bounds.get(bid)
            if b is None:
                continue
            cell, tid = b["trajectory_id"].split("::")
            p = ext / cell / "trajectories" / f"{tid}.json"
            if not p.exists():
                continue
            num = core.steps(json.loads(p.read_text())["events"])
            future = [num[i].get("code") or "" for i in sorted(num)
                      if i >= b["compression_before_step"]][:MAX_PRIMARY_ACTIONS]
            fut = {c.strip() for c in future if c.strip()}
            for rs in arms.values():
                for r in rs:
                    for s in r["steps"]:
                        compared += 1
                        if (s.get("action") or "").strip() in fut:
                            leaks.append({"boundary_id": bid,
                                          "rendering": r["rendering"],
                                          "step": s["index"]})
        checks["no_teacher_forcing"] = {
            "_why": "an executed action identical to the recorded future would "
                    "mean the harness leaked the continuation",
            "n_actions_compared": compared,
            "n_exact_matches_to_recorded_future": len(leaks),
            "_note": "an exact match is not automatically a leak -- the correct "
                     "next call is often unique -- but a HIGH rate would be. "
                     "Reported as a rate for judgement, not auto-failed.",
            "rate": (len(leaks) / compared) if compared else None,
            "examples": leaks[:10], "pass": None}
    else:
        checks["no_teacher_forcing"] = {
            "skipped": "pass --trajectories to enable", "pass": None}

    # --- 5. refetch flags agree with recomputation ----------------------
    bad_flag, checked = [], 0
    for bid, arms in by.items():
        h = hist.get(bid)
        if h is None:
            continue
        hx = set(h["exact"])
        for rs in arms.values():
            for r in rs:
                seen: set[str] = set()
                for s in r["steps"]:
                    sig = s.get("exact_signature")
                    if sig is None:
                        continue
                    checked += 1
                    want = sig in hx or sig in seen
                    seen.add(sig)
                    if bool(s.get("hit_any_prior_exact")) != want:
                        bad_flag.append({"boundary_id": bid, "step": s["index"],
                                         "rendering": r["rendering"]})
    checks["historical_membership"] = {
        "_why": "stored refetch flags must equal recomputation from the exported "
                "historical action sets",
        "n_steps_checked": checked, "n_disagreements": len(bad_flag),
        "examples": bad_flag[:10], "pass": not bad_flag}

    # --- 6. early termination comparable across arms --------------------
    term = {arm: Counter() for arm in ("PRE", "POST")}
    for r in rolls:
        if r["rendering"] in term:
            term[r["rendering"]][r.get("termination_reason") or "none"] += 1
    def frac(arm, key):
        tot = sum(term[arm].values())
        return (term[arm][key] / tot) if tot else 0.0
    gap = abs(frac("PRE", "task_completed") - frac("POST", "task_completed"))
    checks["early_termination"] = {
        "_why": "a large gap in early completion would make the horizons "
                "incomparable rather than merely different",
        "by_arm": {a: dict(c) for a, c in term.items()},
        "task_completed_frac": {a: frac(a, "task_completed") for a in term},
        "abs_gap": gap, "threshold": 0.15, "pass": gap <= 0.15}

    # --- 7. blocked-flag contract agreement -----------------------------
    bad_err = 0
    for r in rolls:
        for s in r["steps"]:
            if "is_error" in s and bool(s["is_error"]) != is_error(s.get("observation")):
                bad_err += 1
    checks["blocked_contract"] = {
        "_why": "stored is_error must equal AppWorld's own return contract",
        "n_disagreements": bad_err, "pass": bad_err == 0}

    hard = [k for k, v in checks.items() if v.get("pass") is False]
    report = {"collection": collection,
              "n_boundaries": len(bounds), "n_rollouts": len(rolls),
              "checks": checks, "failed": hard, "ok": not hard}
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--collection", default="traindev_rollouts_full_v1")
    ap.add_argument("--trajectories", default=None,
                    help="original <cell>/trajectories dir, enables the "
                         "teacher-forcing check")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rep = run(a.data, a.collection, a.trajectories)
    for name, c in rep["checks"].items():
        mark = {True: "PASS", False: "FAIL", None: "----"}[c.get("pass")]
        print(f"  [{mark}] {name}")
    print(f"n_boundaries={rep['n_boundaries']} n_rollouts={rep['n_rollouts']} "
          f"ok={rep['ok']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1))
        print(f"wrote {a.out}")
    raise SystemExit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
