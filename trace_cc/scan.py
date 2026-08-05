"""Full-cohort scan of the frozen collection into plot-ready tables.

Reads ``data/traindev_rollouts_full_v1/{rollouts,boundaries}.jsonl`` and writes
six CSVs plus a summary JSON. Nothing is resampled and the verifier is imported
unchanged, so re-running this reproduces the shipped tables byte for byte.

``delta = mean(POST) - mean(PRE)``. Positive delta means compression ADDED
burden. PRE is the uncompressed-context control for the same boundary, so the
agent's own instability is differenced out rather than assumed away.

    python -m trace_cc.scan --data data --out results/traindev_burden_scan
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import core, stats
from .verifier import (ERROR_RULES, HORIZONS, refined_error_class,
                       score_boundary_union, step_flags)


def load_arms(data_dir, collection="traindev_rollouts_full_v1"):
    """{boundary_id: {"PRE": [...], "POST": [...]}} plus the boundary index.

    Rollouts carrying a hard ``error`` are dropped: one boundary hit a parser
    stack overflow during collection and is kept in the archive rather than
    deleted, but it cannot be scored.
    """
    d = Path(data_dir) / collection
    bounds = {b["boundary_id"]: b for b in core.read_jsonl(d / "boundaries.jsonl")}
    by: dict[str, dict[str, list]] = {}
    n_dropped = 0
    for r in core.read_jsonl(d / "rollouts.jsonl"):
        if r.get("error"):
            n_dropped += 1
            continue
        by.setdefault(r["boundary_id"], {}).setdefault(r["rendering"], []).append(r)
    return bounds, by, n_dropped


def _curves(rows, group, ks):
    out = []
    for k in ks:
        for metric in ("blocked", "refetch", "union"):
            d = [r[f"delta_{metric}_k{k}"] for r in rows]
            p = [r[f"pre_{metric}_k{k}"] for r in rows]
            q = [r[f"post_{metric}_k{k}"] for r in rows]
            m, lo, hi = stats.boot_mean_ci(d)
            out.append({
                "group": group, "n_boundaries": len(rows), "k": k,
                "metric": metric,
                "mean_pre": sum(p) / len(p), "mean_post": sum(q) / len(q),
                "mean_delta": m, "ci_lo": lo, "ci_hi": hi,
                "median_delta": stats.median(d),
                "frac_delta_gt0": sum(1 for x in d if x > 0) / len(d),
                "frac_delta_lt0": sum(1 for x in d if x < 0) / len(d),
                "ci_excludes_zero": int(lo > 0 or hi < 0)})
    return out


def scan(data_dir="data", out_dir="results/traindev_burden_scan",
         collection="traindev_rollouts_full_v1", ks=None) -> dict:
    ks = ks or HORIZONS
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bounds, by, n_dropped = load_arms(data_dir, collection)

    wide, long_rows, steps, sub = [], [], [], Counter()
    for bid, arms in sorted(by.items()):
        b = bounds.get(bid)
        if b is None:
            continue
        pre, post = arms.get("PRE", []), arms.get("POST", [])
        if not pre or not post:
            continue
        row = {"boundary_id": bid, "trajectory_id": b["trajectory_id"],
               "task_id": b["task_id"], "cell": b["cell"], "split": b["split"],
               "difficulty": b["difficulty"], "seed": b["seed"],
               "outcome_label": b["outcome_label"],
               "boundary_type": b["boundary_type"],
               "pre_construction": b["pre_construction"],
               "compression_index": b["compression_index"],
               "n_boundaries_B": b["n_boundaries_B"],
               "compression_before_step": b["compression_before_step"],
               "n_prefix_steps": b["n_prefix_steps"],
               "n_historical_exact": b["n_historical_exact"],
               "n_pre_rollouts": len(pre), "n_post_rollouts": len(post)}
        for arm, rs in (("pre", pre), ("post", post)):
            row[f"{arm}_mean_valid_actions"] = sum(
                x["valid_primary_action_count"] for x in rs) / len(rs)
            row[f"{arm}_task_completed_frac"] = sum(
                1 for x in rs if x["termination_reason"] == "task_completed") / len(rs)

        for k in ks:
            s = score_boundary_union(pre, post, k)
            for arm in ("pre", "post"):
                for metric in ("blocked", "refetch", "union"):
                    row[f"{arm}_{metric}_k{k}"] = s[arm][f"mean_{metric}"]
            row[f"delta_blocked_k{k}"] = s["delta_blocked"]
            row[f"delta_refetch_k{k}"] = s["delta_refetch"]
            row[f"delta_union_k{k}"] = s["delta_union"]
            row[f"quality_k{k}"] = s["quality"]
            row[f"h_k{k}"] = max(s["delta_blocked"], 0.0) + max(s["delta_refetch"], 0.0)
            for metric in ("blocked", "refetch", "union"):
                long_rows.append({
                    "boundary_id": bid, "split": b["split"],
                    "difficulty": b["difficulty"], "seed": b["seed"],
                    "outcome_label": b["outcome_label"],
                    "boundary_type": b["boundary_type"],
                    "compression_index": b["compression_index"],
                    "k": k, "metric": metric,
                    "pre": s["pre"][f"mean_{metric}"],
                    "post": s["post"][f"mean_{metric}"],
                    "delta": s[f"delta_{metric}"]})
        wide.append(row)

        for arm, rs in (("PRE", pre), ("POST", post)):
            for x in rs:
                for st in x["steps"][:max(ks)]:
                    bl, rf = step_flags(st)
                    cls = refined_error_class(st)
                    if bl:
                        sub[(arm, cls)] += 1
                    steps.append({
                        "boundary_id": bid, "split": b["split"],
                        "difficulty": b["difficulty"], "seed": b["seed"],
                        "boundary_type": b["boundary_type"],
                        "outcome_label": b["outcome_label"],
                        "rendering": arm, "sample_index": x["sample_index"],
                        "step_index": st["index"],
                        "blocked": int(bl), "refetch": int(rf),
                        "union": int(bl or rf), "error_class": cls or "",
                        "hit_pre_boundary_history": int(bool(
                            st.get("hit_pre_boundary_history_exact"))),
                        "hit_current_rollout_prefix": int(bool(
                            st.get("hit_current_rollout_prefix_exact"))),
                        "exact_signature": st.get("exact_signature") or "",
                        "function_signature": st.get("function_signature") or "",
                        "termination_reason": x["termination_reason"],
                        "valid_primary_action_count": x["valid_primary_action_count"]})

    if not wide:
        raise SystemExit("no scorable boundaries found -- check --data")

    core.write_csv(out / "boundary_wide.csv", wide, list(wide[0].keys()))
    core.write_csv(out / "boundary_long.csv", long_rows,
                   ["boundary_id", "split", "difficulty", "seed", "outcome_label",
                    "boundary_type", "compression_index", "k", "metric",
                    "pre", "post", "delta"])
    core.write_csv(out / "step_level.csv", steps, list(steps[0].keys()))

    crows = _curves(wide, "all", ks)
    for key in ("boundary_type", "split", "difficulty", "outcome_label", "seed"):
        for val in sorted({r[key] for r in wide}):
            crows += _curves([r for r in wide if r[key] == val], f"{key}={val}", ks)
    for ci in sorted({r["compression_index"] for r in wide}):
        rs = [r for r in wide if r["compression_index"] == ci]
        if len(rs) >= 10:
            crows += _curves(rs, f"compression_index={ci}", ks)
    core.write_csv(out / "curves.csv", crows,
                   ["group", "n_boundaries", "k", "metric", "mean_pre", "mean_post",
                    "mean_delta", "ci_lo", "ci_hi", "median_delta", "frac_delta_gt0",
                    "frac_delta_lt0", "ci_excludes_zero"])

    # per-step marginal effect: what the k-th action adds on top of k-1
    mrows = []
    for group, rows in [("all", wide)] + [
            (f"boundary_type={v}", [r for r in wide if r["boundary_type"] == v])
            for v in sorted({r["boundary_type"] for r in wide})]:
        for k in ks:
            for metric in ("blocked", "refetch", "union"):
                cur = [r[f"delta_{metric}_k{k}"] for r in rows]
                prv = ([r[f"delta_{metric}_k{k - 1}"] for r in rows] if k > 1
                       else [0.0] * len(rows))
                m, lo, hi = stats.boot_mean_ci([a - b for a, b in zip(cur, prv)])
                mrows.append({"group": group, "n_boundaries": len(rows),
                              "step": k, "metric": metric, "mean_marginal": m,
                              "ci_lo": lo, "ci_hi": hi,
                              "ci_excludes_zero": int(lo > 0 or hi < 0)})
    core.write_csv(out / "marginal.csv", mrows,
                   ["group", "n_boundaries", "step", "metric", "mean_marginal",
                    "ci_lo", "ci_hi", "ci_excludes_zero"])

    erows = []
    for c in sorted({c for _, c in sub}):
        pre_n, post_n = sub[("PRE", c)], sub[("POST", c)]
        erows.append({"error_class": c, "pre_count": pre_n, "post_count": post_n,
                      "post_minus_pre": post_n - pre_n,
                      "ratio_post_over_pre": (post_n / pre_n) if pre_n else None})
    erows.sort(key=lambda r: -r["post_count"])
    core.write_csv(out / "error_subtypes.csv", erows,
                   ["error_class", "pre_count", "post_count", "post_minus_pre",
                    "ratio_post_over_pre"])

    src = Path(data_dir) / collection
    allc = {(r["group"], r["k"], r["metric"]): r for r in crows}
    summary = {
        "_note": "Full-cohort scan of the frozen blocked-or-refetch burden. No new "
                 "sampling and no change to the verifier; tables are plot-ready.",
        "source": {"rollouts": str(src / "rollouts.jsonl"),
                   "boundaries": str(src / "boundaries.jsonl"),
                   "boundaries_sha256": core.sha_file(src / "boundaries.jsonl")},
        "error_contract": ERROR_RULES,
        "n_boundaries": len(wide), "n_steps": len(steps),
        "n_rollouts": sum(r["n_pre_rollouts"] + r["n_post_rollouts"] for r in wide),
        "n_rollouts_dropped_hard_error": n_dropped,
        "by_boundary_type": dict(Counter(r["boundary_type"] for r in wide)),
        "by_split": dict(Counter(r["split"] for r in wide)),
        "by_outcome": dict(Counter(r["outcome_label"] for r in wide)),
        "headline_all": {
            f"k{k}": {m: {"mean_delta": allc[("all", k, m)]["mean_delta"],
                          "ci": [allc[("all", k, m)]["ci_lo"],
                                 allc[("all", k, m)]["ci_hi"]],
                          "ci_excludes_zero": bool(
                              allc[("all", k, m)]["ci_excludes_zero"])}
                      for m in ("blocked", "refetch", "union")} for k in ks},
        "error_totals": {"PRE": sum(r["pre_count"] for r in erows),
                         "POST": sum(r["post_count"] for r in erows)},
        "files": ["boundary_wide.csv", "boundary_long.csv", "step_level.csv",
                  "curves.csv", "marginal.csv", "error_subtypes.csv"],
    }
    (out / "scan_summary.json").write_text(json.dumps(summary, indent=1))

    print(f"boundaries={len(wide)} steps={len(steps)} -> {out}")
    for k in ks:
        u, e, f = (allc[("all", k, m)] for m in ("union", "blocked", "refetch"))
        star = lambda r: "*" if r["ci_excludes_zero"] else " "  # noqa: E731
        print(f"  k={k}  dU={u['mean_delta']:+.3f}"
              f"[{u['ci_lo']:+.3f},{u['ci_hi']:+.3f}]{star(u)}  "
              f"dE={e['mean_delta']:+.3f}[{e['ci_lo']:+.3f},{e['ci_hi']:+.3f}]{star(e)}  "
              f"dR={f['mean_delta']:+.3f}[{f['ci_lo']:+.3f},{f['ci_hi']:+.3f}]{star(f)}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/traindev_burden_scan")
    ap.add_argument("--collection", default="traindev_rollouts_full_v1")
    scan(**{"data_dir": (a := ap.parse_args()).data, "out_dir": a.out,
            "collection": a.collection})


if __name__ == "__main__":
    main()
