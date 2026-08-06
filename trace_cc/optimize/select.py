"""Evidence selection and candidate selection. Pure Python, frozen data only.

``stratified_select`` picks the boundaries to learn from. Taking the worst
boundaries by score alone skews the failure mix -- in one run to 60%
``api_http_401`` against 26% in the population -- and the skew ends up in the
policy, so slots are allocated across blocked causes by population frequency
instead. It reads no outcome label, no manual causal label and no task category.

``dev_selection`` ranks candidates on held-out boundaries by mean paired quality
improvement over the baseline. It is a cheap screen, not the promotion gate: it
scores summaries one boundary at a time against a frozen PRE control, so it cannot
see what a policy costs over a whole trajectory, where its own summaries are the
input to its next compaction.

``dev_selection_e2e`` is the promotion gate. It runs the dev split end to end twice
per arm and scores ``pass^2``: a task counts only if it passes in BOTH runs. A
candidate that does not beat the baseline is not promoted, and a leader whose
bootstrap CI crosses zero is reported as unproven.
"""
from __future__ import annotations

from collections import Counter

from .. import stats
from ..verifier import K_FIXED, refined_error_class, score_boundary_union


def population_cause_rates(rollouts, k=K_FIXED):
    """(rates, counts, n_blocked_steps) over baseline POST rollouts.

    Used to allocate stratified evidence slots, and recorded in the selection
    manifest for audit. It is INTERNAL to the loop: these rates are deliberately
    never shown to the proposer, which sees only better/worse labels
    (``loop.build_proposer_prompt``).
    """
    c = Counter()
    for r in rollouts:
        if r.get("error") or r.get("rendering") != "POST":
            continue
        for s in r["steps"][:k]:
            if s.get("is_error"):
                c[refined_error_class(s)] += 1
    n = sum(c.values())
    if not n:
        return {}, {}, 0
    return ({k_: v / n for k_, v in c.most_common()},
            dict(c.most_common()), n)


def largest_remainder(rates, slots) -> dict:
    """Integer slots proportional to ``rates``, by the largest-remainder method."""
    raw = {k: v * slots for k, v in rates.items()}
    base = {k: int(v) for k, v in raw.items()}
    left = slots - sum(base.values())
    for k, _ in sorted(raw.items(), key=lambda kv: -(kv[1] - int(kv[1])))[:left]:
        base[k] += 1
    return {k: v for k, v in base.items() if v > 0}


def rank_boundaries(boundaries, pre_index, post_index, *, split="train",
                    covered=None, k=K_FIXED):
    """(rows, exclusions) -- every eligible boundary scored and ranked by quality.

    ``quality = -delta_union``, so ascending order puts the worst boundaries
    (those compression hurts most) first.
    """
    rows, excl = [], []
    for b in boundaries:
        bid = b["boundary_id"]
        if split and b.get("split") != split:
            continue
        if covered is not None and not covered.get(bid, {}).get("covered"):
            excl.append({"boundary_id": bid, "reason": "boundary_not_fully_covered"})
            continue
        p, q = pre_index.get(bid, []), post_index.get(bid, [])
        if not p or not q:
            excl.append({"boundary_id": bid, "reason": "missing_pre_or_post_rollouts"})
            continue
        s = score_boundary_union(p, q, k)
        causes = Counter()
        for r in q:
            for st in r["steps"][:k]:
                if st.get("is_error"):
                    causes[refined_error_class(st)] += 1
        rows.append({"boundary_id": bid, "trajectory_id": b["trajectory_id"],
                     "split": b.get("split"), "boundary_type": b["boundary_type"],
                     "compression_index": b["compression_index"],
                     "compression_before_step": b["compression_before_step"],
                     "n_samples_per_rendering": b.get("n_samples_per_rendering"),
                     "post_blocked_causes": dict(causes),
                     "dominant_blocked_cause":
                         causes.most_common(1)[0][0] if causes else None,
                     **{f: s[f] for f in ("mean_pre_union_burden",
                                          "mean_post_union_burden", "delta_blocked",
                                          "delta_refetch", "delta_union", "quality")}})
    rows.sort(key=lambda r: (r["quality"], r["trajectory_id"], r["compression_index"]))
    return rows, excl


def stratified_select(rows, rates, n_select=12) -> dict:
    """Pick ``n_select`` boundaries whose failure mix resembles the population.

    Half the slots go to blocked-driven boundaries, allocated across refined
    blocked causes in proportion to population frequency; half to
    refetch-dominant boundaries. Within every cell the lowest-quality boundary
    wins, at most one per trajectory so a single task cannot dominate.
    """
    alloc = largest_remainder(rates, n_select // 2)
    refetch_pool = [r for r in rows if r["delta_refetch"] > 0
                    and r["delta_refetch"] >= r["delta_blocked"]]
    blocked_pool = [r for r in rows if r["delta_blocked"] > 0]

    chosen, seen, log = [], set(), []
    for cause, want in sorted(alloc.items(), key=lambda kv: -kv[1]):
        got = 0
        for r in blocked_pool:
            if got >= want:
                break
            if r["trajectory_id"] in seen or r["dominant_blocked_cause"] != cause:
                continue
            seen.add(r["trajectory_id"])
            chosen.append({**r, "stratum": f"blocked:{cause}"})
            got += 1
        log.append({"stratum": f"blocked:{cause}", "slots": want, "filled": got})

    for r in refetch_pool:
        if len(chosen) >= n_select:
            break
        if r["trajectory_id"] in seen:
            continue
        seen.add(r["trajectory_id"])
        chosen.append({**r, "stratum": "refetch_dominant"})
    log.append({"stratum": "refetch_dominant",
                "slots": n_select - sum(x["filled"] for x in log),
                "filled": sum(1 for c in chosen
                              if c["stratum"] == "refetch_dominant")})

    for r in rows:                                  # top up if a stratum ran short
        if len(chosen) >= n_select:
            break
        if r["trajectory_id"] in seen:
            continue
        seen.add(r["trajectory_id"])
        chosen.append({**r, "stratum": "topup_worst_quality"})

    return {"_note": "frozen at selection time; never replaced on later results.",
            "selection_rule":
                "stratified: half the slots across refined blocked causes in "
                "proportion to population frequency, half for refetch-dominant "
                "boundaries; worst quality within each cell, at most one boundary "
                "per trajectory. No outcome label, no manual causal label, no task "
                "category.",
            "population_cause_rates": rates,
            "slot_allocation": log,
            "n_eligible": len(rows), "n_selected": len(chosen),
            "boundaries": chosen}


#: Runs per arm in the end-to-end gate. Two is the minimum that separates a policy
#: that passes a task from one that happens to pass it: at one run per arm a
#: candidate can lead on tasks it only holds half the time.
E2E_RUNS = 2


def dev_selection_e2e(runs, *, n_runs=E2E_RUNS) -> dict:
    """Promotion gate: pass^2 on the dev split, run end to end per arm.

    ``runs`` is one record per (arm, run_index, task) with ``arm``, ``run_index``
    and ``passed``, plus ``task_id``. The arm named ``baseline`` is the control.

    A task counts as passed for an arm only if it passed in EVERY one of the
    ``n_runs`` runs -- pass^k, not pass@k. Compression failures are often
    intermittent: a summary that drops an id makes the agent refetch it and it may
    still recover, so the same policy passes a task in one run and fails it in the
    next. Rewarding the union of runs would promote exactly that policy; requiring
    the intersection asks for the task to be passed reliably.

    Scored paired on the tasks all arms share, so an arm cannot lead by having been
    run on an easier subset. Since the paired differences live in {-1, 0, +1}, the
    exact sign test on them is McNemar's exact test.
    """
    by: dict[str, dict[str, dict[int, bool]]] = {}
    for r in runs:
        (by.setdefault(r["arm"], {})
           .setdefault(r["task_id"], {})[int(r["run_index"])]) = bool(r["passed"])
    if "baseline" not in by:
        raise ValueError("no 'baseline' arm in dev e2e runs")

    # A task missing a run would silently score as a pass^k failure, which reads as
    # a regression rather than as missing data.
    solid: dict[str, dict[str, bool]] = {}
    flaky: dict[str, int] = {}
    per_run_rate: dict[str, float] = {}
    for arm, tasks in by.items():
        for tid, got in tasks.items():
            if len(got) != n_runs:
                raise ValueError(
                    f"arm {arm!r} task {tid!r} has {len(got)} runs, expected "
                    f"{n_runs} (run_index {sorted(got)})")
        solid[arm] = {tid: all(got.values()) for tid, got in tasks.items()}
        flaky[arm] = sum(1 for got in tasks.values()
                         if any(got.values()) and not all(got.values()))
        n_obs = sum(len(got) for got in tasks.values())
        per_run_rate[arm] = (sum(sum(got.values()) for got in tasks.values())
                             / n_obs) if n_obs else 0.0

    base = solid["baseline"]
    res = {}
    for a in sorted(k for k in solid if k != "baseline"):
        cand = solid[a]
        shared = sorted(tid for tid in base if tid in cand)
        if not shared:
            continue
        diffs = [int(cand[t]) - int(base[t]) for t in shared]
        res[a] = {
            "n_tasks": len(shared),
            "pass_pow_k": sum(cand[t] for t in shared) / len(shared),
            "baseline_pass_pow_k": sum(base[t] for t in shared) / len(shared),
            "mean_paired_improvement": sum(diffs) / len(diffs),
            "bootstrap_ci95_mean": stats.paired_boot_ci(diffs),
            "mcnemar_exact": stats.exact_sign_test(diffs),
            "gained": sum(1 for d in diffs if d > 0),
            "unchanged": sum(1 for d in diffs if d == 0),
            "lost": sum(1 for d in diffs if d < 0),
            "mean_per_run_pass_rate": per_run_rate[a],
            "n_flaky_tasks": flaky[a],
        }

    ranked = sorted(res, key=lambda a: (-res[a]["mean_paired_improvement"],
                                        res[a]["lost"], a))
    best = ranked[0] if ranked else None
    improved = best is not None and res[best]["mean_paired_improvement"] > 0
    ci_clears_zero = bool(improved and res[best]["bootstrap_ci95_mean"][0] > 0)

    return {
        "_note": f"promotion metric is pass^{n_runs} on the held-out dev split, run "
                 "end to end: a task counts only if it passes in every run. Paired "
                 "over the tasks all arms share.",
        "primary_metric": f"pass^{n_runs}",
        "n_runs_per_arm": n_runs,
        "baseline_pass_pow_k": sum(base.values()) / len(base) if base else 0.0,
        "baseline_mean_per_run_pass_rate": per_run_rate["baseline"],
        "baseline_n_flaky_tasks": flaky["baseline"],
        "per_template": res, "ranked": ranked,
        "winner": best if improved else None,
        "winner_ci_excludes_zero": ci_clears_zero,
        "verdict": (
            f"NO VERIFIABLE IMPROVEMENT: no candidate passes more dev tasks than "
            f"the baseline in all {n_runs} runs. The least-bad candidate is NOT "
            "promoted."
            if not improved else
            f"{best} has the highest pass^{n_runs}, and its bootstrap CI excludes "
            "zero." if ci_clears_zero else
            f"{best} has the highest pass^{n_runs}, but its bootstrap CI CROSSES "
            "ZERO. Treat as unproven: do not promote on a sub-metric."),
    }


def dev_selection(scores) -> dict:
    """Screen candidates on held-out boundaries; refuse to rank a non-winner first.

    A cheap pre-filter for ``dev_selection_e2e``, which is the promotion gate: this
    scores each boundary against a frozen PRE control independently, so it never
    sees a policy consume its own earlier summary.

    ``scores`` is one record per (arm, boundary) with ``arm``, ``boundary_id``,
    ``quality``, ``mean_post_union_burden``, ``delta_blocked``,
    ``delta_refetch`` and ``summary_tokens``. The arm named ``baseline`` is the
    control.

    Primary metric: mean paired quality improvement over the baseline on the same
    boundaries. No AUROC, no trajectory outcome. Ties break on median, then the
    number of improved boundaries, then arm name.
    """
    by: dict[str, dict] = {}
    for r in scores:
        by.setdefault(r["arm"], {})[r["boundary_id"]] = r
    if "baseline" not in by:
        raise ValueError("no 'baseline' arm in dev scores")
    base = by["baseline"]

    res = {}
    for a in sorted(a for a in by if a != "baseline"):
        cand = by[a]
        shared = [bid for bid in base if bid in cand]
        if not shared:
            continue
        diffs = [cand[bid]["quality"] - base[bid]["quality"] for bid in shared]
        res[a] = {
            "n_boundaries": len(diffs),
            "mean_paired_improvement": sum(diffs) / len(diffs),
            "median_paired_improvement": stats.median(diffs),
            "bootstrap_ci95_mean": stats.paired_boot_ci(diffs),
            "higher": sum(1 for d in diffs if d > 0),
            "equal": sum(1 for d in diffs if d == 0),
            "lower": sum(1 for d in diffs if d < 0),
            "baseline_post_union_burden":
                sum(base[b]["mean_post_union_burden"] for b in shared) / len(shared),
            "candidate_post_union_burden":
                sum(cand[b]["mean_post_union_burden"] for b in shared) / len(shared),
            "mean_delta_blocked":
                sum(cand[b]["delta_blocked"] for b in shared) / len(shared),
            "mean_delta_refetch":
                sum(cand[b]["delta_refetch"] for b in shared) / len(shared),
            "mean_summary_tokens":
                sum(cand[b].get("summary_tokens", 0) for b in shared) / len(shared),
        }

    ranked = sorted(res, key=lambda a: (-res[a]["mean_paired_improvement"],
                                        -res[a]["median_paired_improvement"],
                                        -res[a]["higher"], a))
    best = ranked[0] if ranked else None
    improved = best is not None and res[best]["mean_paired_improvement"] > 0
    ci_clears_zero = bool(improved and res[best]["bootstrap_ci95_mean"][0] > 0)

    return {
        "_note": "boundary-level screen: mean paired quality improvement over the "
                 "held-out dev boundaries. No AUROC. Promotion is decided by "
                 "dev_selection_e2e, not here.",
        "primary_metric": "mean_paired_improvement",
        "baseline_mean_quality":
            sum(base[b]["quality"] for b in base) / len(base),
        "baseline_mean_summary_tokens":
            sum(base[b].get("summary_tokens", 0) for b in base) / len(base),
        "per_template": res, "ranked": ranked,
        "winner": best if improved else None,
        "winner_ci_excludes_zero": ci_clears_zero,
        "verdict": (
            "NO CANDIDATE CLEARS THE SCREEN: every candidate has mean paired "
            "improvement <= 0. Do not send the least-bad one to the e2e gate."
            if not improved else
            f"{best} leads the screen, and its bootstrap CI excludes zero. "
            f"Promotion still requires pass^{E2E_RUNS} on the e2e gate."
            if ci_clears_zero else
            f"{best} leads the screen, but its bootstrap CI CROSSES ZERO. Treat as "
            "unproven; the e2e gate decides."),
    }
