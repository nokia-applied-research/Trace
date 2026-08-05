"""The execution-regression burden verifier.

Premise: the agent is itself unstable, so POST merely *behaving differently*
from PRE is not evidence that a compaction is bad. Only DIRECTIONAL regressions
count, and only two of them:

  1. blocked actions POST has and PRE does not,
  2. refetch/replay actions POST has and PRE does not.

Sequence distance and PRE/POST action agreement are deliberately unused: POST
should differ from PRE, so divergence measures instability rather than harm.

Per boundary b and horizon k::

    dE_b(k) = mean E(POST, k) - mean E(PRE, k)
    dR_b(k) = mean R(POST, k) - mean R(PRE, k)
    h_b(k)  = max(dE_b(k), 0) + max(dR_b(k), 0)

The two clipped terms are separate so that an improvement in one channel never
cancels a regression in the other. Per trajectory, B_k = sum_b h_b(k), with N_k
(count of harmed boundaries), M_k (worst boundary) and mean_B_k as auxiliaries.

These definitions are frozen: the scores in ``data/`` were produced by this exact
arithmetic.
"""
from __future__ import annotations

import re

from . import core

HORIZONS = [1, 2, 3, 4, 5]
MAX_PRIMARY_ACTIONS = 5
BOOTSTRAP_SEED = 20260803

# ----------------------------------------------------------------------
# Blocked-action contract.
#
# This is AppWorld's OWN structured return contract, not a heuristic over free
# text and not an LLM judge. ``AppWorld.execute`` returns a message starting
# with exactly "Execution failed. Traceback:\n" for every failed execution --
# unsafe syntax guard, syntax error, timeout and runtime exception alike -- and
# HTTP API failures are folded into that traceback because the stack trace is
# built with add_http_exception_message=True. Empty code returns exactly
# "No code available to execute.". Success returns captured stdout, or
# "Execution successful." when stdout is empty.
# ----------------------------------------------------------------------
ERROR_PREFIX = "Execution failed. Traceback:"
NO_CODE = "No code available to execute."

ERROR_RULES = {
    "contract": "an action is blocked iff its real AppWorld observation starts "
                f"with {ERROR_PREFIX!r} or equals {NO_CODE!r}",
    "source": "appworld/environment.py::AppWorld.execute (v0.1.3.post1, lines 466-551)",
    "covers": ["unsafe syntax guard", "python syntax error", "execution timeout",
               "python runtime exception",
               "HTTP API failure folded into the traceback via "
               "add_http_exception_message=True",
               "harness max-executions exception"],
    "not_used": ["LLM judgement",
                 "keyword search for the word 'error' in stdout",
                 "any semantic reading of the observation body"],
    "subtype_rule": "subtypes are DIAGNOSTIC only and never enter a score",
    "truncation_note": "observations are stored truncated at 4000 chars, which "
                       "cannot affect detection because the contract prefix is "
                       "at the start of the observation",
}


def is_error(observation: str | None) -> bool:
    """Whether one observation is a blocked action, per the frozen contract."""
    o = observation or ""
    return o.startswith(ERROR_PREFIX) or o.strip() == NO_CODE


def error_subtype(observation: str | None) -> str | None:
    """Coarse label for a blocked action. Diagnostic only, never scored."""
    o = observation or ""
    if not is_error(o):
        return None
    if o.strip() == NO_CODE:
        return "no_code"
    m = re.search(r"Response status code is (\d+)", o)
    if m:
        return f"api_http_{m.group(1)}"
    if "Syntax error in line:" in o or "SyntaxError" in o:
        return "syntax_error"
    if "Execution timed out" in o:
        return "timeout"
    if "Maximum number of executions" in o:
        return "harness_max_executions"
    lines = o.splitlines()
    m2 = re.search(r"^(\w*Error|Exception)\b", lines[-1] if lines else "")
    return "python_" + (m2.group(1) if m2 else "other")


def error_origin(observation: str | None) -> str:
    """Finer blocked-action origin, used by the diagnostic breakdowns.

    Distinguishes the cases the population statistics turned on: a 401 caused by
    an omitted ``access_token`` argument is a different failure from a 401 caused
    by a genuinely stale token, and conflating them produced a policy rule that
    made things worse.
    """
    o = observation or ""
    if not is_error(o):
        return "ok"
    if o.strip() == NO_CODE:
        return "no_code"
    m = re.search(r"Response status code is (\d+)", o)
    if m:
        code = m.group(1)
        if code == "401":
            if re.search(r"access_token", o) and re.search(
                    r"[Ff]ield required|missing|not provided", o):
                return "http_401_missing_token_param"
            return "http_401_other"
        if code == "422":
            return "http_422_validation"
        return f"http_{code}"
    if "NameError" in o:
        return "python_NameError"
    if "Syntax error in line:" in o or "SyntaxError" in o:
        return "syntax_error"
    if "Execution timed out" in o:
        return "timeout"
    lines = o.splitlines()
    m2 = re.search(r"^(\w*Error|Exception)\b", lines[-1] if lines else "")
    return "python_" + (m2.group(1) if m2 else "other")


_JWT = re.compile(r"eyJ[A-Za-z0-9_\-]+\.eyJ[A-Za-z0-9_\-]+\.")


def refined_error_class(step) -> str | None:
    """Finer label for a blocked step. PRESENTATION ONLY, never scored.

    Splits the single ``api_http_401`` label into the three situations that
    produce it. The coarse label made an omitted ``access_token`` argument
    indistinguishable from a wrong token value, which led the round-1 policy
    proposer to the opposite of the right fix: it wrote rules about refreshing
    stale tokens when 68% of 401s were simply a missing parameter.
    """
    st = step.get("error_subtype")
    if st != "api_http_401":
        return st
    a = step.get("action") or ""
    if "access_token" not in a:
        return "api_http_401_missing_access_token_param"
    if _JWT.search(a):
        return "api_http_401_bad_token_value"
    return "api_http_401_bad_token_variable"


# ----------------------------------------------------------------------
# rollout-level counts
# ----------------------------------------------------------------------
def counts(rollout, hist, k, field="exact_signature") -> tuple[int, int]:
    """(E, R) over the first k executed actions of one rollout.

    E counts real AppWorld blocked actions. R counts actions whose signature is
    in ``hist`` union the signatures already seen earlier in this same rollout,
    so intra-rollout loops count as refetches too.
    """
    e = r = 0
    seen: set[str] = set()
    for s in rollout["steps"][:k]:
        if is_error(s.get("observation")):
            e += 1
        sig = s.get(field)
        if sig is not None:
            if sig in hist or sig in seen:
                r += 1
            seen.add(sig)
    return e, r


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def score_boundary(pre, post, hist_exact, hist_func, horizons=None) -> dict:
    """Directional burden for one boundary from its PRE and POST rollouts.

    ``pre``/``post`` are lists of rollout records for the same boundary. Returns
    delta_error, delta_refetch and the clipped burden h for every horizon and
    both signature families.
    """
    horizons = horizons or HORIZONS
    rec: dict = {"n_pre": len(pre), "n_post": len(post)}
    for fam, field, hist in (("exact", "exact_signature", hist_exact),
                             ("function", "function_signature", hist_func)):
        for k in horizons:
            pe = [counts(r, hist, k, field) for r in pre]
            qe = [counts(r, hist, k, field) for r in post]
            dE = _mean([x[0] for x in qe]) - _mean([x[0] for x in pe])
            dR = _mean([x[1] for x in qe]) - _mean([x[1] for x in pe])
            p = f"{fam}_k{k}"
            rec[f"pre_error_{p}"] = [x[0] for x in pe]
            rec[f"post_error_{p}"] = [x[0] for x in qe]
            rec[f"pre_refetch_{p}"] = [x[1] for x in pe]
            rec[f"post_refetch_{p}"] = [x[1] for x in qe]
            rec[f"delta_error_{p}"] = dE
            rec[f"delta_refetch_{p}"] = dR
            rec[f"h_{p}"] = max(dE, 0.0) + max(dR, 0.0)
            rec[f"h_error_part_{p}"] = max(dE, 0.0)
            rec[f"h_refetch_part_{p}"] = max(dR, 0.0)
    return rec


def aggregate_trajectory(rows, horizons=None) -> dict:
    """B_k (primary) plus N_k, M_k, mean_B_k for one trajectory's boundaries."""
    horizons = horizons or HORIZONS
    rec = {"n_boundaries": len(rows)}
    for fam in ("exact", "function"):
        for k in horizons:
            p = f"{fam}_k{k}"
            hs = [r[f"h_{p}"] for r in rows]
            rec[f"B_{p}"] = sum(hs)                      # PRIMARY
            rec[f"N_{p}"] = sum(1 for x in hs if x > 0)
            rec[f"M_{p}"] = max(hs) if hs else 0.0
            rec[f"meanB_{p}"] = (sum(hs) / len(hs)) if hs else 0.0
            rec[f"B_error_part_{p}"] = sum(r[f"h_error_part_{p}"] for r in rows)
            rec[f"B_refetch_part_{p}"] = sum(r[f"h_refetch_part_{p}"] for r in rows)
    return rec


def step_flags_live(step, hist, seen, field="exact_signature") -> tuple[bool, bool]:
    """(blocked, refetch) for a single step, mutating ``seen``.

    Recomputes from the raw observation and the historical signature set, so it
    needs ``hist`` from ``data/historical_action_sets.jsonl``. ``counts`` is the
    definition of record.
    """
    blocked = is_error(step.get("observation"))
    sig = step.get(field)
    refetch = False
    if sig is not None:
        refetch = sig in hist or sig in seen
        seen.add(sig)
    return blocked, refetch


# ----------------------------------------------------------------------
# Union burden G / quality Q -- the second, coarser formulation.
#
# The two-channel h above keeps blocked and refetch separate and clips each. The
# union burden instead asks how many of the first k actions were WASTED for
# either reason, so one step that is both blocked and a refetch counts once. It
# is the objective the prompt-optimisation loop scored against, because "wasted
# steps" is what a compression policy can actually reduce, whereas h can be
# lowered by trading an error for a refetch.
#
# Both live here on purpose: mixing them up silently changes what a number
# means. Frozen data records both -- execution_regression_burden_v1 uses h,
# traindev_burden_scan_v1 and verifier_prompt_optimization_v1 use G/Q.
# ----------------------------------------------------------------------
K_FIXED = 5


def step_flags(step) -> tuple[bool, bool]:
    """(blocked, refetch) for one recorded rollout step, from stored flags.

    Uses the ``is_error`` and ``hit_any_prior_exact`` fields the collector wrote
    at rollout time, falling back to the observation contract if absent. This is
    what makes the scan runnable without the original trajectory files.
    """
    blocked = bool(step.get("is_error"))
    if "is_error" not in step:
        blocked = is_error(step.get("observation"))
    refetch = bool(step.get("hit_any_prior_exact"))
    return blocked, refetch


def burden(rollout, k: int = K_FIXED) -> dict:
    """G(X) and its decomposition over the first k actions of one rollout."""
    nb = nr = nu = 0
    for s in rollout["steps"][:k]:
        b, r = step_flags(s)
        nb += b
        nr += r
        nu += (b or r)                       # union: one step counts once
    return {"blocked": nb, "refetch": nr, "union": nu,
            "n_actions": min(len(rollout["steps"]), k)}


def score_boundary_union(pre_rolls, post_rolls, k: int = K_FIXED) -> dict:
    """Q_b and its decomposition from one boundary's PRE and POST rollouts.

    ``quality = -delta_union``: higher is better, so a compression policy that
    wastes fewer steps than the uncompressed context scores positive.
    """
    def agg(rs):
        bs = [burden(r, k) for r in rs]
        n = max(len(bs), 1)
        return {f"mean_{f}": sum(b[f] for b in bs) / n
                for f in ("blocked", "refetch", "union")} | {
                    "n_rollouts": len(bs),
                    "mean_n_actions": sum(b["n_actions"] for b in bs) / n}

    p, q = agg(pre_rolls), agg(post_rolls)
    return {"mean_pre_union_burden": p["mean_union"],
            "mean_post_union_burden": q["mean_union"],
            "delta_blocked": q["mean_blocked"] - p["mean_blocked"],
            "delta_refetch": q["mean_refetch"] - p["mean_refetch"],
            "delta_union": q["mean_union"] - p["mean_union"],
            "quality": -(q["mean_union"] - p["mean_union"]),
            "pre": p, "post": q}


def hist_for_boundary(events, compression_before_step: int):
    """Historical signature sets for a boundary of a recorded trajectory."""
    num = core.steps(events)
    prefix = [num[i] for i in sorted(num) if i < compression_before_step]
    return core.historical_sets(prefix)
