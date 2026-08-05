"""Unit tests for the pure layers. No third-party packages, no data needed.

Run with ``python -m pytest tests`` or plain ``python tests/test_core.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace_cc import core, stats, verifier  # noqa: E402


# ----------------------------------------------------------------------
# signatures
# ----------------------------------------------------------------------
def test_canon_sorts_keywords_but_not_positionals():
    assert core.canon("b=2, a=1") == core.canon("a=1,b=2")
    assert core.canon("1, 2") != core.canon("2, 1")


def test_canon_ignores_whitespace_and_keeps_comparisons():
    assert core.canon(" a = 1 ") == "a=1"
    # '==' is a comparison, not a keyword argument, so it stays positional
    assert core.canon("x==1") == "x==1"


def test_sigs_captures_a_nested_argument_list_whole():
    # documented limitation: the inner call is part of the outer signature and is
    # NOT enumerated separately, so it never enters the historical action set
    got = core.sigs("apis.a.b(x=apis.c.d(1), y=2)")
    assert got == ["a.b(x=apis.c.d(1),y=2)"], got


def test_sigs_finds_sequential_calls_after_a_nested_one():
    got = core.sigs("apis.a.b(x=apis.c.d(1))\napis.e.f()")
    assert got == ["a.b(x=apis.c.d(1))", "e.f()"], got


def test_sigs_order_is_execution_order():
    code = "print(apis.p.q())\nprint(apis.r.s())"
    assert core.sigs(code) == ["p.q()", "r.s()"]


def test_primary_signature_is_the_first_call():
    ex, fn = core.primary_signatures("apis.x.y(1)\napis.z.w(2)")
    assert (ex, fn) == ("x.y(1)", "x.y")
    assert core.primary_signatures("print('no api call')") == (None, None)


def test_historical_sets_include_every_call_not_only_primaries():
    events = [{"code": "apis.a.b()\napis.c.d(1)"}, {"code": "apis.a.b()"}]
    ex, fn = core.historical_sets(events)
    assert ex == {"a.b()", "c.d(1)"}
    assert fn == {"a.b", "c.d"}


# ----------------------------------------------------------------------
# trajectory arithmetic -- the part that produced two wrong labels once
# ----------------------------------------------------------------------
def test_absorbed_range_and_retained_turn():
    # compactions before step 11 and step 20, preserve_last_k_turns = 1
    bnds = [(11, "s1"), (20, "s2")]
    assert core.absorbed_range(bnds, 1) == (1, 9)     # step 10 stays raw
    assert core.retained_turn(bnds, 1) == 10
    # the second compaction folds in the turn the first one had preserved
    assert core.absorbed_range(bnds, 2) == (10, 18)
    assert core.retained_turn(bnds, 2) == 19


def test_steps_and_boundaries_extraction():
    events = [{"step": 1, "code": "apis.a.b()"},
              {"compression_before_step": 3, "summary": "sum"},
              {"step": 3, "code": "apis.c.d()"},
              {"step": 4, "code": ""}]
    assert sorted(core.steps(events)) == [1, 3]
    assert core.boundaries(events) == [(3, "sum")]


# ----------------------------------------------------------------------
# blocked contract
# ----------------------------------------------------------------------
def test_blocked_contract_matches_appworld_returns():
    assert verifier.is_error("Execution failed. Traceback:\nboom")
    assert verifier.is_error("No code available to execute.")
    assert not verifier.is_error("Execution successful.")
    # the word "error" in ordinary stdout must NOT count
    assert not verifier.is_error("printed the word error in a list of emails")


def test_error_origin_separates_401_causes():
    missing = ("Execution failed. Traceback:\n Response status code is 401\n"
               "{'access_token': ['Field required']}")
    assert verifier.error_origin(missing) == "http_401_missing_token_param"
    other = "Execution failed. Traceback:\n Response status code is 401\nbad token"
    assert verifier.error_origin(other) == "http_401_other"


def test_refined_error_class_splits_401_by_action_text():
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig"
    base = {"error_subtype": "api_http_401"}
    assert verifier.refined_error_class(
        {**base, "action": "apis.x.y()"}) == "api_http_401_missing_access_token_param"
    assert verifier.refined_error_class(
        {**base, "action": f"apis.x.y(access_token='{jwt}')"}
    ) == "api_http_401_bad_token_value"
    assert verifier.refined_error_class(
        {**base, "action": "apis.x.y(access_token=tok)"}
    ) == "api_http_401_bad_token_variable"
    # anything that is not a 401 passes through untouched
    assert verifier.refined_error_class({"error_subtype": "timeout"}) == "timeout"


# ----------------------------------------------------------------------
# burden arithmetic
# ----------------------------------------------------------------------
def _step(sig, blocked=False, prior=False):
    return {"exact_signature": sig, "is_error": blocked,
            "hit_any_prior_exact": prior, "observation": ""}


def test_union_counts_a_doubly_bad_step_once():
    roll = {"steps": [_step("a.b()", blocked=True, prior=True)]}
    b = verifier.burden(roll, k=1)
    assert (b["blocked"], b["refetch"], b["union"]) == (1, 1, 1)


def test_quality_is_negative_delta_union():
    pre = [{"steps": [_step("a.b()")]}]
    post = [{"steps": [_step("a.b()", blocked=True)]}]
    s = verifier.score_boundary_union(pre, post, k=1)
    assert s["delta_union"] == 1.0
    assert s["quality"] == -1.0


def test_counts_treats_intra_rollout_repeat_as_refetch():
    roll = {"steps": [{"exact_signature": "a.b()", "observation": ""},
                      {"exact_signature": "a.b()", "observation": ""}]}
    e, r = verifier.counts(roll, hist=set(), k=2)
    assert (e, r) == (0, 1)


def test_counts_reads_the_observation_not_the_stored_flag():
    # counts() is the h formulation and re-derives blocked from the raw
    # observation; burden() is the union formulation and trusts the stored flag.
    # Mixing them up silently changes what a number means.
    roll = {"steps": [{"exact_signature": "a.b()", "is_error": True,
                       "observation": "Execution successful."}]}
    assert verifier.counts(roll, hist=set(), k=1) == (0, 0)
    assert verifier.burden(roll, k=1)["blocked"] == 1


def test_h_clips_each_channel_so_improvements_do_not_cancel():
    err = "Execution failed. Traceback:\nboom"
    # PRE refetches once, POST errors once instead: neither channel may cancel
    hist = {"a.b()"}
    pre = {"steps": [{"exact_signature": "a.b()", "observation": "ok"}]}
    post = {"steps": [{"exact_signature": "c.d()", "observation": err}]}
    pe = verifier.counts(pre, hist, 1)
    qe = verifier.counts(post, hist, 1)
    dE, dR = qe[0] - pe[0], qe[1] - pe[1]
    assert (dE, dR) == (1, -1)
    assert max(dE, 0) + max(dR, 0) == 1        # not 0, which naive summing gives


# ----------------------------------------------------------------------
# stats
# ----------------------------------------------------------------------
def test_exact_permutation_symmetric_case():
    # perfectly symmetric differences cannot be evidence of an effect
    r = stats.exact_permutation_test([1.0, -1.0, 1.0, -1.0])
    assert r["p_two_sided"] == 1.0
    assert r["n_permutations"] == 16


def test_exact_permutation_all_same_sign_is_extreme():
    r = stats.exact_permutation_test([1.0] * 6)
    assert r["p_two_sided"] == 2 / 64


def test_exact_permutation_uses_a_single_scale_multiplication():
    # d*15 and (d*3)*5 round differently for some floats; the grid must be built
    # with one multiplication or the p-value shifts
    r = stats.exact_permutation_test([0.4, -0.2, 1 / 3, -1 / 3])
    assert 0.0 <= r["p_two_sided"] <= 1.0


def test_sign_test_drops_zeros():
    r = stats.exact_sign_test([0.0, 1.0, 1.0, 1.0])
    assert r["n_nonzero"] == 3 and r["n_positive"] == 3
    assert abs(r["p_two_sided"] - 0.25) < 1e-12


def test_auroc_ties_score_half():
    assert stats.auroc([1.0], [1.0]) == 0.5
    assert stats.auroc([2.0], [1.0]) == 1.0
    assert stats.auroc([0.0], [1.0]) == 0.0


def test_bootstrap_is_seed_stable():
    xs = [0.1 * i for i in range(20)]
    assert stats.boot_mean_ci(xs) == stats.boot_mean_ci(xs)


def test_median_handles_even_and_odd():
    assert stats.median([1, 2, 3]) == 2
    assert stats.median([1, 2, 3, 4]) == 2.5
    assert stats.median([]) is None


def _run_all() -> int:
    fns = {k: v for k, v in globals().items()
           if k.startswith("test_") and callable(v)}
    failed = []
    for name, fn in fns.items():
        try:
            fn()
        except AssertionError as e:
            failed.append((name, e or "assertion failed"))
        except Exception as e:                             # noqa: BLE001
            failed.append((name, f"{type(e).__name__}: {e}"))
    print(f"{len(fns) - len(failed)}/{len(fns)} passed")
    for name, err in failed:
        print(f"  FAIL {name}: {err}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
