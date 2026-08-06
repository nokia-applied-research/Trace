"""Tests for the policy optimiser. Pure; the base template is the only input.

    python tests/test_optimize.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trace_cc.optimize import loop, select  # noqa: E402
from trace_cc.optimize import policy as PL  # noqa: E402

BASE = ROOT / "data" / "compression_policy_base"


def _base_text():
    return PL.base_update_text(BASE)


# ----------------------------------------------------------------------
# policy decomposition
# ----------------------------------------------------------------------
def test_decomposition_is_byte_identical_roundtrip():
    rep = PL.verify_roundtrip(_base_text())
    assert rep["byte_identical_roundtrip"], "fixed spans + P0 must rebuild the base"
    assert rep["n_slots"] == 11
    assert rep["ok"], rep


def test_no_optimizer_relevant_text_is_frozen_in_a_fixed_span():
    # a rule hidden in a fixed span would shape the compressor while being
    # unreachable by the optimizer
    assert PL.verify_roundtrip(_base_text())["fixed_span_leaks"] == []


def test_p0_slots_are_all_strings_and_validate():
    p0 = PL.extract_p0(_base_text())
    ok, why = PL.validate_policy(p0)
    assert ok, why
    for slot in PL.POLICY_SLOTS:
        assert isinstance(PL.slot_value(p0, slot), str)


def test_validation_rejects_missing_and_non_string_slots():
    p0 = PL.extract_p0(_base_text())
    bad = {**p0, "sections": {k: v for k, v in p0["sections"].items()
                              if k != "goal"}}
    assert PL.validate_policy(bad)[1] == "missing_slot:sections.goal"
    bad2 = {**p0, "global_rules": None}
    assert PL.validate_policy(bad2)[1] == "slot_is_not_a_string:global_rules"
    bad3 = {**p0, "surprise": "x"}
    assert PL.validate_policy(bad3)[0] is False


def test_slot_raw_sees_non_strings_that_slot_value_would_hide():
    pol = {"global_rules": None, "closing_rules": "", "sections": {}}
    assert PL.slot_raw(pol, "global_rules") is None
    assert PL.slot_value(pol, "global_rules") == ""


def test_flat_wire_form_is_lossless():
    p0 = PL.extract_p0(_base_text())
    flat = {"global_rules": p0["global_rules"],
            "closing_rules": p0["closing_rules"], **p0["sections"]}
    back, why = PL.flat_to_policy(flat)
    assert why == "ok"
    assert back == p0
    assert PL.policy_sha(back) == PL.policy_sha(p0)


def test_flat_form_rejects_missing_and_unknown_keys():
    assert PL.flat_to_policy({"global_rules": "x"})[0] is None
    full = {k: "" for k in PL.FLAT_KEYS}
    assert PL.flat_to_policy({**full, "nope": 1})[0] is None
    # audit-only keys are allowed and dropped
    pol, why = PL.flat_to_policy({**full, "candidate_name": "c1",
                                  "intended_change": "x"})
    assert why == "ok" and "candidate_name" not in pol


def test_policy_text_cannot_be_interpreted_as_template_syntax():
    p0 = PL.extract_p0(_base_text())
    hostile = {**p0, "sections": {**p0["sections"],
                                  "goal": "{{ 7*6 }} and {% raw %}"}}
    tpl = PL.build_update_template(hostile, _base_text())
    assert "{% raw %}" in tpl
    out = PL.render_update(hostile, _base_text(), "P", "H")
    assert "{{ 7*6 }}" in out and "42" not in out


def test_headings_survive_a_slot_that_forgets_its_newline():
    p0 = PL.extract_p0(_base_text())
    filled = {**p0, "sections": {**p0["sections"], "progress": "no trailing newline"}}
    out = PL.render_update(filled, _base_text(), "P", "H")
    assert "\n### Done" in out, "a filled slot must not absorb the next heading"


def test_contract_block_is_inserted_before_critical_context_and_is_idempotent():
    base = _base_text()
    block = "## Final Deliverable\n[immutable]"
    once = PL.add_contract(base, block)
    assert once.index("## Final Deliverable") < once.index("## Critical Context")
    assert PL.add_contract(once, block) == once
    # and it must NOT become an editable slot
    assert "## Final Deliverable" not in str(PL.extract_p0(once))


# ----------------------------------------------------------------------
# evidence selection
# ----------------------------------------------------------------------
def _row(bid, traj, q, dB, dR, cause):
    return {"boundary_id": bid, "trajectory_id": traj, "quality": q,
            "delta_blocked": dB, "delta_refetch": dR,
            "dominant_blocked_cause": cause}


def test_largest_remainder_allocates_exactly_the_slots():
    rates = {"a": 0.5, "b": 0.3, "c": 0.2}
    alloc = select.largest_remainder(rates, 6)
    assert sum(alloc.values()) == 6
    assert alloc["a"] == 3


def test_largest_remainder_drops_zero_slot_strata():
    alloc = select.largest_remainder({"a": 0.97, "b": 0.03}, 2)
    assert sum(alloc.values()) == 2 and "b" not in alloc


def test_population_cause_rates_ignores_pre_and_errored_rollouts():
    rolls = [
        {"rendering": "POST", "steps": [{"is_error": True,
                                         "error_subtype": "timeout"}]},
        {"rendering": "PRE", "steps": [{"is_error": True,
                                        "error_subtype": "api_http_422"}]},
        {"rendering": "POST", "error": "boom",
         "steps": [{"is_error": True, "error_subtype": "api_http_422"}]},
    ]
    rates, counts, n = select.population_cause_rates(rolls)
    assert n == 1 and counts == {"timeout": 1} and rates == {"timeout": 1.0}


def test_stratified_select_takes_at_most_one_boundary_per_trajectory():
    rows = [_row(f"b{i}", "T1" if i < 3 else f"T{i}", -float(i),
                 1.0, 0.0, "python_NameError") for i in range(6)]
    sel = select.stratified_select(rows, {"python_NameError": 1.0}, n_select=4)
    trajs = [c["trajectory_id"] for c in sel["boundaries"]]
    assert len(trajs) == len(set(trajs))


def test_stratified_select_matches_the_population_mix():
    rows = ([_row(f"n{i}", f"TN{i}", -1.0, 1.0, 0.0, "python_NameError")
             for i in range(5)]
            + [_row(f"f{i}", f"TF{i}", -1.0, 1.0, 0.0, "api_http_401_missing")
               for i in range(5)]
            + [_row(f"r{i}", f"TR{i}", -1.0, 0.0, 1.0, None) for i in range(5)])
    rates = {"python_NameError": 0.7, "api_http_401_missing": 0.3}
    sel = select.stratified_select(rows, rates, n_select=6)
    strata = [c["stratum"] for c in sel["boundaries"]]
    assert sum(1 for s in strata if s.startswith("blocked:")) == 3
    assert sum(1 for s in strata if s == "refetch_dominant") == 3
    assert strata.count("blocked:python_NameError") == 2


def test_stratified_select_tops_up_when_a_stratum_is_empty():
    rows = [_row(f"b{i}", f"T{i}", -1.0, 1.0, 0.0, "python_NameError")
            for i in range(4)]
    sel = select.stratified_select(rows, {"never_seen": 1.0}, n_select=3)
    assert sel["n_selected"] == 3
    assert all(c["stratum"] == "topup_worst_quality" for c in sel["boundaries"])


def test_rank_orders_worst_quality_first():
    boundaries = [{"boundary_id": f"b{i}", "trajectory_id": f"T{i}", "split": "train",
                   "boundary_type": "first_compaction", "compression_index": 1,
                   "compression_before_step": 10} for i in range(2)]
    ok = {"exact_signature": "a.b()", "is_error": False,
          "hit_any_prior_exact": False, "observation": ""}
    bad = {"exact_signature": "a.b()", "is_error": True,
           "hit_any_prior_exact": False, "observation": ""}
    pre = {"b0": [{"steps": [ok]}], "b1": [{"steps": [ok]}]}
    post = {"b0": [{"steps": [ok]}], "b1": [{"steps": [bad]}]}
    rows, excl = select.rank_boundaries(boundaries, pre, post, covered=None)
    assert [r["boundary_id"] for r in rows] == ["b1", "b0"]
    assert excl == []


# ----------------------------------------------------------------------
# candidate selection
# ----------------------------------------------------------------------
def _sc(arm, bid, q):
    return {"arm": arm, "boundary_id": bid, "quality": q,
            "mean_post_union_burden": -q, "delta_blocked": 0.0,
            "delta_refetch": 0.0, "summary_tokens": 100}


def test_dev_selection_refuses_to_promote_when_nothing_beats_baseline():
    scores = ([_sc("baseline", f"b{i}", 0.0) for i in range(4)]
              + [_sc("c1", f"b{i}", -0.5) for i in range(4)])
    out = select.dev_selection(scores)
    assert out["winner"] is None
    assert "NO CANDIDATE CLEARS THE SCREEN" in out["verdict"]


def test_dev_selection_flags_a_winner_whose_ci_crosses_zero():
    # mean improvement > 0 but sign flips across boundaries
    scores = ([_sc("baseline", f"b{i}", 0.0) for i in range(4)]
              + [_sc("c1", "b0", 3.0), _sc("c1", "b1", -1.0),
                 _sc("c1", "b2", -1.0), _sc("c1", "b3", -0.5)])
    out = select.dev_selection(scores)
    assert out["winner"] == "c1"
    assert out["winner_ci_excludes_zero"] is False
    assert "CROSSES ZERO" in out["verdict"]


def test_dev_selection_promotes_a_consistent_winner():
    scores = ([_sc("baseline", f"b{i}", 0.0) for i in range(6)]
              + [_sc("c1", f"b{i}", 1.0) for i in range(6)])
    out = select.dev_selection(scores)
    assert out["winner"] == "c1" and out["winner_ci_excludes_zero"] is True


def test_dev_selection_requires_a_baseline_arm():
    try:
        select.dev_selection([_sc("c1", "b0", 1.0)])
    except ValueError as e:
        assert "baseline" in str(e)
    else:
        raise AssertionError("expected ValueError without a baseline arm")


# ----------------------------------------------------------------------
# end-to-end promotion gate: pass^2 on the dev split
# ----------------------------------------------------------------------
def _e2e(arm, per_task):
    """per_task: {task_id: (passed_run0, passed_run1)}."""
    return [{"arm": arm, "task_id": t, "run_index": i, "passed": p}
            for t, ps in per_task.items() for i, p in enumerate(ps)]


def test_pass_pow_2_requires_a_task_to_pass_in_both_runs():
    out = select.dev_selection_e2e(
        _e2e("baseline", {"t0": (1, 1), "t1": (0, 0), "t2": (0, 0), "t3": (0, 0)})
        + _e2e("c1", {"t0": (1, 1), "t1": (1, 1), "t2": (1, 0), "t3": (0, 1)}))
    c1 = out["per_template"]["c1"]
    # t0, t1 pass twice; t2 and t3 pass once each and do not count
    assert c1["pass_pow_k"] == 0.5
    assert c1["mean_per_run_pass_rate"] == 0.75
    assert c1["n_flaky_tasks"] == 2
    assert c1["gained"] == 1 and c1["lost"] == 0


def test_a_candidate_that_only_half_holds_its_wins_does_not_beat_baseline():
    # c1 passes every task in exactly one of the two runs: pass@1 looks like the
    # baseline's, pass^2 is zero.
    runs = (_e2e("baseline", {f"t{i}": (1, 1) for i in range(4)})
            + _e2e("c1", {f"t{i}": (1, 0) for i in range(4)}))
    out = select.dev_selection_e2e(runs)
    assert out["per_template"]["c1"]["pass_pow_k"] == 0.0
    assert out["winner"] is None
    assert "NO VERIFIABLE IMPROVEMENT" in out["verdict"]


def test_e2e_gate_promotes_a_consistent_winner():
    runs = (_e2e("baseline", {f"t{i}": (0, 0) for i in range(8)})
            + _e2e("c1", {f"t{i}": (1, 1) for i in range(8)}))
    out = select.dev_selection_e2e(runs)
    assert out["winner"] == "c1" and out["winner_ci_excludes_zero"] is True
    assert out["per_template"]["c1"]["mcnemar_exact"]["p_two_sided"] <= 0.01


def test_e2e_gate_flags_a_winner_whose_ci_crosses_zero():
    # gains three tasks and loses two: ahead on the mean, not separated from zero
    runs = (_e2e("baseline", {"t0": (0, 0), "t1": (0, 0), "t2": (0, 0),
                              "t3": (1, 1), "t4": (1, 1), "t5": (1, 1),
                              "t6": (0, 0), "t7": (0, 0)})
            + _e2e("c1", {"t0": (1, 1), "t1": (1, 1), "t2": (1, 1),
                          "t3": (0, 0), "t4": (0, 0), "t5": (1, 1),
                          "t6": (0, 0), "t7": (0, 0)}))
    out = select.dev_selection_e2e(runs)
    assert out["winner"] == "c1"
    assert out["winner_ci_excludes_zero"] is False
    assert "CROSSES ZERO" in out["verdict"]


def test_e2e_gate_pairs_over_shared_tasks_only():
    runs = (_e2e("baseline", {"t0": (1, 1), "t1": (0, 0)})
            + _e2e("c1", {"t0": (1, 1), "t1": (1, 1), "t9": (1, 1)}))
    out = select.dev_selection_e2e(runs)
    # t9 is not in the baseline, so it cannot inflate the paired comparison
    assert out["per_template"]["c1"]["n_tasks"] == 2
    assert out["per_template"]["c1"]["mean_paired_improvement"] == 0.5


def test_e2e_gate_rejects_a_task_with_a_missing_run():
    runs = (_e2e("baseline", {"t0": (1, 1)})
            + [{"arm": "c1", "task_id": "t0", "run_index": 0, "passed": True}])
    try:
        select.dev_selection_e2e(runs)
    except ValueError as e:
        assert "expected 2" in str(e)
    else:
        raise AssertionError("expected ValueError on a task with one run")


def test_e2e_gate_requires_a_baseline_arm():
    try:
        select.dev_selection_e2e(_e2e("c1", {"t0": (1, 1)}))
    except ValueError as e:
        assert "baseline" in str(e)
    else:
        raise AssertionError("expected ValueError without a baseline arm")


# ----------------------------------------------------------------------
# loop plumbing
# ----------------------------------------------------------------------
def test_build_pairs_drops_boundaries_without_contrast():
    scored = {"b0": [{"quality": 1.0, "summary": "A"},
                     {"quality": -1.0, "summary": "B"}],
              "b1": [{"quality": 0.0, "summary": "C"},
                     {"quality": 0.0, "summary": "D"}],
              "b2": [{"quality": 1.0, "summary": "E"}]}
    pairs = loop.build_pairs(scored)
    assert [p["boundary_id"] for p in pairs] == ["b0"]
    assert pairs[0]["best"]["summary"] == "A" and pairs[0]["worst"]["summary"] == "B"
    assert pairs[0]["contrast"] == 2.0


def _prompt():
    p0 = PL.extract_p0(_base_text())
    pairs = [{"boundary_id": "b0",
              "best": {"summary": "GOOD", "quality": 1.0},
              "worst": {"summary": "BAD", "quality": -1.0}, "contrast": 2.0}]
    return loop.build_proposer_prompt(p0, pairs)


def test_proposer_prompt_carries_no_execution_logs():
    prompt = _prompt()
    assert "GOOD" in prompt and "BAD" in prompt
    assert "Traceback" not in prompt
    assert "immutable-contract" in prompt
    for slot in PL.POLICY_SLOTS:
        assert f"[{slot}]" in prompt


def test_proposer_is_told_which_is_better_and_nothing_measured():
    """The preference is a LABEL. Nothing measured may reach the proposer.

    A proposer told the objective optimises the objective: give it the
    blocked/refetch split and it allocates rules by whichever term is larger.
    An earlier prompt leaked the objective value, its decomposition, the
    measurement window, a token ceiling and population failure rates, so this
    guard is explicit rather than implied.
    """
    prompt = _prompt()
    forbidden = [
        "quality", "score",                       # per-pair numbers
        "lower is better", "higher is better",    # objective direction
        "blocked-or-repeated", "of which blocked", "of which repeated",
        "delta", "burden",                        # objective and decomposition
        "Rbar", "ceiling", "token budget",        # rate constraint
        "uncompressed-context control",           # how it is measured
        "base rate", "population", "%",           # population failure rates
        "NameError", "api_http",                  # named failure classes
    ]
    leaked = [w for w in forbidden if w.lower() in prompt.lower()]
    assert not leaked, f"proposer prompt discloses a measurement: {leaked}"


def test_proposer_prompt_has_no_channel_for_measurements():
    """Not just absent by default -- there is no argument that could carry one."""
    import inspect
    sig = inspect.signature(loop.build_proposer_prompt)
    params = set(sig.parameters)
    assert params == {"current_policy", "pairs", "system_excerpt", "round_note",
                      "audit", "summary_size"}, params
    # the two block switches are on/off only, so neither can smuggle a number in
    for flag in ("audit", "summary_size"):
        assert isinstance(sig.parameters[flag].default, bool)


def test_parse_candidates_separates_valid_from_malformed():
    p0 = PL.extract_p0(_base_text())
    good = {"global_rules": p0["global_rules"],
            "closing_rules": p0["closing_rules"], **p0["sections"],
            "candidate_name": "c1"}
    ok, bad = loop.parse_candidates([good, {"global_rules": "only one key"},
                                     "not an object"])
    assert len(ok) == 1 and ok[0]["candidate_name"] == "c1"
    assert len(bad) == 2


def test_turns_to_text_includes_code_and_output():
    txt = loop.turns_to_text([{"reasoning": "why", "code": "x=1",
                               "observation": "done"}])
    assert "why" in txt and "x=1" in txt and "done" in txt


def test_post_context_hash_changes_with_the_summary():
    turn = {"code": "x=1", "observation": "ok", "reasoning": ""}
    a = loop.post_context_hash("summary A", turn)
    b = loop.post_context_hash("summary B", turn)
    assert a != b and len(a) == 64


def _run_all() -> int:
    fns = {k: v for k, v in globals().items()
           if k.startswith("test_") and callable(v)}
    failed = []
    for name, fn in fns.items():
        try:
            fn()
        except AssertionError as e:
            failed.append((name, e or "assertion failed"))
        except Exception as e:                              # noqa: BLE001
            failed.append((name, f"{type(e).__name__}: {e}"))
    print(f"{len(fns) - len(failed)}/{len(fns)} passed")
    for name, err in failed:
        print(f"  FAIL {name}: {err}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
