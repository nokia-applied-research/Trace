"""Checks that the code still reproduces the frozen artifacts in ``data/``.

Skipped automatically when ``data/`` is absent. These are the tests that make the
project trustworthy: they assert byte-level agreement with the shipped tables
rather than merely that the code runs.

    python tests/test_reproduction.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trace_cc import core, scan  # noqa: E402
from trace_cc.collect import checks  # noqa: E402

DATA = ROOT / "data"
FROZEN_SCAN = DATA / "traindev_burden_scan_v1"
CSVS = ["boundary_wide.csv", "boundary_long.csv", "step_level.csv",
        "curves.csv", "marginal.csv", "error_subtypes.csv"]


def test_scan_reproduces_frozen_tables_byte_for_byte():
    with tempfile.TemporaryDirectory() as td:
        scan.scan(data_dir=str(DATA), out_dir=td)
        for name in CSVS:
            a = core.sha_file(FROZEN_SCAN / name)
            b = core.sha_file(Path(td) / name)
            assert a == b, f"{name} differs from the frozen table"


def test_scan_headline_matches_frozen_summary():
    frozen = json.loads((FROZEN_SCAN / "scan_summary.json").read_text())
    with tempfile.TemporaryDirectory() as td:
        got = scan.scan(data_dir=str(DATA), out_dir=td)
    assert got["n_boundaries"] == frozen["n_boundaries"] == 590
    assert got["n_steps"] == frozen["n_steps"]
    for k, per_metric in frozen["headline_all"].items():
        for m, v in per_metric.items():
            g = got["headline_all"][k][m]
            assert abs(g["mean_delta"] - v["mean_delta"]) < 1e-12, (k, m)
            assert g["ci"] == v["ci"], (k, m)


def test_population_effect_is_positive_and_significant_everywhere():
    frozen = json.loads((FROZEN_SCAN / "scan_summary.json").read_text())
    for k, per_metric in frozen["headline_all"].items():
        for m, v in per_metric.items():
            assert v["mean_delta"] > 0, (k, m, "expected added burden")
            assert v["ci_excludes_zero"], (k, m, "expected CI to exclude zero")


def test_both_channels_are_significant_at_every_horizon():
    """Blocked and refetch each separately, not just their union.

    The motivation rests on both channels being real, so a regression that
    collapsed one of them must fail loudly.
    """
    frozen = json.loads((FROZEN_SCAN / "scan_summary.json").read_text())
    for k, per_metric in frozen["headline_all"].items():
        for m in ("blocked", "refetch"):
            v = per_metric[m]
            assert v["mean_delta"] > 0 and v["ci_excludes_zero"], (k, m)


def test_collection_checks_pass_on_frozen_data():
    rep = checks.run(data_dir=str(DATA))
    assert rep["ok"], rep["failed"]
    assert rep["n_boundaries"] == 590
    for name in ("paired_arms", "context_identity", "replay_identity",
                 "historical_membership", "blocked_contract", "early_termination"):
        assert rep["checks"][name]["pass"] is True, name


def test_historical_sets_export_matches_recorded_hashes():
    hist = core.read_jsonl(DATA / "historical_action_sets.jsonl")
    bounds = {b["boundary_id"]: b for b in
              core.read_jsonl(DATA / "traindev_rollouts_full_v1" / "boundaries.jsonl")}
    assert len(hist) == len(bounds) == 590
    for h in hist:
        want = bounds[h["boundary_id"]]["historical_action_set_hash"]
        got = core.sha({"exact": sorted(h["exact"]),
                        "function": sorted(h["function"])})
        assert got == want == h["historical_action_set_hash"], h["boundary_id"]


def _run_all() -> int:
    if not DATA.exists():
        print("data/ not present; reproduction tests skipped")
        return 0
    fns = {k: v for k, v in globals().items()
           if k.startswith("test_") and callable(v)}
    failed = []
    for name, fn in fns.items():
        try:
            fn()
            print(f"  PASS {name}")
        except AssertionError as e:
            failed.append((name, e))
            print(f"  FAIL {name}: {e}")
        except Exception as e:                             # noqa: BLE001
            failed.append((name, e))
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"{len(fns) - len(failed)}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
