"""Figures from the scan tables. The only module that needs matplotlib.

    python -m trace_cc.plots --scan results/traindev_burden_scan --out figures

Three figures:
  ``burden_curves``   delta vs horizon k for all three channels, with CI band.
  ``marginal``        what the k-th action adds on top of k-1.
  ``error_classes``   PRE vs POST blocked-action composition.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

COLORS = {"blocked": "#b3261e", "refetch": "#1967d2", "union": "#202124"}
LABELS = {"blocked": "blocked (execution error)",
          "refetch": "refetch (repeated action)",
          "union": "union (wasted step)"}


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(x):
    return float(x) if x not in (None, "") else float("nan")


def burden_curves(scan_dir, out_dir, group="all"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in _read_csv(Path(scan_dir) / "curves.csv")
            if r["group"] == group]
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    for metric in ("union", "blocked", "refetch"):
        rs = sorted((r for r in rows if r["metric"] == metric),
                    key=lambda r: int(r["k"]))
        ks = [int(r["k"]) for r in rs]
        m = [_f(r["mean_delta"]) for r in rs]
        lo = [_f(r["ci_lo"]) for r in rs]
        hi = [_f(r["ci_hi"]) for r in rs]
        ax.plot(ks, m, marker="o", ms=4, lw=1.6, color=COLORS[metric],
                label=LABELS[metric])
        ax.fill_between(ks, lo, hi, color=COLORS[metric], alpha=0.13, lw=0)
    ax.axhline(0, color="#5f6368", lw=0.8, ls="--")
    n = rows[0]["n_boundaries"] if rows else "?"
    ax.set_xlabel("horizon k (actions after the compaction boundary)")
    ax.set_ylabel("mean  POST − PRE  per boundary")
    ax.set_title(f"Compression-induced execution burden ({group}, n={n} boundaries)\n"
                 "positive = compression added burden; band is bootstrap 95% CI",
                 fontsize=9.5)
    ax.set_xticks(sorted({int(r["k"]) for r in rows}))
    ax.grid(lw=0.3, alpha=0.4)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    p = Path(out_dir) / "burden_curves.pdf"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    fig.savefig(p.with_suffix(".png"), dpi=170)
    plt.close(fig)
    return p


def marginal(scan_dir, out_dir, group="all"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in _read_csv(Path(scan_dir) / "marginal.csv")
            if r["group"] == group]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ks = sorted({int(r["step"]) for r in rows})
    w = 0.26
    for i, metric in enumerate(("blocked", "refetch", "union")):
        rs = sorted((r for r in rows if r["metric"] == metric),
                    key=lambda r: int(r["step"]))
        xs = [k + (i - 1) * w for k in ks]
        vs = [_f(r["mean_marginal"]) for r in rs]
        err = [[v - _f(r["ci_lo"]) for v, r in zip(vs, rs)],
               [_f(r["ci_hi"]) - v for v, r in zip(vs, rs)]]
        ax.bar(xs, vs, width=w, color=COLORS[metric], alpha=0.85,
               label=LABELS[metric])
        ax.errorbar(xs, vs, yerr=err, fmt="none", ecolor="#3c4043", lw=0.8,
                    capsize=2)
    ax.axhline(0, color="#5f6368", lw=0.8)
    ax.set_xticks(ks)
    ax.set_xlabel("action index after the boundary")
    ax.set_ylabel("marginal added burden at this step")
    ax.set_title(f"Per-step marginal effect ({group})\n"
                 "where in the post-compaction horizon the damage lands",
                 fontsize=9.5)
    ax.grid(axis="y", lw=0.3, alpha=0.4)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    p = Path(out_dir) / "marginal.pdf"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    fig.savefig(p.with_suffix(".png"), dpi=170)
    plt.close(fig)
    return p


def error_classes(scan_dir, out_dir, top=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _read_csv(Path(scan_dir) / "error_subtypes.csv")
    rows = [r for r in rows if r["error_class"]][:top]
    rows.reverse()
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.9))
    ys = range(len(rows))
    h = 0.38
    ax.barh([y + h / 2 for y in ys], [int(r["post_count"]) for r in rows],
            height=h, color="#b3261e", label="POST (compressed context)")
    ax.barh([y - h / 2 for y in ys], [int(r["pre_count"]) for r in rows],
            height=h, color="#9aa0a6", label="PRE (raw context control)")
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r["error_class"] for r in rows], fontsize=7.5)
    ax.set_xlabel("blocked actions in the first 5 post-boundary steps")
    ax.set_title("What compression actually breaks\n"
                 "401s split by cause: a missing access_token argument is not a "
                 "stale token", fontsize=9.5)
    ax.grid(axis="x", lw=0.3, alpha=0.4)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    p = Path(out_dir) / "error_classes.pdf"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    fig.savefig(p.with_suffix(".png"), dpi=170)
    plt.close(fig)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scan", default="results/traindev_burden_scan")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--group", default="all",
                    help="curves.csv group, e.g. all, boundary_type=first_compaction")
    a = ap.parse_args()
    made = [burden_curves(a.scan, a.out, a.group),
            marginal(a.scan, a.out, a.group),
            error_classes(a.scan, a.out)]
    for p in made:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
