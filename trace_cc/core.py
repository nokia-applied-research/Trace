"""Pure helpers: trajectory parsing, action signatures, JSONL and hashing.

Zero third-party dependencies -- standard library only. Everything that needs
AppWorld or an agent harness lives in ``trace_cc.collect``, so the whole analysis
pipeline can run from the frozen data in ``data/`` on a bare Python install.

The signature functions ``canon`` and ``sigs`` are reproduced verbatim from the
original research code (``motivation/scripts/threeway_rollout.py``) so the
coordinates are byte-identical to the recorded artifacts. Do not "clean them
up": every score in ``data/`` was computed with exactly this text.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

#: ``apis.<app>.<api>(`` -- the only call shape AppWorld agents use.
APIRE = re.compile(r"apis\.(\w+)\.(\w+)\(")

SIGNATURE_SOURCE = "trace_cc.core.sigs+canon (verbatim from threeway_rollout.py)"


# ----------------------------------------------------------------------
# action signatures
# ----------------------------------------------------------------------
def canon(s: str) -> str:
    """Canonicalise an argument list.

    Whitespace is stripped, positional arguments keep their order and keyword
    arguments are sorted, so ``f(b=2, a=1)`` and ``f(a=1, b=2)`` agree. Literals
    are preserved verbatim and variables are NOT collapsed to a placeholder.
    """
    s = re.sub(r"\s+", "", s)
    if not s:
        return ""
    parts, buf, d = [], [], 0
    for c in s:
        if c in "([{":
            d += 1
        elif c in ")]}":
            d -= 1
        if c == "," and d == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(c)
    if buf:
        parts.append("".join(buf))

    def kw(p: str) -> bool:
        for i, ch in enumerate(p):
            if (ch == "=" and (i + 1 >= len(p) or p[i + 1] != "=")
                    and (i == 0 or p[i - 1] not in "=!<>")):
                return True
        return False

    return ",".join([p for p in parts if not kw(p)]
                    + sorted(p for p in parts if kw(p)))


def sigs(code: str) -> list[str]:
    """Every top-level API call in one code block, in execution order.

    Returns strings of the form ``app.api(canonicalised args)``. Brace matching
    is used rather than a regex so an argument list containing commas, brackets
    or a nested call is captured whole.

    Known limitation, kept deliberately: scanning resumes AFTER the outer call's
    closing paren, so an API call nested inside another call's arguments --
    ``apis.a.b(x=apis.c.d(1))`` -- yields only ``a.b(x=apis.c.d(1))`` and not
    ``c.d(1)``. Such a call is therefore absent from the historical action set
    and cannot be detected as a later refetch. This is rare in the recorded
    trajectories (agents assign intermediate results to variables), and changing
    it would invalidate every ``historical_action_set_hash`` in ``data/``, so the
    behaviour is documented rather than altered.
    """
    if not code:
        return []
    out: list[str] = []
    i = 0
    while True:
        mo = APIRE.search(code, i)
        if not mo:
            break
        s0 = mo.end() - 1
        dep, j = 0, s0
        while j < len(code):
            if code[j] == "(":
                dep += 1
            elif code[j] == ")":
                dep -= 1
                if dep == 0:
                    break
            j += 1
        if j >= len(code):
            i = mo.end()
            continue
        out.append(f"{mo.group(1)}.{mo.group(2)}({canon(code[s0 + 1:j])})")
        i = j + 1
    return out


def primary_signatures(code: str) -> tuple[str | None, str | None]:
    """(exact, function) signature of one executed code block.

    The primary action is the FIRST API call in execution order, which is the
    convention the original first-action replay probe used. ``exact`` keeps the
    canonicalised arguments; ``function`` is the bare ``app.api`` and is a
    coarser diagnostic only, because legitimate pagination reuses an endpoint.
    Returns (None, None) when the block issues no API call at all.
    """
    calls = sigs(code or "")
    if not calls:
        return None, None
    exact = calls[0]
    return exact, exact.split("(", 1)[0]


def historical_sets(prefix_events) -> tuple[set[str], set[str]]:
    """Every exact and function signature executed before a boundary.

    All calls in every prior turn are included, not only each turn's primary
    one: a later action replays history if that exact call was ever run. No
    whitelist, no "reasonable repeat" filtering, no exploration/exploitation
    distinction.
    """
    h_exact: set[str] = set()
    h_func: set[str] = set()
    for e in prefix_events:
        for c in sigs(e.get("code") or ""):
            h_exact.add(c)
            h_func.add(c.split("(", 1)[0])
    return h_exact, h_func


# ----------------------------------------------------------------------
# recorded trajectory structure
# ----------------------------------------------------------------------
def boundaries(events) -> list[tuple[int, str]]:
    """[(compression_before_step, summary)] for every real compaction event."""
    return [(int(e["compression_before_step"]), e["summary"])
            for e in events
            if "compression_before_step" in e and e.get("summary")]


def steps(events) -> dict[int, dict]:
    """{step_number: event} for every executed code step."""
    out: dict[int, dict] = {}
    for e in events:
        if e.get("code") and "step" in e:
            try:
                out[int(e["step"])] = e
            except (TypeError, ValueError):
                continue
    return out


def absorbed_range(bnds, t: int) -> tuple[int, int]:
    """Steps the t-th compaction folds into its summary, 1-based t.

    ``preserve_last_k_turns = 1``: a compaction firing before step N absorbs
    steps up to N-2 and leaves step N-1 as a raw turn. For t >= 2 the range
    starts at the turn the PREVIOUS compaction had preserved, because that turn
    is now folded in. This arithmetic is load-bearing -- misreading it once
    produced two spurious defect labels in the manual annotation.
    """
    b_step = bnds[t - 1][0]
    lo = 1 if t == 1 else bnds[t - 2][0] - 1
    return lo, b_step - 2


def retained_turn(bnds, t: int) -> int:
    """The single raw turn a compaction leaves un-summarised."""
    return bnds[t - 1][0] - 1


# ----------------------------------------------------------------------
# io
# ----------------------------------------------------------------------
def sha(obj) -> str:
    """Stable sha256 of any JSON-serialisable object."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def append_jsonl(path, rec: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_jsonl(path, rows) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def write_csv(path, rows, fields=None) -> None:
    import csv
    rows = list(rows)
    fields = fields or (list(rows[0].keys()) if rows else [])
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})
