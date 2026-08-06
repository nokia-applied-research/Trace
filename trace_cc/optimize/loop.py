"""The optimisation loop: verifier-guided search over compression policies.

    base policy P0
        -> pick evidence boundaries (stratified, trace_cc.optimize.select)
        -> generate candidate summaries at those boundaries      [compressor LLM]
        -> score each summary by POST rollouts vs frozen PRE     [AppWorld]
        -> build contrastive best/worst pairs
        -> propose improved policies                             [proposer LLM]
        -> score candidates on HELD-OUT boundaries               [AppWorld]
        -> promote a winner only if it beats the baseline

PRE rollouts are never re-run: PRE does not depend on the summary, so the frozen
control is reused and only POST is executed per candidate. A candidate's summary
is generated once per boundary and reused across that boundary's samples.

Three external seams, injected rather than imported, so the pure logic stays
testable:

  ``CompressorAdapter``  renders a policy into a summary for a boundary.
  ``ProposerAdapter``    proposes improved policies from contrastive pairs.
  ``rollout_fn``         executes POST rollouts (``trace_cc.collect.runner``).

No measurement reaches the proposer prompt -- see ``build_proposer_prompt`` and
the guard in ``tests/test_optimize.py``.
"""
from __future__ import annotations

from typing import Protocol

from .. import core
from ..verifier import K_FIXED, score_boundary_union
from . import policy as PL


class CompressorAdapter(Protocol):
    """Turns a policy plus a compressor input into one summary."""

    def summarize(self, policy: dict, compressor_input: dict) -> str:
        """The summary this policy produces for this boundary."""


class ProposerAdapter(Protocol):
    """Proposes improved policies from contrastive evidence."""

    def propose(self, prompt: str, n: int) -> list[dict]:
        """Return up to ``n`` candidates in the flat eleven-key wire form."""


# ----------------------------------------------------------------------
# what the compressor actually saw
# ----------------------------------------------------------------------
def compressor_input(row, events) -> dict:
    """Reconstruct exactly what the compressor saw at one boundary.

    The absorbed range is steps [lo, b_step-2]; step b_step-1 stays raw and is
    NOT part of the compressor input. For a first compaction ``prev_summary`` is
    None and the compressor uses ``first_summary.jinja`` -- no previous summary is
    ever fabricated.
    """
    num = core.steps(events)
    bnds = core.boundaries(events)
    t = row["compression_index"]
    lo = row["raw_prefix_steps"][0]
    absorbed = [num[n] for n in range(lo, row["compression_before_step"] - 1)
                if n in num]
    prev = None if row["boundary_type"] == "first_compaction" else bnds[t - 2][1]
    return {"boundary_id": row["boundary_id"],
            "task": next((e.get("instruction") for e in events
                          if e.get("instruction")), ""),
            "turns": absorbed,
            "prev_summary": prev,
            "recorded_summary": bnds[t - 1][1],
            "n_absorbed_turns": len(absorbed)}


def turns_to_text(turns) -> str:
    """Absorbed turns as the compressor sees them."""
    out = []
    for e in turns:
        if e.get("reasoning"):
            out.append(str(e["reasoning"]))
        if e.get("code"):
            out.append(f"```python\n{e['code']}\n```")
        if e.get("observation"):
            out.append(f"Output:\n{e['observation']}")
    return "\n\n".join(out)


# ----------------------------------------------------------------------
# scoring one candidate summary
# ----------------------------------------------------------------------
def post_context_hash(summary, retained_turn) -> str:
    """Identity of a candidate's POST context, for reuse and drift detection."""
    turn = {"code": retained_turn.get("code") or "",
            "observation": (retained_turn.get("observation") or "")[:4000],
            "reasoning": retained_turn.get("reasoning") or ""}
    return core.sha({"mode": "summary_block", "summary": summary,
                     "preserve": [turn]})


def score_summary(row, events, summary, frozen_pre, rollout_fn, *,
                  n_samples=None, k=K_FIXED, tag="candidate") -> dict:
    """Run POST rollouts for one candidate summary and score it against PRE.

    ``rollout_fn(spec) -> rollout record``; inject ``trace_cc.collect.runner.run_rollout``
    bound to your adapter. ``frozen_pre`` is the boundary's PRE rollouts from the
    frozen collection, reused rather than re-run.
    """
    from ..collect.boundaries import contexts_for_boundary

    ctx = contexts_for_boundary(events, row)
    num = core.steps(events)
    turn = num[row["retained_raw_turn_step"]]
    n = n_samples or row.get("n_samples_per_rendering") or 3

    specs = [{
        "trajectory_id": row["trajectory_id"], "boundary_id": row["boundary_id"],
        "task_id": row["task_id"], "split": row["split"],
        "prefix_codes": ctx["prefix_codes"],
        "replay_identity": ctx["replay_identity"],
        "rendering": "POST", "summary": summary,
        "preserve_turns": [{"code": turn.get("code") or "",
                            "observation": (turn.get("observation") or "")[:4000],
                            "reasoning": turn.get("reasoning") or ""}],
        "context_hash": post_context_hash(summary, turn),
        "sample_index": i, "seed": 1000 + i, "_tag": tag,
    } for i in range(n)]

    post = [rollout_fn(s) for s in specs]
    post = [r for r in post if not r.get("error")]
    if not post or not frozen_pre:
        return {"boundary_id": row["boundary_id"], "arm": tag,
                "error": "no scorable rollouts",
                "n_post": len(post), "n_pre": len(frozen_pre or [])}
    s = score_boundary_union(frozen_pre, post, k)
    return {"boundary_id": row["boundary_id"], "arm": tag,
            "summary_chars": len(summary or ""),
            "n_pre": len(frozen_pre), "n_post": len(post),
            **{f: s[f] for f in ("mean_pre_union_burden", "mean_post_union_burden",
                                 "delta_blocked", "delta_refetch", "delta_union",
                                 "quality")},
            "rollouts": post}


# ----------------------------------------------------------------------
# contrastive pairs and the proposer prompt
# ----------------------------------------------------------------------
def build_pairs(scored_by_boundary) -> list[dict]:
    """Best/worst summary pair per boundary, from candidates scored at it.

    ``scored_by_boundary`` maps boundary_id -> list of score records that each
    carry a ``summary``. Boundaries whose candidates all scored identically are
    dropped: a pair with no contrast teaches nothing.
    """
    pairs = []
    for bid, cands in sorted(scored_by_boundary.items()):
        ok = [c for c in cands if "quality" in c]
        if len(ok) < 2:
            continue
        best = max(ok, key=lambda c: c["quality"])
        worst = min(ok, key=lambda c: c["quality"])
        if best["quality"] == worst["quality"]:
            continue
        pairs.append({"boundary_id": bid,
                      "best": {"summary": best.get("summary", ""),
                               "quality": best["quality"]},
                      "worst": {"summary": worst.get("summary", ""),
                                "quality": worst["quality"]},
                      "contrast": best["quality"] - worst["quality"]})
    return pairs


IMMUTABLE_CONTRACT = """<immutable-contract>
You may rewrite ONLY the eleven policy slots. You may NOT change, reorder or
remove: the input blocks ({{ history }}, {{ prev_summary }}), the nine section
headings or their order and hierarchy, or the Final Deliverable block. Return the
eleven flat keys as JSON, nothing else.
</immutable-contract>"""

#: Ask the proposer to check the policy against the consuming agent's own
#: instructions before writing. Without this, a policy can contradict the
#: environment outright -- one round shipped a rule that Python state does not
#: persist between cells, which that agent's instructions explicitly guarantee it
#: does. It names no instruction, so it says what to CHECK, not what to write.
AUDIT_FIRST = """<audit-first>
Before you write anything, audit the CURRENT policy against
<downstream-agent-contract>. Go through the agent's instructions and ask, for each:

  * does the policy make the summary carry what the agent needs in order to obey
    that instruction, and
  * does any part of the policy state something that instruction contradicts?

The contract describes the environment the summaries are consumed in. A policy
claim about how that environment behaves is either supported by the contract or it
is wrong; do not write one that the contract does not support, and do not carry
one forward from the current policy if the contract contradicts it.

Report what you found. Every candidate must include a `contract_findings` list.
</audit-first>"""

#: Aimed at the summary the compressor emits, not at how tersely the policy is
#: worded. A policy whose own text said "prefer completeness over brevity"
#: produced summaries with a median of 3476 tokens against the base policy's 1023,
#: and was compacted 5.85 times per task against 2.45 -- each compaction another
#: chance to lose something.
SUMMARY_SIZE = """<summary-size-requirement>
Judge your policy by the SUMMARY it will make the compressor emit, not by how
briefly the policy itself is worded. Write as much policy text as the job needs.

The summary replaces the conversation it covers and is re-read at every later step,
so its size is a running cost. It must stay a small fraction of the interaction it
replaces. A summary that keeps growing until it fills the context budget has
defeated its own purpose: the compressor will then be invoked again almost
immediately, and every invocation is another chance to lose something.

So for every line the policy tells the compressor to write, require that some later
step will read that line and act differently for having read it. Concretely:

  * a value a later call will pass as an argument: keep, verbatim;
  * a list: keep only while later steps still iterate it, and replace it with the
    derived result as soon as the derivation is done;
  * how a conclusion was reached: drop once the conclusion itself is recorded;
  * anything already stated in another section: state it once.

Do not write rules of the form "preserve everything", "never condense", "prefer
completeness over brevity", or "retain in full" -- they make the summary grow
without bound.
</summary-size-requirement>"""


def build_proposer_prompt(current_policy, pairs, *, system_excerpt="",
                          round_note="", audit=True, summary_size=True) -> str:
    """Assemble the proposer prompt: preference labels and nothing measured.

    The proposer sees the current policy, the downstream agent's own contract,
    and for each boundary two summaries labelled better and worse. It does NOT
    see the objective, its blocked/refetch decomposition, its measurement window,
    a rate ceiling, per-pair scores, population failure rates, or execution logs.

    Given measurements, a proposer back-fits a causal story to them and writes
    rules justified by that story. In one observed run it concluded that Python
    variables do not persist across cells -- which the agent's instructions
    guarantee they do -- and three of five candidates wrote that into the policy.
    Wrong ideas are filtered downstream by scoring instead.
    """
    out = [IMMUTABLE_CONTRACT, ""]
    out += ["<current-policy>"]
    for slot in PL.POLICY_SLOTS:
        out.append(f"[{slot}]\n{PL.slot_value(current_policy, slot)}")
    out += ["</current-policy>", ""]
    if system_excerpt:
        out += ["<downstream-agent-contract>", system_excerpt,
                "</downstream-agent-contract>", ""]
        if audit:
            out += [AUDIT_FIRST, ""]
    if summary_size:
        out += [SUMMARY_SIZE, ""]
    if round_note:
        out += [f"<round-kind>\n{round_note}\n</round-kind>", ""]

    out += [f'<contrastive-summaries count="{len(pairs)}">', ""]
    for i, p in enumerate(pairs):
        # The preferred summary alternates between the A and B slot, so slot
        # position carries no signal and the proposer cannot anchor on it.
        a_is_best = i % 2 == 0
        a, b = (p["best"], p["worst"]) if a_is_best else (p["worst"], p["best"])
        out.append(f'<contrastive-summary boundary_id="{p["boundary_id"]}">')
        for label, key in (("Task", "task"), ("Previous Summary", "prev_summary"),
                           ("New History / Delta", "delta")):
            if p.get(key):
                out += [f"\n{label}:", "<<<", p[key], ">>>"]
        out += ["\nSummary A:", "<<<", a["summary"], ">>>",
                "\nSummary B:", "<<<", b["summary"], ">>>",
                "\nBehavioral Preference:",
                "A > B" if a_is_best else "B > A",
                "", "</contrastive-summary>", ""]
    out += ["</contrastive-summaries>"]
    return "\n".join(out)


def parse_candidates(raw_candidates) -> tuple[list[dict], list[dict]]:
    """(valid policies, rejections) from proposer output in the flat wire form."""
    good, bad = [], []
    for i, flat in enumerate(raw_candidates or []):
        pol, why = PL.flat_to_policy(flat)
        if pol is None:
            bad.append({"index": i, "reason": why})
            continue
        ok, why = PL.validate_policy(pol)
        if not ok:
            bad.append({"index": i, "reason": why})
            continue
        good.append({"policy": pol, "policy_sha256": PL.policy_sha(pol),
                     "candidate_name": flat.get("candidate_name") or f"c{i + 1}",
                     "intended_change": flat.get("intended_change")})
    return good, bad
