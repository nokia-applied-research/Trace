"""The search variable: a compression policy, decomposed out of the base template.

A policy is **eleven editable text slots** and nothing else:

    global_rules                      rules before the format block
    sections.goal                     ... one slot per fixed heading ...
    sections.constraints_preferences
    sections.progress
    sections.done
    sections.in_progress
    sections.blocked
    sections.key_decisions
    sections.next_steps
    sections.critical_context
    closing_rules                     rules after the format block

Everything else is an **immutable contract** the optimizer may not touch: the
input blocks (`{{ history }}`, `{{ prev_summary }}`), the nine heading strings in
their exact order and hierarchy, and the `## Final Deliverable` block. A proposer
that could rewrite those would not be optimising a compression policy, it would
be changing the task.

Two global slots exist rather than one because the base template carries
optimizer-relevant rules in two places. Each slot stays where the base put it;
nothing is merged or moved.

The decomposition is mechanical and reversible: concatenating the fixed literals
with P0's slot values reproduces the base template **byte for byte**, which
``verify_roundtrip`` asserts. That is what makes "edit only the slots" a real
constraint rather than a promise.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..core import sha

#: Optimizer-facing keys -> the literal heading the renderer emits. The proposer
#: fills slots; it never controls a heading.
SECTION_KEYS = ["goal", "constraints_preferences", "progress", "done",
                "in_progress", "blocked", "key_decisions", "next_steps",
                "critical_context"]
HEADING_OF = {"goal": "## Goal",
              "constraints_preferences": "## Constraints & Preferences",
              "progress": "## Progress",
              "done": "### Done",
              "in_progress": "### In Progress",
              "blocked": "### Blocked",
              "key_decisions": "## Key Decisions",
              "next_steps": "## Next Steps",
              "critical_context": "## Critical Context"}
FIXED_HEADINGS = [HEADING_OF[k] for k in SECTION_KEYS]

GLOBAL_SLOTS = ["global_rules", "closing_rules"]
POLICY_SLOTS = ["global_rules"] + [f"sections.{k}" for k in SECTION_KEYS] \
               + ["closing_rules"]

#: Wire format for LLM proposers: eleven FLAT keys instead of a nested
#: ``sections`` object. The nested shape produced malformed JSON in 3 of 5
#: observed attempts (a dropped closing brace each time). The mapping is fixed,
#: lossless and one-to-one, so the search variable is unchanged.
FLAT_KEYS = ["global_rules"] + SECTION_KEYS + ["closing_rules"]
#: Audit-only fields a candidate may carry. These never reach the compressor.
FLAT_AUDIT_KEYS = {"intended_change", "candidate_name"}

_P0_START = "Update the existing structured summary with new information. RULES:"
_POST_START = "Use this EXACT format:"
_CLOSING_START = "Keep each section concise."

#: Immutable block that may be present in a deployed base. It sits between
#: ``## Next Steps`` and ``## Critical Context``, so unless it is recognised as a
#: fixed span it would fall inside the ``sections.next_steps`` slot and become
#: editable -- the one thing it must never be.
_CONTRACT_HEADING = "## Final Deliverable"

_MISSING = object()


def _peel(text: str) -> tuple[str, str]:
    """(content, trailing whitespace), so separators stay in the fixed spans."""
    c = text.rstrip()
    return c, text[len(c):]


# ----------------------------------------------------------------------
# base template io
# ----------------------------------------------------------------------
def base_update_text(base_dir="data/compression_policy_base") -> str:
    return (Path(base_dir) / "update_summary.jinja").read_text()


def final_deliverable_block(base_dir="data/compression_policy_base") -> str:
    """The immutable ``## Final Deliverable`` block, if the base ships one."""
    p = Path(base_dir) / "final_deliverable.immutable.md"
    return p.read_text() if p.exists() else ""


def final_deliverable_lines(base_text: str) -> set[str]:
    """Stripped lines of an in-place contract block, for the fixed-span audit."""
    i = base_text.find(_CONTRACT_HEADING)
    if i == -1:
        return set()
    end = base_text.find(HEADING_OF["critical_context"], i)
    seg = base_text[i:end if end != -1 else len(base_text)]
    return {ln.strip() for ln in seg.splitlines() if ln.strip()}


def _spans(base_text: str):
    """Shared span geometry, so decomposition and extraction cannot diverge.

    Yields ``(section_key, heading, lead_newlines, slot_text, trailing)`` per
    section, plus the surrounding anchors. Any immutable contract block found
    inside a section body is split off and returned as part of ``trailing``, so it
    stays a fixed literal.
    """
    b = base_text
    i_rules, i_fmt = b.index(_P0_START), b.index(_POST_START)
    i_close = b.index(_CLOSING_START)
    heads = [(k, HEADING_OF[k], b.index(HEADING_OF[k], i_fmt)) for k in SECTION_KEYS]
    if [p for _, _, p in heads] != sorted(p for _, _, p in heads):
        raise ValueError("base template headings are not in the expected order")

    rows = []
    for idx, (k, h, p) in enumerate(heads):
        end = heads[idx + 1][2] if idx + 1 < len(heads) else i_close
        body = b[p + len(h):end]
        lead = body[:len(body) - len(body.lstrip("\n"))]
        rest = body[len(lead):]
        # keep an immutable contract block out of the editable slot
        cut = rest.find(_CONTRACT_HEADING)
        frozen = ""
        if cut != -1:
            frozen, rest = rest[cut:], rest[:cut]
        content, ws = _peel(rest)
        rows.append((k, h, lead, content, ws + frozen))
    return i_rules, i_fmt, i_close, heads, rows


def decompose_base(base_text: str):
    """Mechanically split the base into ordered fixed literals and policy slots.

    Returns a list of ``("fixed", literal)`` and ``("slot", slot_name)`` in base
    order. Concatenating the literals with P0's slot values reproduces the base
    exactly. A reordered base template raises rather than yielding a silently
    wrong slot map.
    """
    b = base_text
    i_rules, i_fmt, i_close, heads, rows = _spans(b)

    parts = [("fixed", b[:i_rules])]
    _, ws = _peel(b[i_rules:i_fmt])
    parts += [("slot", "global_rules"), ("fixed", ws + b[i_fmt:heads[0][2]])]
    for k, h, lead, _content, trailing in rows:
        parts += [("fixed", h + lead), ("slot", f"sections.{k}"), ("fixed", trailing)]
    _, ws = _peel(b[i_close:])
    parts += [("slot", "closing_rules"), ("fixed", ws)]
    return parts


def extract_p0(base_text: str) -> dict:
    """P0: the policy whose slots hold the base template's own text.

    The optimisation starting point, and the control arm every candidate is
    scored against.
    """
    b = base_text
    i_rules, i_fmt, i_close, _heads, rows = _spans(b)
    return {"global_rules": _peel(b[i_rules:i_fmt])[0],
            "sections": {k: content for k, _h, _l, content, _t in rows},
            "closing_rules": _peel(b[i_close:])[0]}


# ----------------------------------------------------------------------
# slot access, validation, hashing
# ----------------------------------------------------------------------
def slot_raw(policy: dict, slot: str):
    """The raw value, so type validation can see ``null`` / ``false`` / ``0``.

    ``slot_value`` coerces falsey values to ``""`` for rendering, which would let
    a non-string slip past a string check.
    """
    if slot.startswith("sections."):
        sec = policy.get("sections")
        if not isinstance(sec, dict):
            return _MISSING
        return sec.get(slot.split(".", 1)[1], _MISSING)
    return policy.get(slot, _MISSING)


def slot_value(policy: dict, slot: str) -> str:
    """Render-time accessor. Only call on a policy that passed validation."""
    v = slot_raw(policy, slot)
    return v if isinstance(v, str) else ""


def validate_policy(policy: dict) -> tuple[bool, str]:
    """(ok, reason). Structural only -- no judgement about policy content."""
    if not isinstance(policy, dict):
        return False, "policy_is_not_an_object"
    for slot in POLICY_SLOTS:
        v = slot_raw(policy, slot)
        if v is _MISSING:
            return False, f"missing_slot:{slot}"
        if not isinstance(v, str):
            return False, f"slot_is_not_a_string:{slot}"
    if not any(slot_value(policy, s).strip() for s in POLICY_SLOTS):
        return False, "all_slots_empty"
    extra = set(policy) - {"global_rules", "closing_rules", "sections"}
    if extra:
        return False, f"unexpected_top_level_keys:{sorted(extra)}"
    return True, "ok"


def flat_to_policy(flat: dict) -> tuple[dict | None, str]:
    """Rebuild the structured policy from the eleven-flat-key wire form.

    Mechanical only: the result is handed to ``validate_policy`` for checking.
    """
    if not isinstance(flat, dict):
        return None, "candidate_is_not_an_object"
    missing = [k for k in FLAT_KEYS if k not in flat]
    extra = [k for k in flat if k not in FLAT_KEYS and k not in FLAT_AUDIT_KEYS]
    if missing:
        return None, f"missing_keys:{missing}"
    if extra:
        return None, f"unexpected_keys:{extra}"
    return {"global_rules": flat["global_rules"],
            "closing_rules": flat["closing_rules"],
            "sections": {k: flat[k] for k in SECTION_KEYS}}, "ok"


def policy_sha(policy: dict) -> str:
    return sha(json.dumps(policy, sort_keys=True, ensure_ascii=False))


# ----------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------
def build_update_template(policy: dict, base_text: str) -> str:
    """Assemble the compressor template for a policy.

    The harness emits every fixed literal, including all nine headings in their
    fixed order; policy text only ever lands inside a slot. Each slot value is
    wrapped in a Jinja ``{% raw %}`` block so it is emitted literally and can
    never be interpreted as template syntax -- a policy containing ``{{`` or
    ``{%`` is text, not code.

    Note the output is a template *carrying raw wrappers*, so it is not literally
    the base source. What holds is that rendering it with P0 produces a
    compressor input byte-identical to rendering the base template with the same
    inputs (``verify_roundtrip``).
    """
    parts = decompose_base(base_text)
    out = []
    for i, (kind, val) in enumerate(parts):
        if kind == "fixed":
            out.append(val)
            continue
        v = slot_value(policy, val)
        out.append("{% raw %}" + v + "{% endraw %}")
        # The base leaves sections.progress empty, so the separator it implies is
        # empty too. A policy that fills such a slot would otherwise run straight
        # into the next heading and pull it off the start of its line. Emit a
        # newline only when needed, which keeps P0's rendering byte-identical.
        if v.strip() and not v.endswith("\n"):
            nxt = next((p[1] for p in parts[i + 1:] if p[0] == "fixed"), "")
            if not nxt.startswith("\n"):
                out.append("\n")
    return "".join(out)


def render_update(policy: dict, base_text: str, prev_summary: str,
                  history: str) -> str:
    """Render the compressor message exactly as the harness does.

    Plain ``jinja2.Template(...)`` with default settings is used deliberately,
    because that is how the harness calls it and the default
    ``keep_trailing_newline=False`` strips one trailing newline. A differently
    configured Environment diverges by that newline.
    """
    import jinja2
    return jinja2.Template(build_update_template(policy, base_text)).render(
        history=history, prev_summary=prev_summary)


def add_contract(base_text: str, block: str) -> str:
    """Insert the immutable ``## Final Deliverable`` block before Critical Context.

    Kept separate from the slot machinery on purpose: if the block were part of
    the decomposed base it would fall inside the ``sections.next_steps`` span and
    become editable, which is exactly what it must not be.
    """
    if not block.strip() or "## Final Deliverable" in base_text:
        return base_text
    anchor = HEADING_OF["critical_context"]
    i = base_text.index(anchor)
    return base_text[:i] + block.rstrip("\n") + "\n\n" + base_text[i:]


# ----------------------------------------------------------------------
# self-checks
# ----------------------------------------------------------------------
def verify_roundtrip(base_text: str) -> dict:
    """Assert the decomposition is lossless and the slot map is complete.

    Three properties:
      1. fixed literals + P0 slot values reproduce the base byte for byte;
      2. rendering the assembled template with P0 equals rendering the base
         template itself, for the same inputs;
      3. no fixed span hides an optimizer-relevant instruction -- if it did, that
         instruction would be unreachable by the optimizer while still shaping
         the compressor.
    """
    p0 = extract_p0(base_text)
    parts = decompose_base(base_text)
    rebuilt = "".join(v if k == "fixed" else slot_value(p0, v) for k, v in parts)
    allowed = {"<conversation>", "{{ history }}", "</conversation>",
               "<previous-summary>", "{{ prev_summary }}", "</previous-summary>",
               "The messages above are NEW conversation messages to incorporate "
               "into the existing summary provided in <previous-summary> tags.",
               _POST_START} | set(FIXED_HEADINGS)
    # The contract block is frozen ON PURPOSE, so it is reported separately rather
    # than counted as an instruction the optimizer cannot reach by accident.
    contract = final_deliverable_lines(base_text)
    leaked, frozen_contract = [], []
    for k, v in parts:
        if k != "fixed":
            continue
        for ln in v.splitlines():
            s = ln.strip()
            if not s or s in allowed:
                continue
            (frozen_contract if s in contract else leaked).append(s)

    rep = {"base_sha256": sha(base_text),
           "byte_identical_roundtrip": rebuilt == base_text,
           "n_slots": len(POLICY_SLOTS),
           "p0_policy_sha256": policy_sha(p0),
           "immutable_contract_lines": frozen_contract,
           "fixed_span_leaks": leaked}
    try:
        import jinja2  # noqa: F401
        hist, prev = "H", "P"
        a = render_update(p0, base_text, prev, hist)
        b = __import__("jinja2").Template(base_text).render(
            history=hist, prev_summary=prev)
        rep["render_matches_base_template"] = (a == b)
    except ImportError:
        rep["render_matches_base_template"] = None   # jinja2 not installed
    rep["ok"] = bool(rep["byte_identical_roundtrip"] and not leaked
                     and rep["render_matches_base_template"] is not False)
    return rep
