# Collecting new rollouts

You do **not** need this to reproduce any published result. `data/` already
contains the full cohort, and `docs/REPRODUCIBILITY.md` shows how to verify it.

Read this only if you want to run new closed-loop rollouts: a different model, a
different window budget, or a different compression policy.

## The honest caveat, first

The frozen rollouts were collected with the research harness this project was
extracted from. That harness is **not** required here and is **not**
redistributed. `trace_cc.collect.runner` implements the same protocol against a small
adapter interface, but prompt assembly and tool-call formatting differ between
harnesses.

Therefore: rollouts you collect form a **new cohort**. Do not merge them into
`traindev_rollouts_full_v1` and treat the union as one sample — the two would
differ in prompt scaffolding as well as in whatever you meant to vary, and the
comparison would confound them.

What *is* portable, and hash-verified, is everything upstream and downstream of
the model call: boundary construction, the PRE/POST context definitions, the
blocked/refetch contract, and every analysis.

## Setup

```bash
pip install -r requirements-collect.txt
appworld install
appworld download data
```

## What you need beyond this repository

Recorded agent trajectories containing compaction events, laid out as
`<cell>/trajectories/<task_id>.json`, where each file has an `events` list whose
entries are either executed steps (`step`, `code`, `observation`, `reasoning`) or
compaction events (`compression_before_step`, `summary`).

`data/` ships the *derived* boundaries and rollouts, not these source
trajectories. Without them you can still re-run every analysis, but you cannot
construct new boundaries.

## Constructing boundaries

Pure Python, no AppWorld needed:

```python
from trace_cc.collect import boundaries as B
from trace_cc.collect.runner import load_events

events = load_events("<trajectories>/_ext", "openclaw_inj_easy_s1::07b42fd_1")
rows, excluded = B.build_for_trajectory(
    "openclaw_inj_easy_s1::07b42fd_1", events, split="train")
```

Verify against the shipped cohort before trusting your loader — all four identity
hashes must match for all 590 boundaries:

```python
rep = B.verify_against("data/traindev_rollouts_full_v1/boundaries.jsonl", load)
assert rep["ok"], rep["mismatches"][:5]
```

## Running rollouts

```python
from trace_cc.collect.runner import run_rollout, specs_for_boundary, append_rollout

for spec in specs_for_boundary(row, events):
    rec = run_rollout(spec, adapter_factory=my_adapter_factory)
    append_rollout("results/new_rollouts.jsonl", rec)
```

Rollouts are appended one at a time so an interrupted run resumes rather than
restarting. `already_done(path)` returns the identities already recorded — but
reuse is only legitimate if `context_hash` still matches, exactly as the original
900 reused rollouts were validated.

### The adapter contract

`adapter_factory(env, seed)` must return an object with four methods
(`trace_cc/collect/runner.py::AgentAdapter`):

| method | must do |
|---|---|
| `build_initial_prompt(env, task_id)` | the prompt for a fresh task, before any history |
| `install_context(initial_prompt, summary, preserve_turns)` | seed the conversation with the summary block and the preserved turns |
| `next_action()` | return `(code, raw_response)`; `None` code ends the rollout |
| `record_observation(observation)` | append the environment's real reply |

The one rule that matters: `preserve_turns` items
(`{"code", "observation", "reasoning"}`) must be installed as **genuine
assistant/tool turns**, not flattened into prose. Flattening changes what the
agent sees and silently breaks comparability with the frozen data.

## Then check admissibility

Never analyse a collection that has not passed these:

```bash
python -m trace_cc.collect.checks --data <dir> --collection <name> \
    --trajectories <trajectories>/_ext --out results/checks.json
```

Seven checks: both arms present, context identity, same replayed state, no
teacher forcing, refetch flags agree with recomputation, comparable early
termination, and blocked flags matching the contract. On the frozen data all pass
(the teacher-forcing check reports a rate for judgement rather than auto-passing;
see `docs/PROTOCOL.md`).

## Cost

The frozen cohort was 4 640 rollouts: 590 boundaries × 2 arms × 5 or 3 samples,
each replaying a code prefix and then running up to 5 model calls. Budget for
hours of wall time and a substantial number of model calls, and collect
incrementally.
