# Full AppWorld train+dev W4096 PRE/POST rollout collection

Data collection only. No verifier was redesigned, no AUROC computed, no horizon
selected, no manual causal label consulted, and no sample dropped for looking
anomalous. First and later compactions are tagged so they can never be silently
pooled.

## What is here

Every compaction boundary of every recorded W4096 trajectory in AppWorld
train+dev, with real closed-loop PRE and POST rollouts:

* later compactions: 3 rollouts per rendering, the existing spec
* first compactions: 5 rollouts per rendering, newly added
* every rollout runs at most 5 primary actions, and that single rollout supplies
  all of k = 1..5

## PRE construction differs by boundary type

`later_compaction` uses `previous_summary_plus_raw_suffix`, byte-identical to
the earlier same-base experiment. `first_compaction` uses `full_raw_prefix`: the
complete raw interaction prefix the agent actually saw before the first
compression replacement, with no fabricated previous summary, no truncation to
4096 and no substitute baseline. Both fields are recorded on every boundary and
every rollout as `boundary_type` and `pre_construction`.

POST is always the real summary plus the single retained raw turn.

## Restoration is replay, not a snapshot

Each rollout independently rebuilds a fresh env and re-executes every recorded
code block before the boundary, which also re-establishes the IPython bindings
that `save_state` / `load_state` would drop. `replay_identity` is a hash of the
task, split, boundary step and prefix codes, not an AppWorld snapshot id.

## No teacher forcing

The recorded continuation after the boundary is never read, never shown to the
model and never used to fill a missing action. The sanity file records the one
subtlety worth knowing: the few rollouts whose action sequence matches the
recorded continuation are all in the POST arm, which is the expected direction,
because the recorded continuation was itself generated from the POST context.

## Files

| file | contents |
|---|---|
| `config.json` | every frozen setting, both PRE constructions, restoration method |
| `inventory.json` | tasks, trajectories, boundaries by split, difficulty, seed, outcome |
| `boundaries.jsonl` | one row per boundary with type, construction and all hashes |
| `rollouts.jsonl` | every model output, action, signature, tool call, real result, per-step replay hits and error class |
| `coverage_manifest.json` | per boundary: covered, PRE/POST counts, first flag, reuse, reason |
| `reuse_manifest.jsonl` | every candidate reuse with accept or reject reason |
| `exclusions.jsonl` | every excluded trajectory or boundary with its reason |
| `sanity_examples.txt` | the five pre-run checks in full |
| `completion_summary.json` | final counts against the completion criterion |

## Reproduce

Scoring and admissibility run off the frozen files here, with no environment and no
model:

```bash
python -m trace_cc.collect.checks --data data --collection traindev_rollouts
```

Re-collecting the rollouts themselves needs AppWorld and a served model. The stages
this collection went through were: inventory, build boundaries, reuse what the replay
pilot already covered, run (resumable), sanity, coverage, finalize. `docs/COLLECTION.md`
describes each and the adapter contract; `config.json` here records the exact settings
used.
