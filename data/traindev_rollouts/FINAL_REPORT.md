# Phase A FINAL REPORT — full AppWorld W4096 train+dev rollout coverage

Data collection only. No verifier redesigned, no AUROC computed, no horizon
selected, no manual causal label consulted, no sample dropped for looking odd.

## 1. Inventory

| quantity | value |
|---|---|
| tasks | 147 |
| trajectories | 294 |
| compaction boundaries | 590 |
| first-compaction boundaries | 275 |
| later-compaction boundaries | 315 |
| trajectories with no compaction | 19 |

By split: {'train': 180, 'dev': 114} · by difficulty: {'easy': 132, 'med': 120, 'hard': 42} · by seed:
{'s1': 147, 's2': 147} · by outcome: {'pass': 233, 'contract_only': 31, 'exec_failure': 30}

Boundaries by split {'train': 369, 'dev': 221}, by difficulty
{'easy': 206, 'med': 231, 'hard': 153}, by outcome {'pass': 417, 'contract_only': 60, 'exec_failure': 113}.
Compaction-count distribution {'0': 19, '1': 112, '2': 89, '3': 37, '4': 18, '5': 5, '6': 9, '7': 3, '8': 1, '9': 1}.

## 2. Coverage

**590/590 = 100.0%.**
First compactions 275/275, later compactions
315/315. A boundary counts as covered only when both
renderings reach their required sample count: 5 per rendering for first
compactions, 3 for later ones.

## 3-6. Trajectories, boundaries, first, later

294 trajectories · 590 boundaries ·
275 first · 315 later.

## 7-9. Rollouts

| | count |
|---|---|
| valid rollouts | 4640 |
| newly run | 3740 |
| reused from the replay pilot | 900 |
| errored (kept in the file, not deleted) | 1 |
| reuse candidates examined | 900 |
| reuse rejected | 0 |

By boundary type and arm: {'later_compaction/PRE': 945, 'later_compaction/POST': 945, 'first_compaction/POST': 1375, 'first_compaction/PRE': 1375}

Steps executed 20133, of which 1379 were blocked or
errored under the frozen AppWorld contract. Mean valid actions
{'PRE': 4.319, 'POST': 4.359}. Terminations {'reached_max_actions': 3153, 'task_completed': 1477, 'no_valid_tool_call': 10}.

## 10. Exclusions

19 trajectories excluded, all for the same reason:
{'no_compaction_event': 19}. These have no compaction event at all, so they
contain no boundary to roll out. Zero boundaries were excluded for any other
reason, and zero rollouts were discarded.

The one errored rollout (`openclaw_inj_easy_s2::68ee2c9_3#t3` PRE sample 2,
`Parser stack overflowed - Python source too complex to parse`) is retained in
`rollouts.jsonl`; the sample was re-run to fill coverage rather than dropped.

## 11. First-compaction PRE construction check

10/10 sampled first boundaries pass, **0 fabricated previous summaries**. For
each: PRE covers steps 1..b-1, i.e. the complete raw prefix; the PRE spec's
summary field is `None` so no HISTORY_SUMMARY block is emitted at all; POST is
the real first summary; the retained turn is step b-1.

## 12. Later-compaction construction check

10/10 sampled later boundaries are **byte-identical** to the earlier same-base
experiment on all four hashes: pre_context_hash, post_context_hash,
replay_identity and historical_action_set_hash, plus the same retained-turn
step. 150 boundaries are shared with that experiment and all 900 of its rollouts
were accepted for reuse with **zero** hash mismatches.

## 13. Replay consistency and contamination

10/10 sampled boundaries: all six or ten rollouts produce byte-identical
replayed prefix observations and an identical env interaction count, so they
start from the same state and do not contaminate each other. Isolation is
structural: one fresh env with a unique experiment_name per rollout, one rollout
per process, `env.close()` at the end. Live bindings are re-established by
construction because restoration re-executes the recorded code rather than
loading a database snapshot.

No teacher forcing: `prefix_codes` contains only steps strictly before the
boundary, no code path reads recorded post-boundary content, and
`forced_first_action` is never used. 4 of 92 sampled rollouts happen to match
the recorded continuation, **all in the POST arm** — the expected direction,
since the recorded continuation was itself generated from the POST context, so
POST resampling has it as a natural high-probability mode. PRE matched it 0
times.

## 14. Artifacts

`data/traindev_rollouts/` — `config.json`, `inventory.json`, `boundaries.jsonl`,
`rollouts.jsonl` (~45 MB, every model output, action, signature, tool call, real
result, per-step blocked/error class and replay hits), `coverage_manifest.json`,
`reuse_manifest.jsonl`, `exclusions.jsonl`, `sanity_examples.txt`,
`completion_summary.json`, `README.md`, this report.

The scoring and admissibility code that reads them is `trace_cc.verifier`,
`trace_cc.collect.boundaries` and `trace_cc.collect.checks`.

Artifact hashes: {
 "boundaries.jsonl": "2059372ae342f28eae40e6c2e123f159376b9870bb66ffb5dd76c45601d2ecea",
 "inventory.json": "65c01bdfaca05355ec172234e0e7619cc081812d299aeff4ec351f73584d3e15",
 "coverage_manifest.json": "d329dc239c296b01c2e20f2b78b7652ea3f3bdf26b7e12e171880b8ed98dde93",
 "config.json": "2d47eaf79c3779918f8cb0aed294ea736b53a830e551f16a1e984be92d9c2ff1"
}

## 15. Phase A commit

Recorded in the commit that adds this file; parent commit `c3e2e71a0d5dae2b59a290a461090aa729717a51`.

## Completion criterion

Met. Every recoverable W4096 compaction boundary in train+dev has real
closed-loop rollouts, later boundaries at least 3 per rendering, first
boundaries 5 per rendering, each at most 5 primary actions.
