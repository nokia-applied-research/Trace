# Multi-step rollout replay pilot

## The one question

From the same AppWorld execution state, does replacing the pre-compaction
context (PRE) with the post-compaction context (POST) make a frozen agent
re-issue previously executed actions more often over the next k = 1..5 real
closed-loop actions?

Nothing else is studied here. There is no API-specific recipe detector, no LLM
judge, no embedding, no hand-written semantic rule, no sequence edit distance,
no teacher forcing, and trajectory reward is never used as a scoring signal.

## Environment restoration is replay, not a snapshot

AppWorld ships `save_state` / `load_state`, and they are deliberately not used.
They snapshot only the app databases, not the IPython variables the agent's own
code bound, and this corpus's failures turn on exactly those live bindings.
`load_state` additionally calls `AppWorld.close_all()`, a process-global side
effect, and every recorded task dump has an empty `checkpoints/` directory, so
there is nothing to load.

Instead each rollout independently constructs a fresh env and re-executes every
recorded code block before the boundary with no LLM in the loop. This is more
faithful, because re-running the real code re-binds the variables a DB snapshot
would drop. Prefix replay was previously verified byte-identical on 8/8
boundaries and score-exact on 294/294 trajectories.

`environment_snapshot_id` in the artifacts is therefore a **replay identity**,
`sha256(task_id, split, boundary step, prefix codes)`, not an AppWorld snapshot.

## Closed loop, no teacher forcing

Each rollout: restore by replay, load PRE or POST, ask the frozen agent for an
action, execute it on the real AppWorld tool, feed the real observation back,
repeat up to 5 executed actions. The recorded continuation after the boundary is
never read, never shown to the model, and never used to fill in a missing
action. One 5-action rollout supplies all five horizon prefixes; horizons are
not resampled separately.

## Files

| file | contents |
|---|---|
| `config.json` | every frozen setting, all hashes, the exclusion tally |
| `cohort.json` | the 24 + 24 trajectories and how labels may be used |
| `boundaries.jsonl` | one row per included boundary with both context hashes |
| `exclusions.jsonl` | every excluded boundary or trajectory with its reason |
| `rollouts.jsonl` | one row per rollout: every model turn, action, signature, real tool result |
| `boundary_scores.jsonl` | per-boundary counts by rollout and k, V_exact, V_function |
| `trajectory_scores.jsonl` | all four aggregations per family and horizon |
| `horizon_summary.json` | medians, bootstrap CIs, AUROC, matched pairs, termination |
| `known_case_scores.json` | construct check against the manual causal labels |
| `sanity_examples.txt` | the six pre-run checks, in full |
| `horizon_auroc.pdf` | AUROC vs horizon, exact primary and function auxiliary |
| `horizon_median_difference.pdf` | failure minus control median vs horizon |

## Reproduce

Scoring and admissibility run off the frozen files here, with no environment and no
model:

```bash
python -m trace_cc.collect.checks --data data --collection rollout_replay_pilot
```

Re-collecting the rollouts themselves needs AppWorld and a served model; the stages
(build boundaries, run, score, sanity, analyze) and the adapter contract are in
`docs/COLLECTION.md`. `config.json` here records the exact settings this collection
was run with.

## Reading the result honestly

A lower POST replay count only means something if POST is not simply
terminating earlier, so the mean valid action count and the full termination
breakdown are reported for both renderings alongside every horizon.

`max_v_exact` was fixed as the primary trajectory metric before any result was
seen. The other three aggregations are saved for completeness and must not be
promoted after the fact, and no "best k" is selected.
