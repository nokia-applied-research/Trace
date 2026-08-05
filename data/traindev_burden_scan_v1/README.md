# Full traindev burden scan — plot-ready tables

Every number here comes from the frozen 590-boundary / 4640-rollout collection in
`../traindev_rollouts_full_v1/`. Nothing was resampled and the verifier is
imported unchanged: `blocked` is AppWorld's own error contract, `refetch` is
`s_i_exact in H_b union delta_<i`, and `union` counts a step once even when it is
both.

`delta = mean(POST) - mean(PRE)`. Positive delta means compression ADDED burden.
PRE is the uncompressed-context control for the same boundary, so the agent's own
instability is differenced out.

## boundary_wide.csv

One row per boundary. Metadata: `boundary_id`, `trajectory_id`, `task_id`,
`cell`, `split`, `difficulty`, `seed`, `outcome_label`, `boundary_type`
(`first_compaction` / `later_compaction`), `pre_construction`,
`compression_index` (1-based t), `n_boundaries_B`, `compression_before_step`,
`n_prefix_steps`, `n_historical_exact`, rollout counts, and per arm
`{pre,post}_mean_valid_actions` and `{pre,post}_task_completed_frac` for the
early-termination check.

Then for each k in 1..5: `{pre,post}_{blocked,refetch,union}_k{k}`,
`delta_{blocked,refetch,union}_k{k}`, `quality_k{k}` (= -delta_union) and
`h_k{k}` (= max(dE,0) + max(dR,0), the clipped badness).

## boundary_long.csv

The same content in long form, one row per (boundary, k, metric), with columns
`k`, `metric`, `pre`, `post`, `delta`. Use this for faceted plots.

## step_level.csv

One row per executed rollout step, capped at 5 per rollout: `rendering`,
`sample_index`, `step_index`, `blocked`, `refetch`, `union`, `error_class`
(refined: 401 split into missing_access_token_param / bad_token_variable /
bad_token_value), `hit_pre_boundary_history`, `hit_current_rollout_prefix`, the
two signatures, and the rollout's `termination_reason` and
`valid_primary_action_count`.

## curves.csv

Aggregate curves. One row per (group, k, metric) with `mean_pre`, `mean_post`,
`mean_delta`, bootstrap `ci_lo` / `ci_hi` (10000 resamples, seed fixed),
`median_delta`, the fractions of boundaries with delta above and below zero, and
`ci_excludes_zero`. Groups are `all`, then each level of `boundary_type`,
`split`, `difficulty`, `outcome_label`, `seed`, and each `compression_index`
with at least 10 boundaries.

## marginal.csv

Per-step marginal effect, i.e. `delta(k) - delta(k-1)`, which isolates the k-th
action rather than the cumulative sum. Grouped by `all` and by `boundary_type`.
This is the table that shows whether an effect is immediate or accumulates.

## error_subtypes.csv

PRE and POST counts per refined blocked class, with the difference and the ratio.

## Caveats to carry into any figure

* Sample counts differ by arm and boundary type: first compactions have 5
  rollouts per rendering, later ones 3. `n_pre_rollouts` / `n_post_rollouts` are
  in the wide table.
* `G` is a SUM over the first min(k, L) actions and is not normalised by L, so a
  rollout that stops early contributes fewer terms. Always plot
  `{pre,post}_mean_valid_actions` or `task_completed_frac` alongside any burden
  comparison, or an early-stopping difference will read as a burden difference.
* `outcome_label` comes from the recorded trajectory outcome. It is descriptive
  here; a paired analysis over the matched cohort found no detectable link
  between burden and trajectory outcome (`../execution_regression_burden_v1/
  paired_analysis.json`).
