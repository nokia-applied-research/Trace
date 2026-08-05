# Protocol

Every quantity is defined against the recorded trajectory that produced the
compaction, not against a reference summary or an absolute quality scale. A
boundary's score is therefore only meaningful paired: it is the difference between
two renderings of one state, never a property of a summary on its own.

## The object under study

A long-horizon agent solving an AppWorld task executes Python cells against a
live environment. When its context grows past a window budget (4096 tokens in
this cohort), the harness **compacts**: it replaces the raw history with a
generated summary, keeping the last turn verbatim (`preserve_last_k_turns = 1`).

A **boundary** is one such compaction event, identified as
`<cell>::<task_id>#t<index>`, e.g. `openclaw_inj_easy_s1::07b42fd_1#t1`.

## Boundary arithmetic

This is small, load-bearing, and easy to get wrong — misreading it once produced
two spurious causal labels that had to be retracted.

For a compaction firing before step `N`:

- it **absorbs** steps up to `N-2` into the summary,
- it **retains** step `N-1` as a raw turn,
- for the *t*-th compaction with *t* ≥ 2, the absorbed range starts at the turn
  the *previous* compaction had retained, because that turn is now folded in.

Implemented in `trace_cc.core.absorbed_range` / `retained_turn`, tested in
`tests/test_core.py::test_absorbed_range_and_retained_turn`.

## The two arms

Each boundary defines two renderings of the **same execution state**:

| Arm | Content | Role |
|---|---|---|
| **PRE** | first compaction: the full raw prefix. Later compaction: the *previous real* summary plus the raw suffix. | control |
| **POST** | the real recorded summary plus the single retained raw turn | treatment |

For later boundaries the previous summary is the one the agent genuinely
received. **No previous summary is ever fabricated** — synthesising one would
compare a real compressor against an artificial one and the difference would be
uninterpretable.

Both arms are hashed (`pre_context_hash`, `post_context_hash`) over the exact
structure shown to the model, including the 4000-character observation
truncation. Those hashes are what license rollout reuse across runs: a rollout is
reusable only if its `context_hash` still matches.

## One rollout

1. Open a **fresh** AppWorld environment for the task.
2. Restore the pre-compaction state by executing the recorded code prefix, with
   **no model in the loop**.
3. Install exactly one context, PRE or POST.
4. Free-run at most **5 primary actions**, recording every real environment
   observation.

Sampling: 5 samples per arm at first-compaction boundaries, 3 at later ones.

### Why deterministic replay and not a snapshot

AppWorld's own `save_state` / `load_state` does not round-trip the API server
state, so a restored snapshot is not the state the agent was actually in.
Re-executing the recorded prefix does reach that state, and it is verifiable:
`replay_identity = sha256(task, split, boundary_step, prefix_codes)`. Both arms of
a boundary must carry the identical `replay_identity`, checked by
`trace_cc.collect.checks::replay_identity`.

The cost is honest: replay is slower, and a prefix that has become
non-deterministic would surface as a divergence rather than silently corrupting
the state.

### No teacher forcing

The recorded continuation after the boundary is never read, never shown to the
model, and never used to fill a missing action.

`trace_cc.collect.checks` reports the rate at which an executed action happens to
equal a recorded future action — 11.8% on the frozen data. Some agreement is
expected, since the correct next API call is often unique and both arms
rediscover it; a leak would show a rate near 100%. The check reports the rate for
judgement rather than auto-passing.

## What counts as a bad action

### blocked

AppWorld's **own structured return contract**, not a heuristic and not an LLM
judge. `AppWorld.execute` returns a message starting with exactly
`"Execution failed. Traceback:\n"` for every failed execution — unsafe-syntax
guard, syntax error, timeout, runtime exception — and HTTP API failures are folded
into that traceback (`add_http_exception_message=True`). Empty code returns
exactly `"No code available to execute."`.

Consequences worth stating: the word "error" appearing in ordinary stdout does
**not** count, and the 4000-character truncation cannot affect detection because
the contract prefix sits at the start of the observation.

### refetch

An action whose exact signature is in `H_b ∪ Δ_<i`: already executed before the
boundary, or already executed earlier in this same rollout. So intra-rollout
loops count too.

Signatures are `app.api(canonicalised args)`, with positional arguments kept in
order and keyword arguments sorted, so `f(b=2, a=1)` and `f(a=1, b=2)` are the
same action. Variables are **not** collapsed to placeholders: `f(x)` and `f(y)`
are different actions.

There is no whitelist of "reasonable" repeats and no exploration/exploitation
distinction. Legitimate pagination therefore counts as a refetch — accepted
deliberately, because it applies equally to both arms and differences out.

## The two burden formulations

Both are frozen and both ship, because conflating them silently changes what a
number means.

**Two-channel clipped burden** `h`, reported per boundary as `h_k{k}` in the scan
tables:

```
dE_b(k) = mean E(POST, k) − mean E(PRE, k)
dR_b(k) = mean R(POST, k) − mean R(PRE, k)
h_b(k)  = max(dE_b(k), 0) + max(dR_b(k), 0)
```

The clipping is the point: an improvement in one channel must never cancel a
regression in the other, so a policy cannot look good by trading errors for
refetches.

**Union burden** `G` and quality `Q` (used by the scan and the policy
optimisation): a step counts **once** if it was blocked *or* a refetch, and
`Q = −Δ_union`, so higher is better. This is the objective a compression policy
can actually reduce; `h` can be lowered by trading an error for a refetch.

One further difference, tested explicitly: `counts()` (for `h`) re-derives
blocked from the raw observation, while `burden()` (for `G`) trusts the
`is_error` flag the collector stored. The stored flags are verified against the
contract by `trace_cc.collect.checks::blocked_contract`.

## Deliberately not used

Sequence distance, PRE/POST action agreement, and divergence between the two arms'
action sequences. POST *should* differ from PRE, because the agent is unstable run
to run, so divergence measures instability rather than harm. Only the two
directional channels count.

## Guardrail for causal claims

Manual causal annotation (`data/causal_annotation/`) treats a summary defect as
*causal* only when all four hold:

1. the state in question existed and was correct pre-compaction,
2. the summary lost or corrupted it,
3. post-compaction actions actually **used** the corrupted state,
4. that use entered a failed task requirement directly.

Effect types: **LATENT** (defect present, nothing downstream read it),
**EXECUTION_TAX** (forced extra actions), **STATE_CORRUPTION** (wrong state
propagated into a failed requirement).

Passing with full context is **not** treated as proof of compression-induced
failure. That test cannot distinguish state loss from ordinary agent instability,
so the four-part chain is required instead.

These labels are documentation of mechanisms, kept separate from the verifier: they
never choose `k`, set a weight, or adjust the blocked/refetch definitions.
