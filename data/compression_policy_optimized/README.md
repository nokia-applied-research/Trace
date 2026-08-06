# `compression_policy_optimized/` — the optimized policy

The five policies the proposer produced from `../compression_policy_base/`, plus
the exact prompt it was given. They are here so that the optimizer's output can be
read, re-rendered and re-scored without running the loop.

## Files

| file | what it is |
| --- | --- |
| `candidate_1.json` … `candidate_5.json` | the five policies, as the eleven editable slots (`global_rules`, `sections`, `closing_rules`) |
| `manifest.json` | per candidate: policy sha256, rendered length, and the audit findings the proposer reported |
| `proposer_prompt.txt` | the prompt with the twelve evidence examples collapsed to a skeleton — read this one |
| `proposer_prompt.full.txt` | the byte-exact prompt that was sent, evidence included (312 KB) |

Each file holds a policy in the shape `extract_p0` returns, so it goes straight into
the renderer, and the hashes in `manifest.json` are reproducible from this repo:

```python
import json
from trace_cc.optimize import policy as PL

base = PL.base_update_text()
cand = json.load(open("data/compression_policy_optimized/candidate_1.json"))
assert PL.validate_policy(cand)[0]
PL.policy_sha(cand)                          # matches manifest.json
PL.build_update_template(cand, base)         # the deployable template
```

Because the decomposition roundtrips byte for byte against
`../compression_policy_base/update_summary.jinja`, a candidate differs from the base
in the eleven slots and nowhere else. `candidate_1` is the one taken to the
end-to-end runs.

## How to read the prompt

`proposer_prompt.txt` is what `loop.build_proposer_prompt` assembles:

- `<immutable-contract>` — what may and may not be edited.
- `<current-policy>` — the eleven slots as they stand.
- `<downstream-agent-contract>` — the consuming agent's own operating instructions,
  quoted verbatim. This is the environment the summaries are read in.
- `<audit-first>` — check the policy against those instructions before writing, and
  report what you found. Every candidate must return `contract_findings`, which is
  what `manifest.json` records.
- `<summary-size-requirement>` — judge the policy by the summary it makes the
  compressor emit, not by how briefly the policy is worded. The summary is re-read
  at every later step, so its size is a running cost.
- `<round-kind>` — how to read the evidence, and what is deliberately hidden.
- `<contrastive-summaries>` — twelve boundaries. Per boundary: the task, the
  previous summary, the turns being absorbed, and two summaries of the same state
  labelled `A > B` or `B > A`. The preferred side alternates between the A and B
  slot, six each way, so slot position carries no signal.

Nothing measured reaches the proposer: no objective, no blocked/refetch split, no
scores, no failure-rate statistics. `tests/test_optimize.py` asserts this both on
the generated prompt and on the signature of the function that builds it.

The audit findings are the proposer's own report, not a score. Candidates are ranked
only by the verifier: screened on held-out boundaries by `select.dev_selection`,
then promoted only by `select.dev_selection_e2e` — pass^2 on the dev split, run end
to end twice, where a task counts only if it passes in both runs.
