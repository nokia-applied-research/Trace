# Reproducibility

What is guaranteed, what is not, and how to check rather than trust.

## Verified by `tests/test_reproduction.py`

Run it (~5 minutes, needs only matplotlib-free stdlib):

```bash
python tests/test_reproduction.py
```

| assertion | result |
|---|---|
| `trace_cc.scan` regenerates all six frozen CSVs, compared by **sha256** | identical |
| scan headline (5 horizons × 3 metrics, means **and** bootstrap CIs) | identical to 1e-12 |
| both channels positive with CI excluding zero at every horizon | holds |
| collection admissibility checks on the frozen data | all pass |
| exported historical action sets match their recorded hashes | 590/590 |

The optimizer has its own suite (`python tests/test_optimize.py`, 26 tests): the
base-policy decomposition roundtrips byte for byte, policy text cannot be executed
as template syntax, the immutable contract block never becomes an editable slot,
stratified selection reproduces the population failure mix, and candidate selection
refuses to promote a non-winner.

Boundary reconstruction is verified separately, because it needs the original
recorded trajectories which are not shipped:

```bash
python -c "
import json; from pathlib import Path
from trace_cc.collect import boundaries as B
EXT = Path('<trajectories>/_ext')
load = lambda tid: (lambda p: json.loads(p.read_text())['events'] if p.exists() else None)(
    EXT / tid.split('::')[0] / 'trajectories' / (tid.split('::')[1] + '.json'))
print(B.verify_against('data/traindev_rollouts_full_v1/boundaries.jsonl', load)['ok'])"
```

Result on the source checkout: 590/590 boundaries rebuilt, **0 mismatches**
across `replay_identity`, `pre_context_hash`, `post_context_hash` and
`historical_action_set_hash`.

## Why the numbers are deterministic

- **No NumPy, SciPy or pandas.** Every statistic is plain Python, so nothing
  shifts with a BLAS build or a library upgrade.
- **Fixed bootstrap seed** (`BOOTSTRAP_SEED = 20260803`) with a fixed resampling
  order, so CIs are reproducible bit for bit, not merely close.
- **Signature functions reproduced verbatim.** `canon` and `sigs` are copied
  character for character from the original research code. They are not tidied up:
  every hash and score in `data/` was computed with exactly that text.

One trap found while extracting this project, worth knowing if you touch
`trace_cc/stats.py`: any test that places values on an integer grid must fold the
scale into a single integer before multiplying. Writing `d * 3 * 5` instead of
`d * 15` rounds one float differently and moves a grid point, which shifted a
p-value in the fourth decimal. The byte-comparison test is what caught it.

## What is NOT reproducible

**New rollouts.** The frozen rollouts were collected with a research harness that
is not redistributed. `trace_cc.collect.runner` provides an equivalent protocol through
a small adapter interface, but prompt assembly and tool-call formatting differ
between harnesses, so new rollouts form a **new cohort** rather than a
re-derivation of the old one. Do not mix them into `traindev_rollouts_full_v1`
and treat the union as one sample. See `docs/COLLECTION.md`.

**Model outputs.** Rollouts were run at temperature 0, but a served LLM is not
bit-reproducible across versions, batch shapes or backends. Distributional
agreement is the realistic target.

## Layers, by dependency

| layer | needs | reproducible from `data/` |
|---|---|---|
| `core`, `verifier`, `stats` | stdlib | yes |
| `scan` | stdlib | yes, byte-identical |
| `optimize.policy`, `optimize.select` | stdlib (jinja2 to render) | yes, self-checked |
| `plots` | matplotlib | yes (PDF bytes may vary by version) |
| `collect.boundaries`, `collect.checks` | stdlib | yes, hash-verified |
| `collect.runner` | appworld + a model endpoint | no, by design |

## Provenance in outputs

`scan_summary.json` records the source paths, the sha256 of `boundaries.jsonl`,
and the full error contract with its AppWorld source reference, so a table can
always be traced back to the inputs and rules that produced it.
