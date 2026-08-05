# Dependencies and licenses

Every dependency is open source. The analysis path deliberately depends on almost
nothing.

## Required

| package | version pinned | license | needed by |
|---|---|---|---|
| Python | ≥ 3.11 | PSF-2.0 | everything |
| matplotlib | ≥ 3.7, < 4 | Matplotlib License (BSD-compatible, PSF-derived) | `trace_cc.plots` only |

`trace_cc.optimize` additionally needs **jinja2** (BSD-3-Clause) — but only to
*render* a policy into a compressor prompt. Decomposing the base template,
validating a policy, selecting evidence and selecting candidates are all standard
library, so `python tests/test_optimize.py` passes without it.

Python ≥ 3.11 is required for `dict | dict` merge semantics in typed contexts and
`X | None` annotations without `from __future__` gymnastics. Tested on 3.12.8.

**Nothing else.** No NumPy, SciPy, pandas, statsmodels, scikit-learn. The bootstrap and the
resampling tests are implemented in `trace_cc/stats.py` in ~120 lines of standard
library. This is a deliberate trade: slower (the scan spends most of its three
minutes resampling) in exchange for results that cannot drift with a BLAS build or
a SciPy release.

## Optional — collecting new rollouts

Only needed for `trace_cc.collect.runner`. See `docs/COLLECTION.md`.

| package | version | license | role |
|---|---|---|---|
| appworld | 0.1.3.post1 | Apache-2.0 | the environment |
| openai | ≥ 1.40 | Apache-2.0 | reference adapter for any OpenAI-compatible endpoint, including local servers |
| jinja2 | ≥ 3.1 | BSD-3-Clause | rendering summary-policy templates |
| tiktoken | ≥ 0.7 | MIT | token budgeting when assembling contexts |

`openai`, `jinja2` and `tiktoken` are only used by the *reference* adapter and
template rendering. The runner itself needs only the small `AgentAdapter` protocol,
so all three can be replaced.

AppWorld additionally requires a one-time data download outside pip:

```bash
appworld install
appworld download data
```

## Optional — development

| package | license | role |
|---|---|---|
| pytest ≥ 7.0 | MIT | test runner |

Not required: both test files also run standalone under plain `python` and print
their own pass/fail summary.

## Attribution obligations

**AppWorld** (Apache-2.0) — <https://github.com/StonyBrookNLP/appworld>. The
frozen rollouts in `data/` were produced by executing code against AppWorld
environments and record AppWorld task identifiers, API responses and error
tracebacks. The blocked-action contract in `trace_cc/verifier.py` documents AppWorld's
own `AppWorld.execute` return behaviour and cites its source location. The data
is therefore a **derived work** and Apache-2.0 attribution applies when
redistributing it.

**Original research code.** `canon` and `sigs` in `trace_cc/core.py` are reproduced
verbatim from the research codebase this project was extracted from, with the
provenance noted in the module docstring.

## This project's own license

**Not yet chosen.** No `LICENSE` file is included, because picking one is the
copyright holder's decision, not a detail to be inferred. Add one before
distributing, keeping in mind:

- the code has no copyleft dependencies, so any permissive license (MIT,
  Apache-2.0, BSD-3) is compatible;
- Apache-2.0 composes most cleanly with AppWorld's Apache-2.0 for the derived
  data;
- the AppWorld attribution above is required regardless of the choice.

## Verifying the claim

```bash
# the analysis path must import with matplotlib as the ONLY third-party package
python -c "import trace_cc.core, trace_cc.verifier, trace_cc.stats, trace_cc.scan, trace_cc.analyze
import trace_cc.collect.boundaries, trace_cc.collect.checks
import sys
third = {m.split('.')[0] for m in sys.modules
         if not m.startswith('_') and '.' not in m} - set(sys.stdlib_module_names)
print('third-party modules loaded:', sorted(third - {'trace_cc'}))"
```

On a clean interpreter this prints `[]`. Some environments inject
`sitecustomize`, which is a site-configuration hook rather than a dependency of
this project.
