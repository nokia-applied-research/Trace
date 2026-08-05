"""Verifier-guided compression-policy optimisation.

Uses the burden verifier as an objective: search over compression policies for one
that makes the agent's next actions fail or repeat less often than the baseline.

  ``policy``  the search variable. Decomposes the base template into eleven
              editable slots plus an immutable contract, and rebuilds it. Pure,
              with a byte-identical roundtrip check. jinja2 only for rendering.
  ``select``  which boundaries to learn from, and which candidate wins. Pure.
  ``loop``    orchestration, with the compressor LLM, the proposer LLM and rollout
              execution injected as adapters rather than imported.

Ships the optimizer and the base policy only. Candidate policies and scores from
past runs are not included; they are artifacts of one model and one cohort.
"""
