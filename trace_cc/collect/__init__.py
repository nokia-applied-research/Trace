"""Rollout collection. The only part of the project with external requirements.

Split by what each piece needs:

  ``boundaries``  pure. Builds boundary specs and the exact PRE/POST contexts
                  from recorded trajectories, and can verify itself against the
                  shipped ``boundaries.jsonl`` hashes. No AppWorld needed.
  ``checks``      pure. Admissibility checks on a collected rollout set.
  ``runner``      needs ``appworld`` and a model endpoint. Drives the closed
                  loop: fresh env, deterministic prefix replay, then free-run.

The analysis half of the project (``trace_cc.scan``, ``trace_cc.plots``)
never imports ``runner``, so it runs on the frozen data with matplotlib as the
only third-party dependency.
"""
