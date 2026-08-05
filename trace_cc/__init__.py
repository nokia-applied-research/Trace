"""TRACE -- Trajectory-Relative Agent Context comprEssion.

A tool for verifying context-compression policies: does replacing an agent's raw
history with a summary make its next actions fail or repeat work?

Scoring is relative to the recorded trajectory. For each compaction boundary the
environment is rebuilt to the identical pre-compaction state twice and the agent
is shown either the raw history (PRE, the control) or a summary (POST), so the
agent's own run-to-run variance is differenced out. No reference summary is
needed and nothing is judged in the abstract.

Import name note: this package is ``trace_cc`` (cc = Context Compression) rather
than ``trace``, because Python ships a stdlib module named ``trace`` that sits
earlier on ``sys.path`` than site-packages. A package installed as ``trace``
would be shadowed and unimportable.

Layout:
  ``trace_cc.core``      trajectory parsing, action signatures, io. Stdlib only.
  ``trace_cc.verifier``  the blocked/refetch contract and burden arithmetic.
  ``trace_cc.stats``     bootstrap and resampling tests. Stdlib only.
  ``trace_cc.scan``      score a collection -> plot-ready CSVs.
  ``trace_cc.plots``     figures. The only module that needs matplotlib.
  ``trace_cc.collect``   closed-loop rollout collection. Needs AppWorld and a
                         model endpoint; everything above runs without them.
  ``trace_cc.optimize``  verifier-guided compression-policy search.
"""
__version__ = "1.0.0"
__all__ = ["core", "verifier", "stats", "scan", "plots"]
