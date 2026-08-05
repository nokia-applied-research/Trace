"""Closed-loop rollout runner. Needs ``appworld`` and a model endpoint.

Protocol for one rollout:

  1. open a FRESH AppWorld environment for the task,
  2. restore the pre-compaction state by executing the recorded code prefix,
     with no model in the loop -- this is deterministic replay, not a snapshot
     restore, because AppWorld's own save_state/load_state does not round-trip
     the API server state,
  3. show the agent exactly one context: the PRE or the POST rendering,
  4. free-run at most ``MAX_PRIMARY_ACTIONS`` executions and record every real
     environment observation.

There is NO teacher forcing anywhere. The recorded continuation after the
boundary is never read, never shown to the model, and never used to fill in a
missing action. Both arms of a boundary replay the same prefix, so any behaviour
difference is attributable to the context rendering alone.

IMPORTANT about reproducing the shipped data. ``data/`` was collected with the
research harness this project was extracted from, which is not required here and
is not redistributed. Running new rollouts through a different adapter will not
be byte-identical to the shipped rollouts, because prompt assembly and tool-call
formatting differ. The boundary definitions, the verifier and every analysis ARE
byte-reproducible from the frozen data -- see ``docs/REPRODUCIBILITY.md``. Treat
new collection as a new cohort, not as a re-derivation of the old one.
"""
from __future__ import annotations

import json
import time
from typing import Protocol

from .. import core
from ..verifier import (MAX_PRIMARY_ACTIONS, error_subtype, is_error,
                        refined_error_class)

HISTORY_OPEN = "\n\n<history_summary>\n"
HISTORY_CLOSE = "\n</history_summary>\n\n"


class AgentAdapter(Protocol):
    """What the runner needs from an agent implementation.

    Deliberately small so any harness can be plugged in: build a prompt for a
    task, install one rendered context, then produce one action at a time.
    """

    def build_initial_prompt(self, env, task_id: str) -> str:
        """The system/user prompt for a fresh task, before any history."""

    def install_context(self, initial_prompt: str, summary: str | None,
                        preserve_turns: list[dict]) -> None:
        """Seed the conversation with the summary block and preserved turns.

        ``preserve_turns`` items are ``{"code","observation","reasoning"}`` and
        must be added as genuine assistant/tool turns, not prose, so the agent
        sees them the way it saw them originally.
        """

    def next_action(self) -> tuple[str | None, str]:
        """(code to execute, raw model response). ``None`` code ends the rollout."""

    def record_observation(self, observation: str) -> None:
        """Append the environment's real reply to the conversation."""


def run_rollout(spec: dict, adapter_factory, *, max_actions=MAX_PRIMARY_ACTIONS,
                observation_limit=4000) -> dict:
    """One rollout. ``spec`` comes from ``boundaries.contexts_for_boundary``.

    ``spec`` must carry ``task_id``, ``split``, ``prefix_codes``,
    ``replay_identity``, ``rendering`` ("PRE"/"POST"), ``summary``,
    ``preserve_turns``, ``context_hash``, ``sample_index`` and ``seed``.
    ``adapter_factory(env, seed)`` returns an :class:`AgentAdapter`.
    """
    from appworld import AppWorld

    t0 = time.time()
    out = {k: spec.get(k) for k in
           ("trajectory_id", "boundary_id", "rendering", "sample_index", "seed",
            "task_id", "split", "replay_identity", "context_hash")}
    out.update({"steps": [], "valid_primary_action_count": 0,
                "termination_reason": None, "error": None})

    world = None
    try:
        world = AppWorld(task_id=spec["task_id"],
                         experiment_name=spec.get("experiment_name", "trace_rollout"),
                         remote_environment_url=spec.get("remote_environment_url"))

        # --- step 2: deterministic prefix replay, no model in the loop ---
        tail = []
        for i, code in enumerate(spec["prefix_codes"]):
            obs = world.execute(code)
            if i >= len(spec["prefix_codes"]) - 3:
                tail.append((i + 1, (obs or "")[:200]))
        out["replay_observation_tail"] = tail
        out["initial_state_verification"] = {
            "method": "deterministic prefix replay into a fresh env",
            "n_prefix_actions_replayed": len(spec["prefix_codes"]),
            "replay_identity": spec["replay_identity"]}

        # --- step 3: install exactly one context ---
        adapter = adapter_factory(world, spec.get("seed"))
        initial = adapter.build_initial_prompt(world, spec["task_id"])
        adapter.install_context(initial, spec.get("summary"),
                                spec.get("preserve_turns") or [])

        # --- step 4: free-running closed loop ---
        reason, n, seen = "reached_max_actions", 0, set()
        hist_exact = set(spec.get("historical_exact") or [])
        while n < max_actions:
            try:
                code, raw = adapter.next_action()
            except Exception as e:                       # noqa: BLE001
                reason, out["error"] = "parser_failure", f"adapter_forward: {e}"
                break
            if not code or not str(code).strip():
                reason = "no_valid_tool_call"
                break
            try:
                obs = world.execute(code)
            except Exception as e:                       # noqa: BLE001
                reason, out["error"] = "appworld_tool_error", f"execute: {e}"
                break
            n += 1
            adapter.record_observation(obs or "")
            ex, fn = core.primary_signatures(code)
            all_sigs = core.sigs(code or "")
            in_hist = ex is not None and ex in hist_exact
            in_prefix = ex is not None and ex in seen
            if ex is not None:
                seen.add(ex)
            step = {"index": n, "action": code, "raw_response": (raw or "")[:4000],
                    "exact_signature": ex, "function_signature": fn,
                    "all_call_signatures": all_sigs,
                    "observation": (obs or "")[:observation_limit],
                    "hit_pre_boundary_history_exact": in_hist,
                    "hit_current_rollout_prefix_exact": in_prefix,
                    "hit_any_prior_exact": in_hist or in_prefix}
            step["is_error"] = is_error(step["observation"])
            step["error_subtype"] = error_subtype(step["observation"])
            step["refined_error_class"] = refined_error_class(step)
            out["steps"].append(step)
            if world.task_completed():
                reason = "task_completed"
                break
        out["termination_reason"] = reason
        out["valid_primary_action_count"] = n
    except Exception as e:                                # noqa: BLE001
        out["termination_reason"] = "harness_error"
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        if world is not None:
            try:
                world.close()
            except Exception:                             # noqa: BLE001
                pass
    out["wall_seconds"] = round(time.time() - t0, 2)
    return out


def specs_for_boundary(row, events, *, n_first=5, n_later=3,
                       historical=None, seed_base=1000) -> list[dict]:
    """Both arms x N samples for one boundary, ready for :func:`run_rollout`."""
    from .boundaries import contexts_for_boundary

    ctx = contexts_for_boundary(events, row)
    n = n_first if row["boundary_type"] == "first_compaction" else n_later
    specs = []
    for arm in ("PRE", "POST"):
        for i in range(n):
            specs.append({
                "trajectory_id": row["trajectory_id"],
                "boundary_id": row["boundary_id"],
                "task_id": row["task_id"], "split": row["split"],
                "prefix_codes": ctx["prefix_codes"],
                "replay_identity": ctx["replay_identity"],
                "rendering": arm,
                "summary": ctx[arm]["summary"],
                "preserve_turns": ctx[arm]["preserve"],
                "context_hash": row["pre_context_hash"] if arm == "PRE"
                                else row["post_context_hash"],
                "sample_index": i, "seed": seed_base + i,
                "historical_exact": (historical or {}).get("exact", []),
            })
    return specs


def append_rollout(path, rec) -> None:
    """Append one rollout, so an interrupted run resumes without re-running."""
    core.append_jsonl(path, rec)


def already_done(path) -> set[tuple]:
    """(boundary_id, rendering, sample_index) already recorded at ``path``.

    Reuse is keyed on identity, not position, and callers must additionally
    confirm ``context_hash`` matches before trusting a reused rollout.
    """
    done = set()
    for r in core.read_jsonl(path):
        done.add((r.get("boundary_id"), r.get("rendering"), r.get("sample_index")))
    return done


def load_events(trajectories_dir, trajectory_id):
    """Recorded events for ``cell::task_id`` under a trajectories directory."""
    from pathlib import Path
    cell, tid = trajectory_id.split("::")
    p = Path(trajectories_dir) / cell / "trajectories" / f"{tid}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["events"]
