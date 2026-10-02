"""Stuck detection: notice when the agent keeps trying the same approach."""

from __future__ import annotations

import json

from harness.jev import Judge, JudgeError, q_repeat


def fingerprint(tool_calls: list[dict]) -> str:
    if not tool_calls:
        return "no_action()"
    return "; ".join(f"{c['name']}({json.dumps(c['args'], sort_keys=True)})" for c in tool_calls)


def repeat_probability(judge: Judge, latest: str, history: list[str]) -> float:
    """Exact repeats are certain without asking; otherwise the judge decides."""
    if latest in history:
        return 1.0
    if not history:
        return 0.0
    try:
        return judge.ask({"latest": latest, "history": history}, {"repeat": q_repeat()})["repeat"]
    except JudgeError:
        return 0.0
