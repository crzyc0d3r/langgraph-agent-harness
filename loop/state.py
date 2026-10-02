"""Loop state and the named terminal statuses. Every run ends in exactly one."""

from __future__ import annotations

from typing import Any, TypedDict

TERMINAL_STATUSES = {
    "done": "Every plan step was verified against tool evidence.",
    "declined": "The request was screened out before any work started.",
    "blocked": "A policy control (permission, human reviewer, risk gate) stopped a required action.",
    "awaiting_approval": "A write action is paused until a human approves it.",
    "stuck": "The agent stopped making progress and ran out of new approaches.",
    "budget_exhausted": "An iteration, model-call or tool-call budget ran out.",
    "provider_failure": "Every model, including fallbacks, failed.",
    "failed": "No valid plan could be produced.",
}

POLICY_BLOCKS = {"permission_denied", "rejected_by_human", "risk_blocked"}


class LoopState(TypedDict, total=False):
    request: str
    plan: list[dict[str, Any]]
    idx: int                              # current plan step
    attempts: dict[str, int]              # step id -> repairs used
    replans: int
    iterations: int
    evidence: dict[str, list[dict]]       # step id -> tool outputs gathered for it
    history: list[str]                    # approach fingerprints, in order
    last_results: list[dict]
    verdict: dict[str, Any]
    conclusions: list[str]                # verified only
    status: str | None
    reason: str
    next: str
    trace: list[str]
