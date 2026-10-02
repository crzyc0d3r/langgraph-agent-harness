"""Core data types shared by the harness and the loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class ToolResult:
    call_id: str
    name: str
    output: Any = None
    error: str | None = None          # human-readable error
    error_kind: str | None = None     # machine-readable: permission_denied, risk_blocked, not_found, ...
    flags: list[str] = field(default_factory=list)  # e.g. ["injection_filtered"]

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class ModelRequest:
    messages: list[dict[str, Any]]
    tools: list[str] = field(default_factory=list)
    model: str | None = None
    purpose: str = "act"              # act | plan | verify
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""


class HarnessHalt(Exception):
    """Raised by a control to stop the run with a named terminal status."""

    def __init__(self, status: str, reason: str):
        super().__init__(f"{status}: {reason}")
        self.status = status
        self.reason = reason


@dataclass
class User:
    id: str
    role: str = "agent"               # viewer | agent | supervisor


@dataclass
class RunContext:
    """Per-run mutable state that every middleware can read and update."""

    request: str
    user: User
    model_calls: int = 0
    tool_calls: int = 0
    category: dict[str, float] = field(default_factory=dict)
    audit: list[dict[str, Any]] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    verified_conclusions: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)   # successful tool outputs
    approvals: dict[str, str] = field(default_factory=dict)        # call id -> approve/reject
    redactions: int = 0

    def log(self, msg: str) -> None:
        self.events.append(msg)
