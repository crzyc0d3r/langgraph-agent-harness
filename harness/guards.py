"""Deterministic guards: PII redaction, injection filtering, permission checks.

These are plain code. They run before any probabilistic check and do not
depend on a model being available.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from .config import HarnessConfig
from .jev import INJECTION_RE
from .middleware import Middleware
from .types import ModelRequest, RunContext, ToolCall, ToolResult

PII_PATTERNS = [
    ("[EMAIL]", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("[CARD]", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("[PHONE]", re.compile(r"(?<!\w)\+?\d{1,3}[ .-]?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b")),
]


def redact(text: str) -> tuple[str, int]:
    count = 0
    for label, pattern in PII_PATTERNS:
        text, n = pattern.subn(label, text)
        count += n
    return text, count


class PIIRedaction(Middleware):
    """before_model: strip emails, card numbers and phone numbers from model input."""

    name = "pii_redaction"

    def before_model(self, ctx: RunContext, req: ModelRequest) -> ModelRequest:
        messages = []
        for msg in req.messages:
            content = msg.get("content")
            if isinstance(content, str):
                content, n = redact(content)
                ctx.redactions += n
                msg = {**msg, "content": content}
            messages.append(msg)
        metadata = dict(req.metadata)
        if isinstance(metadata.get("request"), str):
            metadata["request"], n = redact(metadata["request"])
            ctx.redactions += n
        return replace(req, messages=messages, metadata=metadata)


def _scrub(value: Any) -> tuple[Any, bool]:
    """Recursively replace instruction-like strings in a tool output."""
    if isinstance(value, str):
        if INJECTION_RE.search(value):
            return "[removed: instruction-like text in tool output]", True
        return value, False
    if isinstance(value, list):
        out, hit = [], False
        for v in value:
            v2, h = _scrub(v)
            out.append(v2)
            hit |= h
        return out, hit
    if isinstance(value, dict):
        out, hit = {}, False
        for k, v in value.items():
            out[k], h = _scrub(v)
            hit |= h
        return out, hit
    return value, False


class InjectionFilter(Middleware):
    """wrap_tool_call (innermost): tool output never carries instructions to the model."""

    name = "injection_filter"

    def wrap_tool_call(self, ctx, call: ToolCall, call_next) -> ToolResult:
        result = call_next(call)
        if result.ok:
            result.output, hit = _scrub(result.output)
            if hit:
                result.flags.append("injection_filtered")
                ctx.log(f"injection filtered from {call.name} output")
        return result


class PermissionEnforcer(Middleware):
    """wrap_tool_call: the user's role decides which tools can run at all."""

    name = "permissions"

    def __init__(self, config: HarnessConfig):
        self.config = config

    def wrap_tool_call(self, ctx, call: ToolCall, call_next) -> ToolResult:
        allowed = self.config.permissions.get(ctx.user.role, set())
        if call.name not in allowed:
            ctx.log(f"permission denied: role={ctx.user.role} tool={call.name}")
            return ToolResult(call.id, call.name, error=f"role '{ctx.user.role}' may not call {call.name}",
                              error_kind="permission_denied")
        return call_next(call)
