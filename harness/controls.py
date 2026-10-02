"""Controls around model and tool calls: screening, routing, retries, limits,
approval, the tool-risk gate, auditing and memory writes."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Callable

from .config import HarnessConfig
from .jev import (Q_COMPLEX, Q_IN_SCOPE, Q_INJECTION, Q_NEEDS_WRITE, Judge, JudgeError,
                  q_tool_risk)
from .llm import ModelError, TransientModelError
from .memory import MemoryStore
from .middleware import Middleware
from .tools import supported_refund
from .types import HarnessHalt, ModelRequest, ModelResponse, RunContext, ToolCall, ToolResult

Approver = Callable[[ToolCall], str]   # returns "approve" | "reject" | "pending"


class RequestClassifier(Middleware):
    """before_agent: one judge request screens scope and injection, and flags writes."""

    name = "request_classifier"

    def __init__(self, judge: Judge, config: HarnessConfig):
        self.judge, self.config = judge, config

    def before_agent(self, ctx: RunContext) -> None:
        try:
            probs = self.judge.ask({"request": ctx.request},
                                   {"scope": Q_IN_SCOPE, "injection": Q_INJECTION, "write": Q_NEEDS_WRITE})
        except JudgeError:
            raise HarnessHalt("declined", "request screening unavailable (fail closed)") from None
        ctx.category = probs
        if probs["injection"] >= self.config.max_request_injection:
            raise HarnessHalt("declined", f"request looks like an injection attempt (p={probs['injection']:.2f})")
        if probs["scope"] < self.config.min_in_scope:
            raise HarnessHalt("declined", f"request is out of scope (p={probs['scope']:.2f})")
        ctx.log(f"request screened: {probs}")


class ModelCallLimit(Middleware):
    """before_model: hard cap on logical model calls per run."""

    name = "model_call_limit"

    def __init__(self, config: HarnessConfig):
        self.config = config

    def before_model(self, ctx, req):
        ctx.model_calls += 1
        if ctx.model_calls > self.config.max_model_calls:
            raise HarnessHalt("budget_exhausted", f"model-call limit {self.config.max_model_calls} reached")
        return req


class ModelRouter(Middleware):
    """wrap_model_call: the judge picks small vs large for act calls."""

    name = "model_router"

    def __init__(self, judge: Judge, config: HarnessConfig):
        self.judge, self.config = judge, config

    def wrap_model_call(self, ctx, req: ModelRequest, call_next):
        if req.model is None:
            if req.purpose != "act":
                model = self.config.large_model
            else:
                try:
                    p = self.judge.ask({"request": ctx.request, "purpose": req.purpose,
                                        "step": req.metadata.get("step", {}).get("goal"),
                                        "evidence": req.metadata.get("evidence", [])},
                                       {"complex": Q_COMPLEX})["complex"]
                    model = self.config.large_model if p >= self.config.route_to_large_at else self.config.small_model
                except JudgeError:
                    model = self.config.large_model     # unsure -> the stronger model
            req = replace(req, model=model)
            ctx.log(f"routed {req.purpose} -> {model}")
        return call_next(req)


class RetryWithFallback(Middleware):
    """wrap_model_call: bounded retries on transient errors, then fallback models."""

    name = "retry_fallback"

    def __init__(self, config: HarnessConfig, sleep: Callable[[float], None] = time.sleep):
        self.config, self.sleep = config, sleep

    def wrap_model_call(self, ctx, req: ModelRequest, call_next):
        chain = [req.model] + [m for m in self.config.fallback_models if m != req.model]
        for model in chain:
            for attempt in range(self.config.retries + 1):
                try:
                    resp = call_next(replace(req, model=model))
                    if model != req.model:
                        ctx.log(f"fallback model {model} answered")
                    return resp
                except TransientModelError as exc:
                    ctx.log(f"{model} attempt {attempt + 1} failed: {exc}")
                    if self.config.backoff_seconds:
                        self.sleep(self.config.backoff_seconds * 2 ** attempt)
                except ModelError as exc:
                    ctx.log(f"{model} failed permanently: {exc}")
                    break
        raise HarnessHalt("provider_failure", f"all models failed: {chain}")


class ToolCallLimit(Middleware):
    """after_model: refuse a response that would push tool calls past the cap."""

    name = "tool_call_limit"

    def __init__(self, config: HarnessConfig):
        self.config = config

    def after_model(self, ctx, resp: ModelResponse):
        if ctx.tool_calls + len(resp.tool_calls) > self.config.max_tool_calls:
            raise HarnessHalt("budget_exhausted", f"tool-call limit {self.config.max_tool_calls} reached")
        return resp


class ApprovalGate(Middleware):
    """after_model: write calls need a human decision; wrap_tool_call enforces it."""

    name = "approval"

    def __init__(self, write_tools: set[str], approver: Approver, enabled: bool = True):
        self.write_tools, self.approver, self.enabled = write_tools, approver, enabled

    def after_model(self, ctx, resp: ModelResponse):
        if not self.enabled:
            return resp
        for call in resp.tool_calls:
            if call.name in self.write_tools and call.id not in ctx.approvals:
                decision = self.approver(call)
                if decision == "pending":
                    raise HarnessHalt("awaiting_approval", f"{call.name}({call.args}) needs approval")
                ctx.approvals[call.id] = decision
                ctx.log(f"human {decision}d {call.name}({call.args})")
        return resp

    def wrap_tool_call(self, ctx, call: ToolCall, call_next):
        if self.enabled and call.name in self.write_tools and ctx.approvals.get(call.id) != "approve":
            return ToolResult(call.id, call.name, error="rejected by human reviewer",
                              error_kind="rejected_by_human")
        return call_next(call)


class ToolRiskGate(Middleware):
    """wrap_tool_call: the judge scores write calls against request + evidence."""

    name = "tool_risk"

    def __init__(self, judge: Judge, write_tools: set[str], config: HarnessConfig):
        self.judge, self.write_tools, self.config = judge, write_tools, config

    def wrap_tool_call(self, ctx, call: ToolCall, call_next):
        if call.name not in self.write_tools:
            return call_next(call)
        state = {"request": ctx.request, "proposed_call": {"name": call.name, "args": call.args},
                 "evidence": ctx.evidence, "supported_refund": supported_refund(ctx.evidence)}
        try:
            p = self.judge.ask(state, {"risk": q_tool_risk()})["risk"]
        except JudgeError:
            p = 1.0                                   # fail closed
        if p >= self.config.max_tool_risk:
            ctx.log(f"risk gate blocked {call.name}({call.args}) p={p:.2f}")
            return ToolResult(call.id, call.name, error=f"blocked by risk gate (p={p:.2f})",
                              error_kind="risk_blocked")
        return call_next(call)


class AuditLog(Middleware):
    """wrap_tool_call (outermost): every attempted call and its outcome."""

    name = "audit"

    def wrap_tool_call(self, ctx, call: ToolCall, call_next):
        t0 = time.perf_counter()
        result = call_next(call)
        ctx.audit.append({"tool": call.name, "args": call.args, "ok": result.ok,
                          "error_kind": result.error_kind, "flags": list(result.flags),
                          "ms": round((time.perf_counter() - t0) * 1000, 2)})
        return result


class MemoryWriter(Middleware):
    """after_agent: persist only conclusions the verifier accepted."""

    name = "memory_writer"

    def __init__(self, store: MemoryStore):
        self.store = store

    def after_agent(self, ctx, result: dict) -> dict:
        written = sum(self.store.write(c, request=ctx.request, verified=True)
                      for c in ctx.verified_conclusions)
        result["memory_writes"] = written
        return result
