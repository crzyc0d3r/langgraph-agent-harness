"""The harnessed agent: model and tool calls routed through the middleware chain."""

from __future__ import annotations

from .config import HarnessConfig
from .controls import (Approver, ApprovalGate, AuditLog, MemoryWriter, ModelCallLimit,
                       ModelRouter, RequestClassifier, RetryWithFallback, ToolCallLimit,
                       ToolRiskGate)
from .guards import InjectionFilter, PermissionEnforcer, PIIRedaction
from .jev import Judge
from .llm import ChatModel, ModelError
from .memory import MemoryStore
from .middleware import Middleware, compose_model, compose_tool
from .tools import Tool, ToolError
from .types import ModelRequest, ModelResponse, RunContext, ToolCall, ToolResult


class HarnessedAgent:
    def __init__(self, models: dict[str, ChatModel], tools: dict[str, Tool],
                 middleware: list[Middleware]):
        self.models, self.tools, self.middleware = models, tools, middleware

    # ---- run boundaries -------------------------------------------------
    def start(self, ctx: RunContext) -> None:
        for mw in self.middleware:
            mw.before_agent(ctx)

    def finish(self, ctx: RunContext, result: dict) -> dict:
        for mw in reversed(self.middleware):
            result = mw.after_agent(ctx, result)
        return result

    # ---- model calls ----------------------------------------------------
    def _invoke(self, req: ModelRequest) -> ModelResponse:
        model = self.models.get(req.model or "")
        if model is None:
            raise ModelError(f"no model registered as {req.model!r}")
        return model.invoke(req)

    def call_model(self, ctx: RunContext, req: ModelRequest) -> ModelResponse:
        for mw in self.middleware:
            req = mw.before_model(ctx, req)
        resp = compose_model(ctx, self.middleware, self._invoke)(req)
        for mw in reversed(self.middleware):
            resp = mw.after_model(ctx, resp)
        return resp

    # ---- tool calls -----------------------------------------------------
    def _execute(self, ctx: RunContext, call: ToolCall) -> ToolResult:
        tool = self.tools.get(call.name)
        if tool is None:
            return ToolResult(call.id, call.name, error=f"unknown tool {call.name}", error_kind="unknown_tool")
        try:
            output = tool.fn(**call.args)
        except ToolError as exc:
            return ToolResult(call.id, call.name, error=str(exc), error_kind=exc.kind)
        except TypeError as exc:
            return ToolResult(call.id, call.name, error=f"invalid arguments: {exc}", error_kind="invalid_args")
        return ToolResult(call.id, call.name, output=output)

    def call_tool(self, ctx: RunContext, call: ToolCall) -> ToolResult:
        ctx.tool_calls += 1
        result = compose_tool(ctx, self.middleware, lambda c: self._execute(ctx, c))(call)
        if result.ok:
            ctx.evidence.append({"tool": call.name, "args": call.args, "output": result.output})
        return result

    def step(self, ctx: RunContext, req: ModelRequest) -> tuple[ModelResponse, list[ToolResult]]:
        """One model call plus every tool call it requested."""
        resp = self.call_model(ctx, req)
        return resp, [self.call_tool(ctx, c) for c in resp.tool_calls]


def default_middleware(judge: Judge, tools: dict[str, Tool], config: HarnessConfig,
                       approver: Approver, memory: MemoryStore) -> list[Middleware]:
    """Order matters: wrappers nest with the first entry outermost."""
    writes = {name for name, t in tools.items() if t.access == "write"}
    return [
        AuditLog(),                                  # tool: outermost, sees every outcome
        RequestClassifier(judge, config),            # before_agent
        PIIRedaction(),                              # before_model
        ModelCallLimit(config),                      # before_model
        ModelRouter(judge, config),                  # model: picks the model ...
        RetryWithFallback(config),                   # ... then retries / falls back
        ToolCallLimit(config),                       # after_model
        ApprovalGate(writes, approver, config.write_tools_need_approval),  # after_model + tool
        PermissionEnforcer(config),                  # tool
        ToolRiskGate(judge, writes, config),         # tool
        InjectionFilter(),                           # tool: innermost, scrubs raw output
        MemoryWriter(memory),                        # after_agent
    ]


def build_agent(models, tools, judge, config=None, approver=None, memory=None) -> HarnessedAgent:
    config = config or HarnessConfig()
    approver = approver or (lambda call: "approve")
    memory = memory if memory is not None else MemoryStore()
    return HarnessedAgent(models, tools, default_middleware(judge, tools, config, approver, memory))
