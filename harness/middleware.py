"""Middleware base class and the composition rules.

Six hooks, mirroring LangChain's agent middleware:

  before_agent    once per run, before anything else      (screen the request)
  before_model    before every model call, in list order  (redact, count)
  wrap_model_call around every model call                 (route, retry, fall back)
  after_model     after every model call, reverse order   (approve, limit tool calls)
  wrap_tool_call  around every tool call                  (audit, permit, risk, filter)
  after_agent     once per run, reverse order             (write memory)

Wrapper hooks nest with the FIRST middleware in the list as the OUTERMOST
wrapper, so ordering the list is how you order the controls.
"""

from __future__ import annotations

from typing import Callable

from .types import ModelRequest, ModelResponse, RunContext, ToolCall, ToolResult

ModelHandler = Callable[[ModelRequest], ModelResponse]
ToolHandler = Callable[[ToolCall], ToolResult]


class Middleware:
    name = "middleware"

    def before_agent(self, ctx: RunContext) -> None:
        return None

    def before_model(self, ctx: RunContext, req: ModelRequest) -> ModelRequest:
        return req

    def wrap_model_call(self, ctx: RunContext, req: ModelRequest, call_next: ModelHandler) -> ModelResponse:
        return call_next(req)

    def after_model(self, ctx: RunContext, resp: ModelResponse) -> ModelResponse:
        return resp

    def wrap_tool_call(self, ctx: RunContext, call: ToolCall, call_next: ToolHandler) -> ToolResult:
        return call_next(call)

    def after_agent(self, ctx: RunContext, result: dict) -> dict:
        return result


def compose_model(ctx: RunContext, chain: list[Middleware], inner: ModelHandler) -> ModelHandler:
    handler = inner
    for mw in reversed(chain):            # last item wraps the inner call first
        handler = (lambda m, nxt: (lambda r: m.wrap_model_call(ctx, r, nxt)))(mw, handler)
    return handler


def compose_tool(ctx: RunContext, chain: list[Middleware], inner: ToolHandler) -> ToolHandler:
    handler = inner
    for mw in reversed(chain):
        handler = (lambda m, nxt: (lambda c: m.wrap_tool_call(ctx, c, nxt)))(mw, handler)
    return handler
