"""Chat models: a protocol, a live OpenAI-compatible client, and offline fakes.

``ScriptedSupportModel`` is a deterministic stand-in that plans, acts and
checks like a small support agent would, so the whole harness runs offline.
``FlakyModel`` wraps any model and fails its first N calls to exercise retry
and fallback.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .tools import supported_refund
from .types import ModelRequest, ModelResponse, ToolCall


class ModelError(RuntimeError):
    """Non-retryable model failure (bad request, auth, invalid output)."""


class TransientModelError(ModelError):
    """Retryable failure: timeout, rate limit, 5xx."""


class ChatModel(Protocol):
    name: str

    def invoke(self, req: ModelRequest) -> ModelResponse: ...


# --------------------------------------------------------------------------- live

class OpenAICompatModel:
    """Minimal stdlib client for any OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, model: str, tool_schemas: dict[str, dict] | None = None,
                 base_url: str | None = None, api_key: str | None = None, timeout: float = 60.0):
        self.name = model
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        if not self.api_key:
            raise ValueError("Set LLM_API_KEY to use a live model")
        self.tool_schemas = tool_schemas or {}
        self.timeout = timeout

    def invoke(self, req: ModelRequest) -> ModelResponse:
        body: dict[str, Any] = {"model": self.name, "messages": req.messages, "temperature": 0}
        tools = [self.tool_schemas[t] for t in req.tools if t in self.tool_schemas]
        if tools:
            body["tools"] = tools
        if req.purpose in ("plan", "verify"):
            body["response_format"] = {"type": "json_object"}
        http = Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                       method="POST", headers={"Authorization": f"Bearer {self.api_key}",
                                               "Content-Type": "application/json"})
        try:
            with urlopen(http, timeout=self.timeout) as resp:
                data = json.load(resp)
        except HTTPError as exc:
            if exc.code in (408, 429) or exc.code >= 500:
                raise TransientModelError(f"HTTP {exc.code}") from None
            raise ModelError(f"HTTP {exc.code}") from None
        except (URLError, TimeoutError):
            raise TransientModelError("network error or timeout") from None
        msg = data["choices"][0]["message"]
        calls = [ToolCall(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"))
                 for c in msg.get("tool_calls") or []]
        return ModelResponse(content=msg.get("content") or "", tool_calls=calls, model=self.name)


# --------------------------------------------------------------------------- offline

ORDER_RE = re.compile(r"\b([A-Z]\d{4})\b")


class ScriptedSupportModel:
    """Deterministic fake LLM for plan / act / verify requests.

    refund_strategy: "duplicate" refunds only the duplicated capture (correct);
    "all" refunds every capture (an over-eager model the risk gate must stop).
    """

    def __init__(self, name: str = "scripted", refund_strategy: str = "duplicate"):
        self.name = name
        self.refund_strategy = refund_strategy
        self.calls = 0

    def invoke(self, req: ModelRequest) -> ModelResponse:
        self.calls += 1
        handler = {"plan": self._plan, "act": self._act, "verify": self._verify}.get(req.purpose)
        if handler is None:
            raise ModelError(f"unknown purpose {req.purpose!r}")
        return handler(req)

    # ---- planning -------------------------------------------------------
    def _plan(self, req: ModelRequest) -> ModelResponse:
        request = req.metadata.get("request", "")
        failed = req.metadata.get("failed_step")
        m = ORDER_RE.search(request)
        order = m.group(1) if m else None
        steps: list[dict] = []
        if failed:  # replanning after a step could not be completed
            if failed.get("tool") in ("get_order", "search_kb") and order:
                steps = [step("r1", f"Find any record of order {order}", "search_kb",
                              {"query": f"order {order}"}, [order])]
        elif order and re.search(r"charged twice|duplicate|double", request, re.I):
            steps = [
                step("s1", f"Confirm order {order} exists", "get_order", {"order_id": order},
                     [order, "total"]),
                step("s2", "List the payment captures", "get_payments", {"order_id": order},
                     ["captured"]),
                step("s3", "Refund only the duplicated capture", "issue_refund",
                     {"order_id": order, "amount": "<from evidence>", "reason": "duplicate capture"},
                     ["succeeded", "refund_id"]),
            ]
        elif order and re.search(r"where|status|track|arriv", request, re.I):
            steps = [
                step("s1", f"Look up order {order}", "get_order", {"order_id": order},
                     [order, "status"],
                     alternatives=[{"tool": "search_kb", "args": {"query": f"order {order}"}}]),
                step("s2", "Find expected delivery times", "search_kb", {"query": "delivery times"},
                     ["business days"]),
            ]
        elif order:
            steps = [
                step("s1", f"Look up order {order}", "get_order", {"order_id": order}, [order]),
                step("s2", "List the payment captures", "get_payments", {"order_id": order},
                     ["captured"]),
            ]
        return ModelResponse(content=json.dumps({"steps": steps}), model=self.name)

    # ---- acting ---------------------------------------------------------
    def _act(self, req: ModelRequest) -> ModelResponse:
        s = req.metadata.get("step") or {}
        tool, args = s.get("tool"), dict(s.get("args") or {})
        if not tool:
            return ModelResponse(content="Nothing to do for this step.", model=self.name)
        if tool == "issue_refund":
            evidence = req.metadata.get("evidence", [])
            if self.refund_strategy == "all":
                amount = sum(p["amount"] for e in evidence if e.get("tool") == "get_payments"
                             and isinstance(e.get("output"), list) for p in e["output"])
            else:
                amount = supported_refund(evidence)
            if not amount:
                return ModelResponse(content="I could not find a duplicated capture to refund.",
                                     model=self.name)
            args["amount"] = round(float(amount), 2)
        call_id = f"call_{self.calls}"
        return ModelResponse(content="", tool_calls=[ToolCall(call_id, tool, args)], model=self.name)

    # ---- independent checking ------------------------------------------
    def _verify(self, req: ModelRequest) -> ModelResponse:
        crit = req.metadata.get("criterion", {})
        text = json.dumps(req.metadata.get("evidence", [])).lower()
        facts = crit.get("required_facts", [])
        ok = bool(facts) and all(str(f).lower() in text for f in facts)
        return ModelResponse(content=json.dumps({"satisfied": ok}), model=self.name)


def step(sid, goal, tool, args, facts, alternatives=None) -> dict:
    return {"id": sid, "goal": goal, "tool": tool, "args": args,
            "alternatives": alternatives or [],
            "criterion": {"description": goal, "required_facts": facts}}


class FlakyModel:
    """Fails the first ``fail_times`` calls with a transient error, then delegates."""

    def __init__(self, inner: ChatModel, fail_times: int, name: str | None = None,
                 permanent: bool = False):
        self.inner, self.fail_times, self.permanent = inner, fail_times, permanent
        self.name = name or inner.name
        self.calls = 0

    def invoke(self, req: ModelRequest) -> ModelResponse:
        self.calls += 1
        if self.permanent or self.calls <= self.fail_times:
            raise TransientModelError(f"{self.name} unavailable (simulated)")
        resp = self.inner.invoke(req)
        resp.model = self.name
        return resp
