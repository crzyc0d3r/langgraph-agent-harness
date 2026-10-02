"""Structured planning: the model proposes, code validates.

A plan is a list of steps. Each step names a tool, its arguments, optional
alternative approaches, and a completion criterion with facts that must appear
in tool output before the step counts as done.
"""

from __future__ import annotations

import json

from harness.agent import HarnessedAgent
from harness.types import ModelRequest, RunContext

PLANNER_PROMPT = (
    "You plan support investigations. Return JSON {\"steps\": [...]} where each step has: id, goal, "
    "tool (one of the available tools), args (object), alternatives (list of {tool, args}), and "
    "criterion {description, required_facts: [strings that must appear in the tool output]}. "
    "Use as few steps as possible. Never plan a write action the user did not ask for."
)


class PlanError(ValueError):
    pass


def validate_plan(raw: str, tool_names: set[str]) -> list[dict]:
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        raise PlanError("planner did not return JSON") from None
    steps = data.get("steps") if isinstance(data, dict) else None
    if not isinstance(steps, list) or not steps:
        raise PlanError("plan has no steps")
    seen = set()
    for s in steps:
        if not isinstance(s, dict):
            raise PlanError("step is not an object")
        for key in ("id", "goal", "tool", "args", "criterion"):
            if key not in s:
                raise PlanError(f"step missing {key!r}")
        if s["id"] in seen:
            raise PlanError(f"duplicate step id {s['id']}")
        seen.add(s["id"])
        if s["tool"] not in tool_names:
            raise PlanError(f"unknown tool {s['tool']!r}")
        if not isinstance(s["args"], dict):
            raise PlanError("args must be an object")
        facts = s["criterion"].get("required_facts") if isinstance(s["criterion"], dict) else None
        if not isinstance(facts, list) or not facts:
            raise PlanError(f"step {s['id']} has no checkable completion criterion")
        for alt in s.setdefault("alternatives", []):
            if alt.get("tool") not in tool_names:
                raise PlanError(f"unknown alternative tool {alt.get('tool')!r}")
    return steps


class Planner:
    def __init__(self, agent: HarnessedAgent):
        self.agent = agent

    def _ask(self, ctx: RunContext, request: str, failed_step: dict | None = None) -> list[dict]:
        user = f"Request: {request}\nTools: {sorted(self.agent.tools)}"
        if failed_step:
            user += f"\nThis step could not be completed, plan a different approach: {json.dumps(failed_step)}"
        req = ModelRequest(messages=[{"role": "system", "content": PLANNER_PROMPT},
                                     {"role": "user", "content": user}],
                           purpose="plan", metadata={"request": request, "failed_step": failed_step})
        resp = self.agent.call_model(ctx, req)
        return validate_plan(resp.content, set(self.agent.tools))

    def plan(self, ctx: RunContext, request: str) -> list[dict]:
        return self._ask(ctx, request)

    def replan(self, ctx: RunContext, request: str, failed_step: dict) -> list[dict]:
        return self._ask(ctx, request, failed_step)
