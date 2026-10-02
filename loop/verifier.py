"""Three-layer verifier for one completion criterion.

1. Deterministic evidence check: clear failures cost no model call.
2. Judge probability bands: accept or reject the confident cases.
3. Independent LLM checker: only for the uncertain middle band.

The verifier reads tool output only, never the agent's own claims.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from harness.agent import HarnessedAgent
from harness.config import LoopConfig
from harness.jev import Judge, JudgeError, q_satisfied
from harness.types import ModelRequest, RunContext

from .state import POLICY_BLOCKS

CHECKER_PROMPT = ("You independently check one completion criterion. Use only the tool outputs given. "
                  "Return JSON {\"satisfied\": true|false}.")


@dataclass
class Verdict:
    passed: bool
    layer: str            # deterministic | judge | checker
    reason: str
    p: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class Verifier:
    def __init__(self, agent: HarnessedAgent, judge: Judge, config: LoopConfig,
                 checker_model: str | None = "checker"):
        self.agent, self.judge, self.config = agent, judge, config
        self.checker_model = checker_model if checker_model in agent.models else None

    # layer 1 ------------------------------------------------------------
    @staticmethod
    def deterministic(step: dict, evidence: list[dict], results: list[dict]) -> Verdict | None:
        for r in results:
            if r.get("error_kind") in POLICY_BLOCKS:
                return Verdict(False, "deterministic", r["error_kind"])
        if not evidence:
            errors = [r.get("error_kind") for r in results if r.get("error_kind")]
            return Verdict(False, "deterministic", f"no tool evidence ({', '.join(errors) or 'no tool call'})")
        text = json.dumps(evidence).lower()
        facts = step["criterion"]["required_facts"]
        if not any(str(f).lower() in text for f in facts):
            return Verdict(False, "deterministic", "none of the required facts appear in the evidence")
        return None

    # layers 2 + 3 -------------------------------------------------------
    def verify(self, ctx: RunContext, step: dict, evidence: list[dict], results: list[dict]) -> Verdict:
        verdict = self.deterministic(step, evidence, results)
        if verdict:
            return verdict
        try:
            p = self.judge.ask({"criterion": step["criterion"], "evidence": evidence},
                               {"satisfied": q_satisfied()})["satisfied"]
        except JudgeError:
            p = None                                   # no judge -> go straight to the checker
        if p is not None and p >= self.config.accept_at:
            return Verdict(True, "judge", "high-confidence pass", p)
        if p is not None and p <= self.config.reject_at:
            return Verdict(False, "judge", "high-confidence fail", p)
        return self._checker(ctx, step, evidence, p)

    def _checker(self, ctx, step, evidence, p) -> Verdict:
        req = ModelRequest(
            messages=[{"role": "system", "content": CHECKER_PROMPT},
                      {"role": "user", "content": json.dumps({"criterion": step["criterion"],
                                                              "evidence": evidence})}],
            purpose="verify", model=self.checker_model,
            metadata={"criterion": step["criterion"], "evidence": evidence})
        resp = self.agent.call_model(ctx, req)
        try:
            ok = json.loads(resp.content)["satisfied"]
            if not isinstance(ok, bool):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            return Verdict(False, "checker", "checker returned an invalid verdict (fail closed)", p)
        return Verdict(ok, "checker", "uncertain band resolved by independent checker", p)
