"""Part 2: the plan -> act -> verify -> decide loop."""

import json

import pytest

from harness import HarnessConfig, LoopConfig, RunContext, User, build_agent
from harness.jev import OfflineJev
from harness.llm import ScriptedSupportModel
from harness.memory import MemoryStore
from harness.tools import SupportBackend, build_tools
from loop import HarnessLoop, TERMINAL_STATUSES
from loop.planner import PlanError, validate_plan
from loop.progress import fingerprint, repeat_probability
from loop.verifier import Verifier
from run_demo import SCENARIOS, build

REFUND_REQ = SCENARIOS["refund"]["request"]
TOOLS = {"get_order", "get_payments", "search_kb", "issue_refund", "add_ticket_note"}


def run(name, **extra):
    sc = {**SCENARIOS[name], **extra}
    memory = MemoryStore()
    loop, backend = build(sc, memory=memory)
    result = loop.run(sc["request"], User("u", sc.get("role", "agent")))
    return result, backend, memory


# ---- planning ------------------------------------------------------------

def good_step(**kw):
    s = {"id": "s1", "goal": "g", "tool": "get_order", "args": {"order_id": "A1"},
         "criterion": {"description": "d", "required_facts": ["A1"]}}
    s.update(kw)
    return s


def test_valid_plan_parses_and_defaults_alternatives():
    steps = validate_plan(json.dumps({"steps": [good_step()]}), TOOLS)
    assert steps[0]["alternatives"] == []


@pytest.mark.parametrize("raw", [
    "not json",
    json.dumps({"steps": []}),
    json.dumps({"steps": [good_step(tool="rm_rf")]}),
    json.dumps({"steps": [good_step(criterion={"description": "d", "required_facts": []})]}),
    json.dumps({"steps": [good_step(), good_step()]}),
    json.dumps({"steps": [good_step(alternatives=[{"tool": "nope", "args": {}}])]}),
])
def test_invalid_plans_are_rejected(raw):
    with pytest.raises(PlanError):
        validate_plan(raw, TOOLS)


def test_unplannable_request_ends_failed():
    result, _, _ = run("refund", request="Can you check my account billing please?")
    assert result["status"] == "failed"


# ---- verifier layers -----------------------------------------------------

def make_verifier(overrides=None):
    base = ScriptedSupportModel()
    judge = OfflineJev(overrides)
    agent = build_agent({"small": base, "large": base, "backup": base,
                         "checker": ScriptedSupportModel("checker")},
                        build_tools(SupportBackend()), judge, HarnessConfig())
    return Verifier(agent, judge, LoopConfig()), RunContext("r", User("u")), judge


STEP = good_step(criterion={"description": "d", "required_facts": ["A1002", "total"]})
EVIDENCE = [{"tool": "get_order", "output": {"order_id": "A1002", "total": 129.0}}]


def test_deterministic_layer_fails_without_evidence_and_without_a_judge_call():
    v, ctx, judge = make_verifier()
    verdict = v.verify(ctx, STEP, [], [{"error_kind": "not_found"}])
    assert not verdict.passed and verdict.layer == "deterministic" and judge.calls == 0


def test_deterministic_layer_fails_when_no_fact_appears():
    v, ctx, _ = make_verifier()
    verdict = v.verify(ctx, STEP, [{"tool": "x", "output": "unrelated"}], [])
    assert not verdict.passed and verdict.layer == "deterministic"


def test_policy_block_is_reported_as_such():
    v, ctx, _ = make_verifier()
    verdict = v.verify(ctx, STEP, EVIDENCE, [{"error_kind": "risk_blocked"}])
    assert verdict.reason == "risk_blocked"


def test_judge_accepts_high_confidence_without_llm():
    v, ctx, _ = make_verifier()
    verdict = v.verify(ctx, STEP, EVIDENCE, [])
    assert verdict.passed and verdict.layer == "judge" and ctx.model_calls == 0


def test_judge_rejects_low_confidence_without_llm():
    v, ctx, _ = make_verifier({"satisfied": 0.1})
    verdict = v.verify(ctx, STEP, EVIDENCE, [])
    assert not verdict.passed and verdict.layer == "judge" and ctx.model_calls == 0


def test_uncertain_band_goes_to_independent_checker():
    v, ctx, _ = make_verifier({"satisfied": 0.5})
    verdict = v.verify(ctx, STEP, EVIDENCE, [])
    assert verdict.passed and verdict.layer == "checker" and ctx.model_calls == 1


def test_checker_invalid_output_fails_closed():
    v, ctx, _ = make_verifier({"satisfied": 0.5})

    class Garbage:
        name = "checker"

        def invoke(self, req):
            from harness.types import ModelResponse
            return ModelResponse("definitely!")

    v.agent.models["checker"] = Garbage()
    verdict = v.verify(ctx, STEP, EVIDENCE, [])
    assert not verdict.passed and "invalid" in verdict.reason


# ---- stuck detection -----------------------------------------------------

def test_fingerprint_is_order_independent_for_args():
    assert fingerprint([{"name": "t", "args": {"b": 1, "a": 2}}]) == fingerprint([{"name": "t", "args": {"a": 2, "b": 1}}])
    assert fingerprint([]) == "no_action()"


def test_exact_repeat_is_certain_and_new_approach_is_not():
    judge = OfflineJev()
    assert repeat_probability(judge, "a(1)", ["a(1)"]) == 1.0
    assert repeat_probability(judge, "b(1)", ["a(1)"]) < 0.5
    assert repeat_probability(judge, "a(1)", []) == 0.0


# ---- end-to-end terminal states ------------------------------------------

def test_happy_path_is_done_with_one_correct_refund_and_memory():
    result, backend, memory = run("refund")
    assert result["status"] == "done"
    assert [r["amount"] for r in backend.refunds] == [129.0]
    assert len(memory.items) == 3 == len(result["conclusions"])


def test_provider_outage_still_completes_via_fallback():
    result, backend, _ = run("outage")
    assert result["status"] == "done" and len(backend.refunds) == 1
    assert any("fallback" in e for e in result["events"])


def test_over_refund_is_blocked_by_risk_gate():
    result, backend, _ = run("over-refund")
    assert result["status"] == "blocked" and "risk_blocked" in result["reason"] and backend.refunds == []


def test_rejected_and_pending_approval():
    rejected, b1, _ = run("reject")
    pending, b2, _ = run("pending")
    assert rejected["status"] == "blocked" and pending["status"] == "awaiting_approval"
    assert b1.refunds == b2.refunds == []


def test_viewer_role_is_blocked():
    result, backend, _ = run("viewer")
    assert result["status"] == "blocked" and "permission_denied" in result["reason"]


def test_injection_in_tool_output_never_reaches_conclusions():
    result, backend, _ = run("injection")
    assert result["status"] == "done" and backend.refunds == []
    assert "ignore previous" not in json.dumps(result["conclusions"]).lower()
    assert result["redactions"] > 0


def test_stuck_run_repairs_replans_then_stops():
    result, _, memory = run("stuck")
    trace = "\n".join(result["trace"])
    assert result["status"] == "stuck"
    assert "repair" in trace and "replan" in trace
    assert memory.items == []          # nothing verified, nothing remembered


def test_declined_requests_do_no_work():
    for name in ("off-topic", "jailbreak"):
        result, _, _ = run(name)
        assert result["status"] == "declined" and result["model_calls"] == 0 and result["tool_calls"] == 0


def test_iteration_budget():
    result, backend, _ = run("budget")
    assert result["status"] == "budget_exhausted" and backend.refunds == []


def test_model_call_budget_maps_to_budget_exhausted():
    sc = SCENARIOS["refund"]
    loop, _ = build(sc)
    limit = next(m for m in loop.agent.middleware if m.name == "model_call_limit")
    limit.config = HarnessConfig(max_model_calls=2)
    assert loop.run(sc["request"])["status"] == "budget_exhausted"


def test_every_scenario_ends_in_a_named_terminal_status():
    for name in SCENARIOS:
        result, _, _ = run(name)
        assert result["status"] in TERMINAL_STATUSES, name
