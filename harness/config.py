"""Every limit and threshold in one place, so policy is visible and testable."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HarnessConfig:
    # model-call controls
    max_model_calls: int = 30
    max_tool_calls: int = 20
    retries: int = 2
    backoff_seconds: float = 0.0       # set > 0 in production; 0 keeps tests fast
    small_model: str = "small"
    large_model: str = "large"
    fallback_models: list[str] = field(default_factory=lambda: ["backup"])
    route_to_large_at: float = 0.6     # Jev p(complex) >= this -> large model

    # request screening (before_agent)
    min_in_scope: float = 0.5
    max_request_injection: float = 0.8

    # tool controls
    write_tools_need_approval: bool = True
    max_tool_risk: float = 0.7         # Jev p(risky) >= this -> blocked

    # role -> tools it may call
    permissions: dict[str, set[str]] = field(default_factory=lambda: {
        "viewer": {"get_order", "get_payments", "search_kb"},
        "agent": {"get_order", "get_payments", "search_kb", "add_ticket_note", "issue_refund"},
        "supervisor": {"get_order", "get_payments", "search_kb", "add_ticket_note", "issue_refund"},
    })


@dataclass
class LoopConfig:
    max_iterations: int = 12           # act->verify cycles across the whole run
    max_repairs_per_step: int = 1
    max_replans: int = 1
    # verifier probability bands
    accept_at: float = 0.85            # Jev p(satisfied) >= accept_at -> pass without LLM
    reject_at: float = 0.20            # Jev p(satisfied) <= reject_at -> fail without LLM
    stuck_at: float = 0.8              # Jev p(repeat) >= stuck_at -> same approach again
