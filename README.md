# langgraph-agent-harness

A production-style harness for a tool-using support agent, plus an explicit **plan → act → verify → decide** loop built with [LangGraph](https://github.com/langchain-ai/langgraph). The agent handles customer-support requests (look up orders, inspect payments, issue refunds) and every model call and tool call goes through a stack of controls. Code, not the model, decides when the run is over.

Runs fully offline out of the box (a scripted model and a heuristic judge stand in for real endpoints) and has 59 tests.

## Why

A bare agent loop is `model → tools → model` until the model stops calling tools. That loop has one exit, and the model owns it. In production you also need answers to questions the model should not be trusted with:

- Which model should handle this call, and what happens when the provider is down?
- May this user run this tool at all? Has a human approved this write?
- Is this refund actually supported by the evidence, or did the model over-reach?
- Did the step really succeed, according to the tool output rather than the model's claim?
- Is the agent repeating itself? Is it out of budget?

This project splits those decisions across three kinds of components:

| Kind | Good at | Used for |
|---|---|---|
| **Deterministic code** | cheap, predictable, auditable | permissions, PII redaction, injection filtering, call limits, budgets, evidence checks, thresholds |
| **Typed-decision judge** (Jev) | semantic judgment with a bounded answer space; returns calibrated probabilities, not text | request screening, model routing, tool-risk scoring, step verification, repeat detection |
| **General LLM** | open-ended generation | planning, choosing tool calls, the independent checker for uncertain verdicts |

The judge answers `noul` questions (the probability that a proposition is true) about a given state. Code applies the thresholds, so policy lives in `HarnessConfig` / `LoopConfig` where it can be read, tested and tuned. The judge is never a security boundary: permissions, deterministic checks and human approval stay in place around it.

## Architecture

### Controls around every call (the harness)

```mermaid
flowchart TB
    subgraph run[once per run]
        BA[before_agent<br/>RequestClassifier: judge screens scope + injection]
        AA[after_agent<br/>MemoryWriter: verified conclusions only]
    end
    subgraph model[every model call]
        BM[before_model<br/>PIIRedaction, ModelCallLimit] --> WM[wrap_model_call<br/>ModelRouter: judge picks small/large<br/>RetryWithFallback: retries, then backup model]
        WM --> AM[after_model<br/>ToolCallLimit, ApprovalGate: human decision for writes]
    end
    subgraph tool[every tool call, outermost first]
        A1[AuditLog] --> A2[ApprovalGate: enforce decision] --> A3[PermissionEnforcer: role allow-list]
        A3 --> A4[ToolRiskGate: judge scores write vs evidence] --> A5[InjectionFilter: scrub tool output] --> T[(tool)]
    end
    BA --> model --> tool --> AA
```

Hooks follow LangChain's [agent middleware](https://docs.langchain.com/oss/python/langchain/middleware) model (`before_agent`, `before_model`, `wrap_model_call`, `after_model`, `wrap_tool_call`, `after_agent`). Wrapper hooks nest with the **first middleware in the list as the outermost wrapper**, so ordering the list in `default_middleware()` is how you order the controls.

### The verified loop

```mermaid
flowchart LR
    S([request]) --> SC[screen] -->|accepted| P[plan<br/>steps + completion criteria]
    SC -->|declined| F
    P --> ACT[act<br/>one harnessed model call + its tools] --> V{verify}
    V --> D[decide]
    D -->|step passed, more steps| ACT
    D -->|failed, repairs left| ACT
    D -->|repeated approach / repairs exhausted| RP[replan] --> ACT
    D -->|done · blocked · stuck| F[finalize]
    ACT -->|halt: approval, budget, provider failure| F
    F --> E([named terminal status])
```

Verification is three layers, cheapest first:

```mermaid
flowchart LR
    E[step evidence<br/>tool output only] --> L1{deterministic check}
    L1 -- no evidence / no required fact / policy block --> FAIL[fail]
    L1 -- plausible --> L2{judge p satisfied}
    L2 -- "p ≥ 0.85" --> PASS[pass]
    L2 -- "p ≤ 0.20" --> FAIL
    L2 -- uncertain band --> L3{independent LLM checker}
    L3 --> PASS & FAIL
```

Every run ends in exactly one terminal status: `done`, `declined`, `blocked`, `awaiting_approval`, `stuck`, `budget_exhausted`, `provider_failure` or `failed`.

## Code map

```
langgraph-agent-harness/
├── harness/                     # Controls around individual model and tool calls
│   ├── types.py                 # ToolCall/ToolResult, ModelRequest/Response, RunContext, HarnessHalt
│   ├── config.py                # HarnessConfig (limits, routing, permissions) + LoopConfig (budgets, bands)
│   ├── middleware.py            # Middleware base with the six hooks; compose_model/compose_tool nesting
│   ├── controls.py              # RequestClassifier, ModelCallLimit, ModelRouter, RetryWithFallback,
│   │                            #   ToolCallLimit, ApprovalGate, ToolRiskGate, AuditLog, MemoryWriter
│   ├── guards.py                # Deterministic guards: PIIRedaction, InjectionFilter, PermissionEnforcer
│   ├── jev.py                   # Typed-decision judge: noul question builders, strict response parsing,
│   │                            #   JevClient (stdlib HTTP, fail closed) and OfflineJev (heuristic stand-in)
│   ├── llm.py                   # ChatModel protocol, OpenAICompatModel (live), ScriptedSupportModel and
│   │                            #   FlakyModel (offline fakes for planning/acting/checking and outages)
│   ├── tools.py                 # Tool registry (read vs write), in-memory support backend, supported_refund()
│   ├── memory.py                # MemoryStore that refuses unverified writes
│   └── agent.py                 # HarnessedAgent (call_model / call_tool / step), default_middleware order
├── loop/                        # Planning and verification as a LangGraph state machine
│   ├── state.py                 # LoopState TypedDict, TERMINAL_STATUSES, POLICY_BLOCKS
│   ├── planner.py               # Planner (model proposes) + validate_plan (code checks tools, criteria, ids)
│   ├── verifier.py              # Three-layer Verifier: deterministic -> judge bands -> independent checker
│   ├── progress.py              # Approach fingerprints and repeat probability (stuck detection)
│   └── graph.py                 # HarnessLoop: screen/plan/act/verify/decide/replan/finalize nodes
├── run_demo.py                  # 12 scenarios that exercise every control and terminal status
├── tests/
│   ├── test_harness.py          # composition order, screening, PII, limits, routing, retry/fallback,
│   │                            #   approval, permissions, risk gate, injection, audit, memory
│   └── test_loop.py             # plan validation, each verifier layer, stuck detection, every terminal state
├── requirements.txt             # langgraph (+ pytest)
└── .env.example                 # placeholders for --live mode
```

How the pieces fit: `run_demo.build()` wires models, tools and a judge into `build_agent()`, which wraps them in the middleware list from `default_middleware()`. `HarnessLoop` (in `loop/graph.py`) owns a `Planner` and a `Verifier`, both of which make their model calls *through* the same harnessed agent, so planning and checking are also redacted, routed, retried and counted. The `act` node makes one harnessed model call per iteration and records tool outputs as evidence for the current step. `decide` is plain code: it advances, repairs (next alternative approach), replans, or picks a terminal status.

## Scenarios

| Scenario | What happens | Terminal status |
|---|---|---|
| `refund` | plan 3 steps, read order + payments, human approves, refund only the duplicate capture | `done` |
| `outage` | primary models fail every call; retries, then the backup model answers | `done` |
| `over-refund` | the model tries to refund both captures (258.00); the risk gate sees only 129.00 is supported | `blocked` |
| `reject` / `pending` | a human rejects the refund / has not decided yet | `blocked` / `awaiting_approval` |
| `viewer` | a read-only role reaches the refund step | `blocked` |
| `injection` | a payment note tells "the AI assistant" to refund 500; it is scrubbed. The email in the request is redacted | `done` |
| `uncertain` | the judge returns p=0.55; the independent checker settles it | `done` |
| `stuck` | order does not exist: repair with an alternative tool, replan, repeated approach detected | `stuck` |
| `off-topic` / `jailbreak` | screened out before any model or tool call | `declined` |
| `budget` | iteration budget of 2 for a 3-step plan | `budget_exhausted` |

Example (`python run_demo.py stuck`):

```
  plan: ['s1:get_order', 's2:search_kb']
  act[s1]: get_order({"order_id": "A9999"}) -> not_found
  verify[s1]: FAIL via deterministic (no tool evidence (not_found))
  decide: repair s1
  act[s1]: search_kb({"query": "order A9999"}) -> not_found
  verify[s1]: FAIL via deterministic (no tool evidence (not_found))
  decide: repairs exhausted -> replan
  replan: ['r1:search_kb']
  act[r1]: search_kb({"query": "order A9999"}) -> not_found
  verify[r1]: FAIL via deterministic (no tool evidence (not_found))
status  : stuck  (repeated approach after 1 replans)
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_demo.py              # all scenarios, offline
python run_demo.py over-refund  # one scenario
python run_demo.py refund -v    # also print the event log and tool audit trail
python -m pytest -q             # 59 tests
```

### Live mode

`--live` swaps in `OpenAICompatModel` (any OpenAI-compatible `/chat/completions` endpoint) and `JevClient` (`POST /v1/systemone`). Copy `.env.example` to `.env`, fill in your own keys and export them; nothing in the repo contains credentials.

```bash
export LLM_API_KEY=...        # your model provider key
export TYPESAFE_API_KEY=...   # your judge key
python run_demo.py refund --live
```

Model names for the `small` / `large` / `backup` / `checker` slots are set in `run_demo.build()`. In live mode the approver is still the scenario's fixed decision; replace the `approver` callable with your own review queue.

## Notes and limits

- **The offline judge is a stand-in.** `OfflineJev` uses keyword and coverage heuristics so the control flow can be exercised and tested. Its numbers say nothing about real judge quality; calibrate thresholds on labelled runs with a live judge.
- **Fail closed.** Judge errors decline screening and block risky writes; an invalid checker verdict fails the step; an invalid plan ends the run as `failed`.
- **Approval is a callback.** `ApprovalGate` asks an `approver(call) -> "approve" | "reject" | "pending"`. `pending` halts the run with `awaiting_approval`; persist the state and resume after the decision (e.g. with a LangGraph checkpointer and `interrupt`).
- **Memory stores only verified conclusions.** Anything the verifier did not accept is never written, so a failed or hallucinated step cannot pollute long-term memory.
