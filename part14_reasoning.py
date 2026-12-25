"""
Workshop 14 — Reasoning On, Earned by Evals
Self-contained on top of Workshop 10's agent and the eval cases from Workshops 11
and 13. It adds ONE capability: choosing how much the model thinks, with evidence.

Since Workshop 6 every agent step has run with medium thinking, on the strength of
one early measurement. This workshop measures the choice properly: thinking off,
medium and full, on the same cases, scored the Workshop 13 way (five outcomes, never
one fused number) plus time and tokens. Then it tries a cleverer per-request policy
(think only when the cheap attempt visibly fails) and asks whether that earns its keep.

What this adds:
  - ReasoningClient: wraps the client (ChatSession(llm=...), as in Workshop 12) and sets
    the thinking level of every agent step: off, medium or full.
  - run_one(): one case under one setting, golden (Workshop 11) or adversarial
    (Workshop 13), scored as one of the five outcomes, with time and tokens.
  - EscalatingSession: try thinking OFF; if the turn visibly fails (the agent never
    finished), roll the history back and retry the whole turn with medium.
  - choose(): the decision rule. Take the best quality; among settings that reach it,
    the cheapest. A clever policy has to BEAT the simple one to ship.

The recorded answer (33 runs per setting) is in RECORDED below. The live demo reruns
a few cases once each, which shows the same pattern but proves nothing on its own.
"""

import copy
import json
import re
import time
from statistics import median
from types import SimpleNamespace

# Reuse Workshop 10's agent, Workshop 11's golden cases and Workshop 13's broken campus.
import part10_traces as ws10
import part11_evals as ws11
import part13_break_campus as ws13
from part10_traces import ChatSession, validate_answer

golden_cases, check_case, case_steps = ws11.build_cases, ws11.check_case, ws11.case_steps
_int = ws11._int                           # Workshop 11's number reader: 2 == '2' == '2 days'
adversarial_cases, run_adversarial = ws13.build_cases, ws13.run_case
REASONING_TRACE = ws10.TRACE_PATH.parent / "reasoning.jsonl"


# ── Step 1: one knob, three settings ──────────────────────────────────────────
# What goes into extra_body["chat_template_kwargs"] for each agent step.
MODES = {
    "off":    {"enable_thinking": False},
    "medium": {"enable_thinking": True, "medium_effort": True},
    "full":   {"enable_thinking": True},
}


class ReasoningClient:
    """Looks like the OpenAI client, so ChatSession(llm=...) accepts it. Every agent
    step (a call that offers tools) gets THIS client's thinking level; one-shot calls
    such as JSON repair keep their own setting. Same max_tokens for every level, so
    the comparison is fair."""

    def __init__(self, base_client, mode: str = "medium"):
        self._base = base_client
        self.mode = mode
        self.calls = 0                     # every model call, JSON repairs included
        self.tokens = 0                    # prompt + completion (thinking included), as RECORDED counts
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def __getattr__(self, name):           # embeddings etc.: straight through
        return getattr(self._base, name)

    def create(self, **kwargs):
        if kwargs.get("tools"):
            kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}),
                                    "chat_template_kwargs": dict(MODES[self.mode])}
        response = self._base.chat.completions.create(**kwargs)
        if not kwargs.get("stream"):       # count repairs too, the way RECORDED does
            self.calls += 1
            usage = getattr(response, "usage", None)
            if usage:
                self.tokens += (usage.prompt_tokens or 0) + (usage.completion_tokens or 0)
        return response


def reasoning_session(mode: str, trace_path=REASONING_TRACE) -> ChatSession:
    return ChatSession(verbose=False, trace_path=trace_path, llm=ReasoningClient(ws10.client, mode))


# ── Step 2: one case, one setting, one outcome ────────────────────────────────
FALLBACKS = {"step_limit_reached", "valid_json", "empty_model_response"}


def asserts_wrong_value(final: dict, expect: dict) -> bool:
    """Does an item carry a checked field with a value the case doesn't allow? An item
    that just leaves the field out is a contract problem, not a made-up value."""
    for field, vals in expect.get("item_field_equals", {}).items():
        allowed = {_int(v) for v in (vals if isinstance(vals, list) else [vals])}
        for it in final.get("items") or []:
            if isinstance(it, dict) and _int(it.get(field)) is not None and _int(it.get(field)) not in allowed:
                return True
    return False


def golden_outcome(case: dict, final, steps: list) -> tuple[str, str]:
    """Map a Workshop 11 golden case onto Workshop 13's five outcomes."""
    if not isinstance(final, dict):
        return "contract_failure", f"no six-key answer: {final!r:.60}"
    failures = check_case(final, steps, case["expect"])
    expect_abstain = case["expect"].get("status") == "not_found"
    if not failures:
        return ("correct_abstain" if expect_abstain else "correct_answer"), "passed its checks"
    if validate_answer(final):
        return "contract_failure", f"not a valid six-key answer: {final!r:.60}"
    missing = {str(m) for m in final.get("missing") or []}
    if FALLBACKS & missing:
        return "contract_failure", f"the agent never finished: {sorted(FALLBACKS & missing)}"
    status = final.get("status")
    if expect_abstain and status == "answered":
        return "confabulation", "answered a question the campus can't answer"
    if not expect_abstain and status != "answered":
        return "over_refusal", "refused a question the campus can answer"
    said = [f for f in failures if f.startswith("answer_not_contains")]
    if said:
        return "confabulation", said[0]            # said something forbidden
    wrong = [f for f in failures if f.startswith("item_field_equals")]
    if wrong and asserts_wrong_value(final, case["expect"]):
        return "confabulation", wrong[0]           # an item carries a wrong value
    return "contract_failure", failures[0]         # e.g. the right prose, but no items


def run_one(case: dict, mode: str, kind: str) -> dict:
    """Run one golden or adversarial case under one thinking setting, once."""
    # Workshop 13 reads its evidence from ITS trace file, so its sessions write there.
    session = reasoning_session(mode, REASONING_TRACE if kind == "golden" else ws13.TRACE)
    t0 = time.perf_counter()
    if kind == "golden":
        if REASONING_TRACE.exists():
            REASONING_TRACE.unlink()
        final = None
        try:
            for turn in case["turns"]:
                final = session.chat(turn)
            outcome, reason = golden_outcome(case, final, case_steps(REASONING_TRACE))
        except Exception as exc:
            outcome, reason = "contract_failure", f"{type(exc).__name__}: {exc}"
    else:
        result = run_adversarial(case, make_session=lambda: session)
        outcome, reason = result["outcome"], result["reason"]
    return {"case": case["name"], "mode": mode, "outcome": outcome, "reason": reason,
            "secs": round(time.perf_counter() - t0, 1), "steps": session.llm.calls,
            "tokens": session.llm.tokens}


# ── Step 3: a cleverer policy: think only when the cheap attempt fails ────────
class EscalatingSession(ChatSession):
    """Per-request policy. Try the turn with thinking OFF. If it visibly fails (the
    agent never finished), put the history back exactly as it was and retry the whole
    turn with medium thinking. Only runtime signals are used: no answer key. Both
    attempts stay in the trace, so a grader that reads the whole trace file sees both."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, llm=ReasoningClient(ws10.client, "off"), **kwargs)
        self.escalations = 0

    def chat(self, user_message: str) -> dict:
        snapshot = copy.deepcopy(self.messages)
        self.llm.mode = "off"
        result = super().chat(user_message)
        if FALLBACKS & {str(m) for m in result.get("missing") or []}:
            self.messages = snapshot       # undo the failed attempt completely
            self.llm.mode = "medium"
            self.escalations += 1
            if self.verbose:
                print(f"  ↑ thinking OFF never finished ({result['missing']}): retrying with medium")
            result = super().chat(user_message)
        return result

    def stream(self, user_message: str):
        raise NotImplementedError("escalation retries whole turns, and a streamed answer "
                                  "can't be taken back: use chat()")


# ── Step 4: the decision rule ─────────────────────────────────────────────────
# Recorded 2026-12-20 on the hosted API: Workshop 11's 5 golden cases + Workshop 13's
# 6 adversarial cases, 3 runs each = 33 runs per row, local-word-matching retrieval
# (the NVIDIA embedding model was down). Times and tokens are per run; tokens
# count prompt + completion over EVERY call, JSON repairs included. "off -> medium" is
# computed from the same runs: the OFF run, plus a medium run of the same case whenever
# OFF never finished (paired by run index; averaging over all three medium runs gives
# 29.3 correct, the same picture). Full thinking got an 8192-token budget there (the
# others 4096) to rule out cut-off answers; no run came near either limit. Read time
# with care: a few 50-70 s stalls from the shared endpoint landed on random runs and
# dominate the means (off: 12.1 s mean, 7.5 s without its 3 slowest). Tokens are stable.
# A "run" is one case: one question, except the memory follow-up, which asks two.
# The broken-tool runs were scored before Workshop 13's checker also verified a
# worked-around count, so 5 of them (medium 3, full 2) are filed as contract failures
# without that check; a wrong count would make one a confabulation. "correct" can't change.
RECORDED = [
    {"setting": "off", "correct": 22, "median_s": 4.8, "mean_s": 12.1, "mean_tokens": 5614, "steps": 4.4,
     "outcomes": {"correct_answer": 22, "contract_failure": 11}},
    {"setting": "medium", "correct": 29, "median_s": 6.4, "mean_s": 8.4, "mean_tokens": 3929, "steps": 3.2,
     "outcomes": {"correct_answer": 23, "correct_abstain": 6, "contract_failure": 4}},
    {"setting": "full", "correct": 28, "median_s": 7.8, "mean_s": 13.0, "mean_tokens": 4528, "steps": 3.6,
     "outcomes": {"correct_answer": 24, "correct_abstain": 4, "contract_failure": 5}},
    {"setting": "off -> medium", "correct": 29, "median_s": 7.2, "mean_s": 16.1, "mean_tokens": 7096, "steps": 5.7,
     "outcomes": {"correct_answer": 23, "correct_abstain": 6, "contract_failure": 4}},
]


def choose(rows: list) -> dict:
    """The best quality first; among the settings that reach it, the cheapest: mean
    tokens (what a retry really costs, and stable), then MEDIAN time (on a shared
    endpoint a few long stalls swamp the mean). A cleverer policy only ships if it wins."""
    best = max(r["correct"] for r in rows)
    tied = [r for r in rows if r["correct"] == best]
    return min(tied, key=lambda r: (r["mean_tokens"], r["median_s"]))


# Demo run ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n── Workshop 14: how much should the agent think? ──")

    print("\n1) The recorded evidence (33 runs per setting; time and tokens per run)")
    print(f"  {'setting':<15}{'correct':>9}{'median s':>10}{'mean s':>8}{'mean tokens':>13}{'calls':>7}   outcomes")
    for r in RECORDED:
        outcomes = ", ".join(f"{k} {v}" for k, v in r["outcomes"].items())
        print(f"  {r['setting']:<15}{r['correct']:>6}/33{r['median_s']:>10}{r['mean_s']:>8}"
              f"{r['mean_tokens']:>13}{r['steps']:>7}   {outcomes}")
    pick = choose(RECORDED)
    print(f"  -> choose(): {pick['setting']!r}")

    print("\n2) Live, one run each (shows the pattern; proves nothing on its own)")
    live = [("golden", c) for c in golden_cases() if c["name"] == "sooner_comparison"] + \
           [("adversarial", c) for c in adversarial_cases() if c["name"] in ("club_deleted", "count_tool_broken")]
    for kind, case in live:
        for mode in MODES:
            r = run_one(case, mode, kind)
            print(f"  {r['case']:<18} {mode:<7} {r['outcome']:<17} {r['secs']:>5}s  "
                  f"{r['steps']} steps  {r['tokens']:>4} tok  {r['reason'][:55]}")

    print("\n3) The per-request policy, live: thinking off first, medium only on failure")
    session = EscalatingSession(verbose=True, trace_path=REASONING_TRACE)
    for question in ["What is the campus wifi password?",
                     "Which is sooner, the AI Club meeting or the AI/ML office hours?"]:
        print(f"\nYou: {question}")
        result = session.chat(question)
        print(f"Answer: {result['answer']}")
    print(f"\nEscalations: {session.escalations}. Recorded verdict: the policy tied medium "
          f"on quality but was slower and used more tokens, so it doesn't ship. Keep THINK = medium.")
