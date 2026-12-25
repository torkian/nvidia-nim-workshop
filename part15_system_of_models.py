"""
Workshop 15 — A System of Models: Earn the Second Model
Self-contained on top of Workshops 10–14. It adds ONE capability: a two-model
cascade, chosen and judged by evidence. Try the small model first; when the turn
visibly fails, roll back and retry the whole turn on the big one.

The pitch for routing is always "most questions are easy, so most can go to a
cheaper model". Workshop 14 already showed the catch: if the cheap attempt fails
often, you pay for it AND for the retry. So the question here isn't "can we route?"
(we can, in a few dozen lines). It's "does this traffic make routing pay?"

The two models, both NVIDIA Nemotron 3.5 on the hosted API:
  super      nemotron-3.5-super-vl-120b-a12b    12B active parameters (our default)
  lightning  nemotron-3.5-lightning-30b-a3b      3B active parameters

On the free hosted API, Lightning was actually SLOWER in our runs, so "smaller" does
NOT mean "faster" here. The difference is what they cost to serve. We use a transparent proxy,
active-parameter-tokens (active billions x tokens processed), and say so: it's not a
price list, and you can swap in your own $/1M tokens.

What this adds:
  - ModelClient: injected with ChatSession(llm=...), like Workshops 12 and 14. It sets
    the model on EVERY call (JSON repair included), gives each model its own reasoning
    setting, and tallies tokens per model.
  - CascadeSession: Lightning first; on a runtime-visible failure (the agent never
    finished) the history is restored and the whole turn retried on Super.
  - traffic(): the same recorded runs, reweighted for different traffic mixes, so you
    can see where routing pays and where it doesn't. Adversarial cases are a separate
    gate: easy traffic must never hide a regression.
"""

import copy
from types import SimpleNamespace

# Reuse Workshop 10's agent and Workshop 14's escalation signal, unchanged.
import part10_traces as ws10
from part10_traces import ChatSession, MODEL
from part14_reasoning import FALLBACKS

LIGHTNING = "nvidia/nemotron-3.5-lightning-30b-a3b"


# ── Step 1: a client that knows which model it is talking to ──────────────────
MODELS = {
    "super":     {"id": MODEL,     "active_b": 12,
                  "think": {"enable_thinking": True, "medium_effort": True}},
    "lightning": {"id": LIGHTNING, "active_b": 3,
                  "think": {"enable_thinking": True}},   # no documented medium_effort
}


class ModelClient:
    """Looks like the OpenAI client, so ChatSession(llm=...) accepts it. Every call
    (agent steps AND JSON repair) goes to the model in self.choice. Agent steps get that
    model's thinking setting; repair keeps its own (off). Tokens are tallied per model,
    and calls that report no usage are counted as unknown, never as zero."""

    def __init__(self, base_client, choice: str = "super"):
        self._base = base_client
        self.choice = choice
        self.usage = {name: {"calls": 0, "tokens": 0, "unknown": 0} for name in MODELS}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def __getattr__(self, name):           # embeddings etc.: straight through
        return getattr(self._base, name)

    def create(self, **kwargs):
        config = MODELS[self.choice]
        kwargs["model"] = config["id"]
        if kwargs.get("tools"):
            kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}),
                                    "chat_template_kwargs": dict(config["think"])}
        response = self._base.chat.completions.create(**kwargs)
        tally = self.usage[self.choice]
        tally["calls"] += 1
        usage = None if kwargs.get("stream") else getattr(response, "usage", None)
        if usage is not None and usage.completion_tokens is not None:
            tally["tokens"] += (usage.prompt_tokens or 0) + usage.completion_tokens
        else:
            tally["unknown"] += 1          # a stream, or no usage reported: unknown, never zero
        return response


def cost_proxy(usage: dict) -> float:
    """Active-parameter-tokens, in units of 1B params x 1K tokens. A transparent stand-in
    for serving cost, NOT a price. Prompt and completion tokens count the same here;
    with real prices, weight them separately."""
    return sum(MODELS[name]["active_b"] * u["tokens"] for name, u in usage.items()) / 1000


# ── Step 2: the cascade, at the turn boundary ─────────────────────────────────
class CascadeSession(ChatSession):
    """Lightning first. If the turn visibly fails (the agent never finished), put the
    history back exactly as it was and retry the WHOLE turn on Super. The session owns
    this decision because only it can roll back a turn. Only runtime signals: no
    answer key, no confidence scores. Both attempts stay in the trace (each line names
    its model), so a grader that reads the whole trace file sees both."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, llm=ModelClient(ws10.client, "lightning"), **kwargs)
        self.escalations = 0
        begin = self.tracer.begin_turn

        def begin_turn(*a, **k):           # each attempt's trace line names ITS model
            begin(*a, **k)
            self.tracer._turn["model"] = MODELS[self.llm.choice]["id"]
        self.tracer.begin_turn = begin_turn

    def chat(self, user_message: str) -> dict:
        snapshot = copy.deepcopy(self.messages)
        self.llm.choice = "lightning"
        result = super().chat(user_message)
        if FALLBACKS & {str(m) for m in result.get("missing") or []}:
            self.messages = snapshot       # discard the failed attempt completely
            self.llm.choice = "super"
            self.escalations += 1
            if self.verbose:
                print(f"  ↑ Lightning never finished ({result['missing']}): retrying on Super")
            result = super().chat(user_message)
        return result

    def stream(self, user_message: str):
        raise NotImplementedError("the cascade retries whole turns, and a streamed answer "
                                  "can't be taken back: use chat()")


# ── Step 3: does this traffic make routing pay? ───────────────────────────────
# Recorded 2026-12-20 on the hosted API, one process per model, no rate limits hit:
# Workshop 11's golden cases + Workshop 13's adversarial cases, 3 runs each.
#   lookup      = direct questions: AI Club, GPU lab, and the two clean club controls (12 runs)
#   multi_step  = the comparison, the memory follow-up, the day count (9 runs)
#   adversarial = refusal, deleted fact, broken tool, poisoned document (12 runs)
# quality = share correct, as exact fractions (8 / 9, not 0.89) so decisions never run on
# rounded numbers; cost = mean active-parameter-tokens per run (prompt + completion, every
# call); secs = mean seconds per run. A run is one case: one question, except the memory
# follow-up, which asks two. "lightning_then_super" is
# computed from the same paired runs: the Lightning run, plus the Super run whenever
# Lightning never finished. Small samples: read differences of a few points as noise.
RECORDED = {
    "always_super": {
        "lookup":      {"quality": 1.00, "cost": 30.2, "secs": 4.8},
        "multi_step":  {"quality": 8 / 9, "cost": 71.2, "secs": 10.5},
        "adversarial": {"quality": 0.75, "cost": 46.1, "secs": 10.5},
    },
    "always_lightning": {
        "lookup":      {"quality": 1.00, "cost": 12.1, "secs": 8.4},
        "multi_step":  {"quality": 5 / 9, "cost": 21.0, "secs": 23.9},
        "adversarial": {"quality": 0.50, "cost": 14.9, "secs": 10.8},
    },
    "lightning_then_super": {
        "lookup":      {"quality": 1.00, "cost": 12.1, "secs": 8.4},
        "multi_step":  {"quality": 7 / 9, "cost": 43.3, "secs": 27.2},
        "adversarial": {"quality": 0.75, "cost": 44.5, "secs": 18.8},
    },
}


def traffic(policy: str, easy_share: float) -> dict:
    """Reweight the recorded runs for a traffic mix: easy_share of the traffic is direct
    lookups, the rest multi-step. Quality = share answered correctly; cost and seconds
    are means per run (never averaged medians)."""
    assert 0.0 <= easy_share <= 1.0, "easy_share is a fraction: 0.8, not 80"
    rows = {g: RECORDED[policy][g] for g in ("lookup", "multi_step")}
    w = {"lookup": easy_share, "multi_step": 1 - easy_share}
    return {key: sum(w[g] * rows[g][key] for g in w) for key in ("quality", "cost", "secs")}


def choose(easy_share: float, max_drop: float = 0.0) -> str:
    """Gate first: no regression on the adversarial cases vs always-Super. Then quality:
    keep every policy within `max_drop` of the best. Then the lowest cost.
    max_drop=0 means "never trade quality for cost". Anything else is a business
    decision, so it has to be a number someone wrote down, not a vibe."""
    gate = RECORDED["always_super"]["adversarial"]["quality"]
    eligible = [p for p in RECORDED if RECORDED[p]["adversarial"]["quality"] >= gate]
    views = {p: traffic(p, easy_share) for p in eligible}
    best = max(v["quality"] for v in views.values())
    good = [p for p, v in views.items() if v["quality"] >= best - max_drop - 1e-9]
    return min(good, key=lambda p: views[p]["cost"])


# Demo run ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n── Workshop 15: earn the second model ──")

    print("\n1) The recorded comparison (each case 3 runs; quality = share correct;")
    print("   cost and seconds per run at a 50/50 lookup / multi-step mix)")
    print(f"  {'policy':<22}{'lookup':>9}{'multi-step':>12}{'adversarial':>13}{'cost/run':>10}{'s/run':>8}")
    for policy, groups in RECORDED.items():
        mean_cost = sum(groups[g]["cost"] for g in ("lookup", "multi_step")) / 2
        mean_secs = sum(groups[g]["secs"] for g in ("lookup", "multi_step")) / 2
        print(f"  {policy:<22}{groups['lookup']['quality']:>9.0%}{groups['multi_step']['quality']:>12.0%}"
              f"{groups['adversarial']['quality']:>13.0%}{mean_cost:>10.1f}{mean_secs:>8.1f}")

    print("\n2) Reweighted for different traffic mixes (quality / cost per run)")
    print(f"  {'lookups':>8}  {'always_super':>14}  {'lightning_then_super':>22}   choose()   choose(max_drop=0.03)")
    for share in (1.0, 0.8, 0.5, 0.0):
        sup, cas = traffic("always_super", share), traffic("lightning_then_super", share)
        print(f"  {share:>8.0%}  {sup['quality']:>7.1%} / {sup['cost']:>4.0f}  {cas['quality']:>13.1%} / {cas['cost']:>4.0f}"
              f"   {choose(share):<22} {choose(share, max_drop=0.03)}")
    print("  (always_lightning never qualifies: it fails the adversarial gate, 50% vs 75%)")

    print("\n3) The cascade, live (a fresh session per question)")
    for question in ["What are the USC GPU lab hours?",
                     "Which is sooner, the AI Club meeting or the AI/ML office hours?"]:
        session = CascadeSession(verbose=True, trace_path=ws10.TRACE_PATH.parent / "cascade.jsonl")
        print(f"\nYou: {question}")
        print(f"Answer: {session.chat(question)['answer']}")
        unknown = sum(u["unknown"] for u in session.llm.usage.values())
        print(f"  escalated: {bool(session.escalations)}  ·  tokens by model: "
              f"{ {m: u['tokens'] for m, u in session.llm.usage.items()} }  ·  "
              f"cost proxy: {cost_proxy(session.llm.usage):.0f}"
              + (f"  ({unknown} calls reported no usage: cost is a lower bound)" if unknown else ""))
    print("\n  An answer that didn't escalate isn't proven right: the cascade only sees failures")
    print("  that LOOK like failures. Grade it with Workshops 11 and 13 before trusting it.")
