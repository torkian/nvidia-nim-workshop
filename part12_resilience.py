"""
Workshop 12 — Survive the Real API: Retries, Failover, and a Budget Kill-Switch
Self-contained on top of Workshop 10's traced ChatSession. It adds ONE capability:
every model call goes through a wrapper that looks at each failure and makes exactly
one of three decisions:

    RETRY       the same request can succeed later      429, 5xx, timeout, dropped connection
    FAIL OVER   this model can't serve us: use another  410 Gone, 404, 400 "DEGRADED"
    STOP        retrying only wastes time or money      other 400s, 401/403, budget spent

This series lived every row of that table. Both of its original models were retired
mid-series (HTTP 410), and the embedding endpoint went "DEGRADED". Code that calls
create() and hopes works fine, right up until the day it doesn't.

What this adds, all plain Python:
  - classify(exc): the three-way decision above.
  - retry_delay(): honors Retry-After (seconds or an HTTP date); otherwise exponential
    backoff with full jitter.
  - BudgetMeter: counts EVERY attempt (retries included) and reserves each call's
    max_tokens BEFORE sending, so a runaway turn stops before the next paid call.
  - ResilientClient: looks like the OpenAI client (.chat.completions.create), so we
    hand it to Workshop 10's ChatSession(llm=...). Agent steps AND JSON repair,
    streamed or not, now go through the three-way decision.
  - ResilientChatSession: owns the turn boundary, so a STOP ends the turn with a clean
    six-key answer, a rolled-back history, and exactly one trace line.

Honesty notes:
  - Failover keeps you answering, not answering equally well: the fallback model is
    smaller. Run Workshop 11's evals against it before you trust it.
  - Failover is one-way for the session. Production systems try the primary again
    after a cooldown (a "circuit breaker"); that's the next step, not this one.
  - Streaming: a failure when the request starts is retried. Once tokens are flowing,
    a dropped stream is a STOP. Retrying would mean replaying half an answer.
  - The budget caps attempts and COMPLETION tokens (reasoning included): the part a
    runaway loop multiplies. Prompt tokens are reported, not capped. When a response
    carries no usage (streams usually don't), its full reservation stays charged.
  - One session, one thread. This is a teaching wrapper, not a thread-safe client.
"""

import email.utils
import json
import math
import random
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx    # ships with the openai package; we catch its network errors (and fake some)
import openai

# Reuse Workshop 10: the session, the tools, the answer contract, the tracer.
import part10_traces as ws10
from part10_traces import ChatSession, format_error, MODEL

FALLBACK_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"


def for_fallback(extra_body):
    """Lightning documents enable_thinking but not medium_effort, so after a failover we
    keep the request's thinking on/off choice and drop the Super-VL-only option."""
    if not extra_body or "chat_template_kwargs" not in extra_body:
        return extra_body
    kwargs = {k: v for k, v in extra_body["chat_template_kwargs"].items() if k != "medium_effort"}
    return {**extra_body, "chat_template_kwargs": kwargs}


# ── Step 1: one decision per failure ──────────────────────────────────────────
RETRY, FAIL_OVER, STOP = "retry", "fail_over", "stop"


def is_degraded(exc) -> bool:
    """NVIDIA reports a model that is down as a 400 whose detail ends like this."""
    body = getattr(exc, "body", None)
    detail = body.get("detail", "") if isinstance(body, dict) else ""
    return str(detail).endswith("DEGRADED function cannot be invoked")


def classify(exc: Exception) -> str:
    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return RETRY                       # no answer came back: an identical retry can work
    status = getattr(exc, "status_code", None)
    if status == 429 or (status is not None and status >= 500):
        return RETRY                       # rate-limited or the server is struggling
    if status in (404, 410) or (status == 400 and is_degraded(exc)):
        return FAIL_OVER                   # this model can't serve us: retrying it is pointless
    return STOP                            # a bad request or a bad key fails the same way forever


# ── Step 2: how long to wait before a retry ───────────────────────────────────
def retry_delay(exc, attempt: int, cap: float = 20.0) -> float:
    """Seconds to wait before retry number `attempt` (1, 2, ...).
    If the server says how long (Retry-After), believe it. Otherwise back off
    exponentially with full jitter: a random wait up to 1s, 2s, 4s, ... Jitter stops
    a classroom of thirty notebooks from retrying in lockstep."""
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    if header:
        try:
            seconds = float(header)                               # "Retry-After: 2"
        except ValueError:
            try:                                                  # "Retry-After: <an HTTP date>"
                when = email.utils.parsedate_to_datetime(header)
                if when.tzinfo is None:                           # an old-style date: UTC
                    when = when.replace(tzinfo=timezone.utc)
                seconds = (when - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError):
                seconds = None                                    # unreadable: use backoff
        if seconds is not None and math.isfinite(seconds):
            return max(0.0, seconds) + random.uniform(0, 1)   # +jitter: don't all wake at once
    return random.uniform(0, min(cap, 2 ** (attempt - 1)))


# ── Step 3: a budget you cannot quietly blow through ──────────────────────────
class StopTurn(Exception):
    """End this turn now, cleanly. Workshop 10's JSON repair only swallows API and
    parsing errors, so a stop raised during a repair still reaches the session."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code                   # lands in the six-key answer's "missing" list


class BudgetMeter:
    """A ceiling on attempts and on completion tokens for one session.
    Every attempt counts, retries included. Each call's max_tokens is reserved BEFORE
    it is sent, so the worst case is paid up front. The unused part is refunded when
    the response reports what it really used."""

    def __init__(self, max_attempts: int = 30, max_completion_tokens: int = 60_000):
        self.max_attempts = max_attempts
        self.max_completion_tokens = max_completion_tokens
        self.attempts = 0
        self.charged = 0                   # reserved and not refunded: the safe number
        self.prompt_tokens = 0             # what responses reported, for the summary
        self.completion_tokens = 0

    def reserve(self, max_tokens: int) -> None:
        if self.attempts >= self.max_attempts:
            raise StopTurn("budget_exceeded",
                           f"attempt ceiling reached ({self.attempts}/{self.max_attempts})")
        if self.charged + max_tokens > self.max_completion_tokens:
            raise StopTurn("budget_exceeded",
                           f"token ceiling: {self.charged} charged + {max_tokens} reserved "
                           f"> {self.max_completion_tokens}")
        self.attempts += 1
        self.charged += max_tokens

    def release(self, max_tokens: int) -> None:
        """The server answered with an error status (429, 503, 410...). We treat that as
        "nothing was generated" (an accounting assumption: true for a request turned away
        at the door) and give the reservation back. The attempt still counts."""
        self.charged -= max_tokens

    def settle(self, max_tokens: int, usage) -> None:
        """After a successful call, swap the reservation for what was really used.
        No usage reported? Keep the whole reservation: we can't prove it was less."""
        if usage is None or usage.completion_tokens is None:
            return
        self.charged += usage.completion_tokens - max_tokens
        self.prompt_tokens += usage.prompt_tokens or 0
        self.completion_tokens += usage.completion_tokens

    def summary(self) -> str:
        return (f"{self.attempts} attempts · {self.completion_tokens} completion tokens reported "
                f"(reasoning included) · {self.charged}/{self.max_completion_tokens} charged")


# ── Step 4: the drop-in client ────────────────────────────────────────────────
class ResilientClient:
    """As far as Workshop 10 can tell, this is the OpenAI client: it has
    .chat.completions.create(...). Every chat call now goes through the budget, a
    deadline, and the three-way decision. Anything else (embeddings) passes through."""

    def __init__(self, base_client, budget: BudgetMeter, *, max_attempts: int = 3,
                 deadline_s: float = 120.0):
        self._base = base_client
        # ONE retry owner. The SDK quietly retries twice on its own; left on, its retries
        # would hide inside ours (3 x 3 = 9 attempts) and never touch the budget.
        self._client = base_client.with_options(max_retries=0)
        self.budget = budget
        self.max_attempts = max_attempts   # per request, per model
        self.deadline_s = deadline_s       # per request, soft: checked before attempts and waits
        self.model = MODEL                 # changes once, on failover, then sticks
        self.on_event = lambda event: None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def __getattr__(self, name):           # embeddings, with_options, ...: not wrapped
        return getattr(self._base, name)

    def _send(self, kwargs):
        """The only line that talks to the network. The demo swaps it for scripted faults."""
        return self._client.chat.completions.create(**kwargs)

    def _event(self, kind: str, status, attempt: int, **extra) -> None:
        self.on_event({"type": f"api_{kind}", "model": self.model, "status": status,
                       "attempt": attempt, **extra})

    def create(self, **kwargs):
        deadline = time.monotonic() + self.deadline_s
        attempt = 0
        while True:
            attempt += 1
            kwargs["model"] = self.model
            if self.model == FALLBACK_MODEL:
                kwargs["extra_body"] = for_fallback(kwargs.get("extra_body"))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._event("stop", "deadline", attempt)
                raise StopTurn("deadline_exceeded", f"no answer within {self.deadline_s:.0f}s")
            max_tokens = kwargs.get("max_tokens") or 4096
            kwargs["max_tokens"] = max_tokens        # send exactly what we reserved
            try:
                self.budget.reserve(max_tokens)      # nothing is sent if this says no
            except StopTurn:
                self._event("stop", "budget", attempt)
                raise
            try:
                timeout = min(kwargs.get("timeout") or 60.0, remaining)
                response = self._send({**kwargs, "timeout": timeout})
            except openai.APIError as exc:
                status = getattr(exc, "status_code", None)
                if status is not None:
                    self.budget.release(max_tokens)  # an error response: nothing was generated
                action = classify(exc)
                label = status or type(exc).__name__
                if action == RETRY and attempt < self.max_attempts:
                    delay = retry_delay(exc, attempt)
                    if time.monotonic() + delay > deadline:
                        self._event("stop", label, attempt, reason="retry would miss the deadline")
                        raise StopTurn("deadline_exceeded", str(exc)) from exc
                    self._event("retry", label, attempt, wait_s=round(delay, 2))
                    time.sleep(delay)
                    continue
                if action == FAIL_OVER and self.model != FALLBACK_MODEL:
                    self._event("fail_over", label, attempt, to_model=FALLBACK_MODEL)
                    self.model = FALLBACK_MODEL
                    attempt = 0                      # fresh attempts on the new model
                    continue
                self._event("stop", label, attempt)
                code = "api_error" if action == STOP else "api_unavailable"
                raise StopTurn(code, str(exc)) from exc
            if not kwargs.get("stream"):
                self.budget.settle(max_tokens, getattr(response, "usage", None))
            return response


# ── Step 5: the session owns the turn boundary ────────────────────────────────
STOP_ANSWERS = {
    "budget_exceeded": "I've used up this session's budget, so I stopped. Start a new session to continue.",
    "deadline_exceeded": "The model service is too slow right now. Please try again in a minute.",
    "api_unavailable": "The model service is unavailable right now. Please try again later.",
    "api_error": "The model service rejected this request. That needs a fix on our side.",
    "stream_interrupted": "The answer was cut off by a network problem. Please ask again.",
}


class ResilientChatSession(ChatSession):
    """Workshop 10's session, handed a resilient client (ChatSession(llm=...)). A STOP
    ends the turn with a clean six-key answer, rolls the history back, and writes
    exactly one trace line with the reason in it."""

    def __init__(self, *args, client: ResilientClient | None = None,
                 budget: BudgetMeter | None = None, **kwargs):
        client = client or ResilientClient(ws10.client, budget or BudgetMeter())
        super().__init__(*args, llm=client, **kwargs)
        self.client = client
        self.budget = client.budget
        client.on_event = self._on_event

    def _on_event(self, event: dict) -> None:
        turn = self.tracer._turn
        if turn is not None:
            turn["steps"].append(event)               # Workshop 11's reader skips new types
            if event["type"] == "api_fail_over":
                turn["model"] = event["to_model"]     # the trace names the model that answered
        if self.verbose:
            details = ", ".join(f"{k}={v}" for k, v in event.items() if k != "type")
            print(f"  ⟳ {event['type']}: {details}")

    def _run_turn(self, user_message: str, stream: bool) -> dict:
        checkpoint = len(self.messages)
        try:
            self.messages.append({"role": "user", "content": user_message})
            self.tracer.begin_turn(user_message, mode="stream" if stream else "chat")
            self.tracer._turn["model"] = self.client.model
            return self._run_turn_traced(stream)
        except (StopTurn, openai.APIError, httpx.TransportError) as exc:
            # An APIError or a raw network error here means a stream broke mid-answer.
            code = exc.code if isinstance(exc, StopTurn) else "stream_interrupted"
            del self.messages[checkpoint:]             # no half turn left behind
            data = format_error(code, answer=STOP_ANSWERS[code])
            self.tracer.record_validation(parse_ok=False, errors=[f"{code}: {exc}"],
                                          repair_attempted=False, repair_succeeded=False)
            self.tracer.end_turn(data)
            if self.verbose:
                print(f"  ■ stopped: {code} ({exc})")
            return data
        except BaseException as exc:                   # Ctrl-C and real bugs: roll back, trace, re-raise
            del self.messages[checkpoint:]
            self.tracer.abort_turn(f"{type(exc).__name__}: {exc}")
            raise


# ── Step 6: rehearse the bad day, without waiting for one ─────────────────────
def fake_error(status: int, detail: str = "", headers: dict | None = None):
    """Build the exact exception the openai SDK raises for an HTTP status."""
    request = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions")
    if status == 0:
        return openai.APITimeoutError(request=request)
    body = {"status": status, "detail": detail}
    response = httpx.Response(status, headers=headers or {}, json=body, request=request)
    cls = {400: openai.BadRequestError, 401: openai.AuthenticationError,
           404: openai.NotFoundError, 429: openai.RateLimitError}.get(status)
    if cls is None:
        cls = openai.InternalServerError if status >= 500 else openai.APIStatusError
    return cls(f"Error code: {status} - {detail}", response=response, body=body)


class ScriptedFaults(ResilientClient):
    """The same client with a script of failures in front of the network. Each scripted
    error is raised once, in order; when the script runs out, calls go through for real."""

    def __init__(self, *args, script, **kwargs):
        super().__init__(*args, **kwargs)
        self.script = list(script)

    def _send(self, kwargs):
        if self.script:
            raise self.script.pop(0)
        return super()._send(kwargs)


DEMO_TRACE = ws10.TRACE_PATH.parent / "resilience_demo.jsonl"   # leaves Workshop 10's trace alone


def demo_session(script=(), **budget_limits) -> ResilientChatSession:
    client = ScriptedFaults(ws10.client, BudgetMeter(**budget_limits), script=script)
    return ResilientChatSession(client=client, verbose=True, trace_path=DEMO_TRACE)


# Demo run ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if DEMO_TRACE.exists():
        DEMO_TRACE.unlink()                # one demo run, one clean trace file
    print("\n── Workshop 12: survive the real API ──")

    print("\n1) The decision table")
    samples = [
        ("429 Too Many Requests", fake_error(429)),
        ("503 Service Unavailable", fake_error(503)),
        ("request timed out", fake_error(0)),
        ("410 Gone (model retired)", fake_error(410, "The model has reached its end of life")),
        ("400 DEGRADED", fake_error(400, "Function id 'x': DEGRADED function cannot be invoked")),
        ("400 Bad Request (our bug)", fake_error(400, "max_tokens must be positive")),
        ("401 Unauthorized (bad key)", fake_error(401, "Invalid API key")),
    ]
    for label, exc in samples:
        print(f"  {label:<28} -> {classify(exc).upper()}")

    question = "When does the USC AI Club meet?"

    print("\n2) RETRY: a 429 that says 'wait 1s', then a 503, then the real call")
    session = demo_session([fake_error(429, headers={"retry-after": "1"}), fake_error(503)])
    print(f"Answer: {session.chat(question)['answer']}")
    print(f"Budget: {session.budget.summary()}")

    print("\n3) FAIL OVER: the model is retired (410), so switch to the fallback and stay there")
    session = demo_session([fake_error(410, "The model has reached its end of life")])
    print(f"Answer: {session.chat(question)['answer']}")
    print(f"Now using: {session.client.model}")
    print(f"Answer: {session.chat('How many days until that?')['answer']}")

    print("\n4) STOP: a bad API key (401) is never retried")
    session = demo_session([fake_error(401, "Invalid API key")])
    print(f"Answer: {session.chat(question)['answer']}")

    print("\n5) KILL-SWITCH: a two-attempt budget on a question that needs more")
    session = demo_session(max_attempts=2)
    result = session.chat("Which is sooner, the AI Club meeting or the AI/ML office hours?")
    print(f"Answer: {result['answer']}  (missing: {result['missing']})")
    print(f"Budget: {session.budget.summary()}")

    print(f"\n── The trace ({DEMO_TRACE.name}): one line per turn, retries and stops included ──")
    for line in DEMO_TRACE.read_text().splitlines():
        turn = json.loads(line)
        path = " > ".join(step["type"] for step in turn["steps"])
        missing = (turn["final"] or {}).get("missing")
        print(f"  {turn['user_message'][:34]:<36} {path}   missing={missing}")
