"""Cost ledger: every LLM call recorded. Keyless runs cost exactly $0.

Usage stats live on the result meta (tokens in/out when the provider reports
them, else chars/4 estimate). Aggregate with evals/eval.py --cost or read
COSTS.jsonl appended per query when QLERIC_COST_LOG=1.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import threading
import time
from typing import Iterator

LEDGER: list[dict] = []
_LOCK = threading.Lock()


class CostTracker:
    """Thread-safe per-query cost accumulator isolated across worker pools."""

    def __init__(self, parent: CostTracker | None = None) -> None:
        self._lock = threading.Lock()
        self._parent = parent
        self.calls: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.cost_usd: float = 0.0

    def add(self, prompt_tokens: int, completion_tokens: int, cost_usd: float) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += int(prompt_tokens)
            self.completion_tokens += int(completion_tokens)
            self.cost_usd += float(cost_usd)
        if self._parent is not None:
            self._parent.add(prompt_tokens, completion_tokens, cost_usd)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cost_usd": round(self.cost_usd, 6),
            }


_ACTIVE_TRACKER: ContextVar[CostTracker | None] = ContextVar("_ACTIVE_TRACKER", default=None)


@contextmanager
def track_costs() -> Iterator[CostTracker]:
    """Scope cost accumulation to one query and its descendant threads."""
    parent = _ACTIVE_TRACKER.get()
    tracker = CostTracker(parent=parent)
    tok = _ACTIVE_TRACKER.set(tracker)
    try:
        yield tracker
    finally:
        _ACTIVE_TRACKER.reset(tok)


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def record(model: str, prompt_chars: int, completion_chars: int,
           prompt_tokens: int = 0, completion_tokens: int = 0,
           cost_usd: float = 0.0) -> dict:
    pt = prompt_tokens or estimate_tokens("x" * prompt_chars)
    ct = completion_tokens or estimate_tokens("x" * completion_chars)
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": model,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cost_usd": cost_usd,
    }
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker.add(pt, ct, cost_usd)
    with _LOCK:
        LEDGER.append(entry)
        del LEDGER[:-10000]  # bound in-process growth on long-lived servers
        if os.getenv("QLERIC_COST_LOG") == "1":
            with open("COSTS.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")
    return entry


def total() -> dict:
    with _LOCK:
        snap = list(LEDGER)
    return {
        "calls": len(snap),
        "prompt_tokens": sum(e["prompt_tokens"] for e in snap),
        "completion_tokens": sum(e["completion_tokens"] for e in snap),
        "cost_usd": round(sum(e["cost_usd"] for e in snap), 6),
    }


# Starting estimates, NOT provider quotes: update from invoices as providers change.
# Unknown models intentionally cost $0 (unpriced, never guessed).
PRICES = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.2-astra": (8.00, 40.00),
    "gpt-6-sol": (2.00, 10.00),
    "gpt-6-astra": (10.00, 50.00),
    "gpt-4o": (2.50, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


def price(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    for prefix, (pin, pout) in PRICES.items():
        if model.startswith(prefix):
            return prompt_tokens / 1e6 * pin + completion_tokens / 1e6 * pout
    return 0.0
