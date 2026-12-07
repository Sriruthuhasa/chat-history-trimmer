"""Trim a chat history to fit a token budget without breaking it.

Messages are first split into *groups* that must be kept or dropped together:
an assistant message that calls tools plus the tool results that answer it
(OpenAI ``tool_calls`` / ``role: "tool"`` and Anthropic ``tool_use`` /
``tool_result`` blocks). Dropping only half of such a pair makes both APIs
reject the request, so the trimmer never does that.

>>> history = [
...     {"role": "system", "content": "You are helpful."},
...     {"role": "user", "content": "first question " * 50},
...     {"role": "assistant", "content": "first answer " * 50},
...     {"role": "user", "content": "latest question"},
... ]
>>> result = trim_history(history, max_tokens=40)
>>> [m["role"] for m in result.messages]
['system', 'user']
>>> result.messages[-1]["content"]
'latest question'
>>> result.dropped_count
2
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from .tokens import TokenCounter, count_tokens, estimate_tokens, message_tokens

Message = Dict[str, Any]
Summarizer = Callable[[List[Message]], str]

STRATEGIES = ("drop_oldest", "keep_first_user")


class BudgetError(ValueError):
    """Raised when the messages that must be kept already exceed the budget."""


@dataclass
class TrimResult:
    """Outcome of :func:`trim_history`."""

    messages: List[Message]
    dropped: List[Message] = field(default_factory=list)
    tokens_before: int = 0
    tokens_after: int = 0
    truncated: int = 0
    summary_added: bool = False

    @property
    def dropped_count(self) -> int:
        return len(self.dropped)

    @property
    def changed(self) -> bool:
        return bool(self.dropped or self.truncated or self.summary_added)


def _tool_use_ids(message: Message) -> List[str]:
    ids = [c.get("id") for c in message.get("tool_calls") or [] if c.get("id")]
    content = message.get("content")
    if isinstance(content, list):
        ids += [b.get("id") for b in content
                if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id")]
    return ids


def _tool_result_ids(message: Message) -> List[str]:
    ids: List[str] = []
    if message.get("role") == "tool" and message.get("tool_call_id"):
        ids.append(message["tool_call_id"])
    content = message.get("content")
    if isinstance(content, list):
        ids += [b.get("tool_use_id") for b in content
                if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id")]
    return ids


def group_messages(messages: Sequence[Message]) -> List[List[int]]:
    """Split message indices into atomic groups (tool calls stay with their results).

    >>> msgs = [
    ...     {"role": "user", "content": "weather?"},
    ...     {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
    ...     {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    ...     {"role": "assistant", "content": "It is sunny."},
    ... ]
    >>> group_messages(msgs)
    [[0], [1, 2], [3]]
    """
    groups: List[List[int]] = []
    open_ids: set = set()
    for i, msg in enumerate(messages):
        results = _tool_result_ids(msg)
        if groups and open_ids and results and set(results) & open_ids:
            groups[-1].append(i)
            open_ids -= set(results)
        else:
            groups.append([i])
            open_ids = set()
        open_ids |= set(_tool_use_ids(msg))
    return groups


def truncate_text(text: str, max_tokens: int, counter: TokenCounter = estimate_tokens,
                  marker: str = " [...] ") -> str:
    """Shorten ``text`` to about ``max_tokens`` keeping its head and tail.

    >>> truncate_text("short", 10)
    'short'
    >>> out = truncate_text("word " * 200, 20)
    >>> "[...]" in out and estimate_tokens(out) <= 20
    True
    """
    if counter(text) <= max_tokens:
        return text
    if max_tokens <= counter(marker):
        return ""
    lo, hi = 0, len(text) // 2
    best = ""
    while lo <= hi:
        keep = (lo + hi) // 2
        candidate = text[:keep].rstrip() + marker + text[len(text) - keep:].lstrip()
        if counter(candidate) <= max_tokens:
            best, lo = candidate, keep + 1
        else:
            hi = keep - 1
    return best


def _truncate_message(message: Message, max_tokens: int, counter: TokenCounter) -> Optional[Message]:
    content = message.get("content")
    if not isinstance(content, str) or message.get("tool_calls"):
        return None
    overhead = message_tokens({**message, "content": ""}, counter)
    room = max_tokens - overhead
    if room <= 0:
        return None
    new = dict(message)
    new["content"] = truncate_text(content, room, counter)
    return new if new["content"] else None


def trim_history(
    messages: Sequence[Message],
    max_tokens: int,
    *,
    counter: TokenCounter = estimate_tokens,
    keep_system: bool = True,
    keep_last: int = 1,
    strategy: str = "drop_oldest",
    truncate_long: bool = False,
    summarizer: Optional[Summarizer] = None,
    summary_role: str = "system",
) -> TrimResult:
    """Return a copy of ``messages`` that fits in ``max_tokens``.

    * ``keep_system`` - leading ``system`` messages are never dropped.
    * ``keep_last`` - the last N groups (turns) are never dropped.
    * ``strategy`` - ``"drop_oldest"`` drops from the front;
      ``"keep_first_user"`` also protects the first user message (the task
      statement) and drops from the middle.
    * ``truncate_long`` - if still over budget, shorten the oldest protected
      plain-text message (head + tail kept) instead of failing.
    * ``summarizer`` - called with the dropped messages; its text is inserted
      after the system prompt as a ``summary_role`` message, if it fits.

    Raises :class:`BudgetError` if the protected messages cannot fit.
    The input list is never mutated.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if keep_last < 0:
        raise ValueError("keep_last must be >= 0")

    msgs = [copy.deepcopy(m) for m in messages]
    before = count_tokens(msgs, counter)
    if before <= max_tokens:
        return TrimResult(messages=msgs, tokens_before=before, tokens_after=before)

    groups = group_messages(msgs)
    protected = set()
    g_start = 0
    if keep_system:
        while g_start < len(groups) and all(msgs[i].get("role") == "system" for i in groups[g_start]):
            protected.add(g_start)
            g_start += 1
    if keep_last:
        protected |= set(range(max(g_start, len(groups) - keep_last), len(groups)))
    if strategy == "keep_first_user":
        for g in range(g_start, len(groups)):
            if msgs[groups[g][0]].get("role") == "user":
                protected.add(g)
                break

    sizes = [sum(message_tokens(msgs[i], counter) for i in grp) for grp in groups]
    total = before
    alive = [True] * len(groups)
    for g in range(len(groups)):
        if total <= max_tokens:
            break
        if g in protected:
            continue
        alive[g] = False
        total -= sizes[g]

    truncated = 0
    if total > max_tokens and truncate_long:
        for g in sorted(protected):
            if total <= max_tokens:
                break
            for i in groups[g]:
                excess = total - max_tokens
                own = message_tokens(msgs[i], counter)
                short = _truncate_message(msgs[i], own - excess, counter)
                if short is not None:
                    total += message_tokens(short, counter) - own
                    msgs[i] = short
                    truncated += 1
                    if total <= max_tokens:
                        break

    if total > max_tokens:
        raise BudgetError(
            f"protected messages need {total} tokens but the budget is {max_tokens}; "
            "lower keep_last, enable truncate_long, or raise max_tokens"
        )

    kept: List[Message] = []
    dropped: List[Message] = []
    insert_at = 0
    for g, grp in enumerate(groups):
        target = kept if alive[g] else dropped
        target.extend(msgs[i] for i in grp)
        if g < g_start:
            insert_at = len(kept)

    summary_added = False
    if summarizer and dropped:
        text = summarizer(dropped)
        if text:
            note = {"role": summary_role, "content": text}
            if total + message_tokens(note, counter) <= max_tokens:
                kept.insert(insert_at, note)
                total += message_tokens(note, counter)
                summary_added = True

    return TrimResult(messages=kept, dropped=dropped, tokens_before=before,
                      tokens_after=total, truncated=truncated, summary_added=summary_added)
