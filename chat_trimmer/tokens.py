"""Token counting for chat messages.

The default counter is a fast, dependency-free estimate (about 4 characters per
token for English text, never less than one token per word-ish chunk). You can
pass any ``Callable[[str], int]`` instead, for example a ``tiktoken`` encoder:

    counter = lambda s: len(enc.encode(s))

>>> estimate_tokens("")
0
>>> estimate_tokens("hello world")
3
>>> message_tokens({"role": "user", "content": "hello world"})
7
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Dict, Iterable, List

TokenCounter = Callable[[str], int]

#: Fixed cost charged per message for role markers / separators. OpenAI and
#: Anthropic chat formats both add a few tokens of framing per message.
MESSAGE_OVERHEAD = 4

_WORDISH = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    """Rough token estimate: max(chars / 4, word-and-punctuation pieces * 0.75).

    >>> estimate_tokens("a")
    1
    >>> estimate_tokens("x" * 400)
    100
    """
    if not text:
        return 0
    by_chars = len(text) / 4
    by_pieces = len(_WORDISH.findall(text)) * 0.75
    return max(1, math.ceil(max(by_chars, by_pieces)))


def content_text(content: Any) -> str:
    """Flatten message content (string or list of content blocks) to text.

    Handles OpenAI-style ``{"type": "text", "text": ...}`` parts and
    Anthropic-style ``tool_use`` / ``tool_result`` blocks.

    >>> content_text([{"type": "text", "text": "hi"}, {"type": "text", "text": "there"}])
    'hi\\nthere'
    >>> content_text(None)
    ''
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                kind = block.get("type")
                if kind == "text":
                    parts.append(str(block.get("text", "")))
                elif kind == "tool_use":
                    parts.append(str(block.get("name", "")))
                    parts.append(json.dumps(block.get("input", {}), sort_keys=True))
                elif kind == "tool_result":
                    parts.append(content_text(block.get("content")))
                else:
                    parts.append(json.dumps(block, sort_keys=True))
        return "\n".join(p for p in parts if p)
    return str(content)


def message_tokens(message: Dict[str, Any], counter: TokenCounter = estimate_tokens) -> int:
    """Tokens used by one message: overhead + content + OpenAI ``tool_calls``.

    >>> message_tokens({"role": "assistant", "content": None,
    ...                 "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}]}) > 4
    True
    """
    total = MESSAGE_OVERHEAD + counter(content_text(message.get("content")))
    for call in message.get("tool_calls") or []:
        fn = call.get("function", {})
        total += counter(str(fn.get("name", ""))) + counter(str(fn.get("arguments", "")))
    if message.get("name"):
        total += counter(str(message["name"]))
    return total


def count_tokens(messages: Iterable[Dict[str, Any]], counter: TokenCounter = estimate_tokens) -> int:
    """Total tokens for a list of messages.

    >>> count_tokens([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    11
    """
    return sum(message_tokens(m, counter) for m in messages)
