"""chat-history-trimmer: fit chat histories into a token budget without breaking tool-call pairs."""

from .tokens import MESSAGE_OVERHEAD, content_text, count_tokens, estimate_tokens, message_tokens
from .trimmer import (
    STRATEGIES,
    BudgetError,
    TrimResult,
    group_messages,
    trim_history,
    truncate_text,
)

__version__ = "0.1.0"

__all__ = [
    "BudgetError",
    "MESSAGE_OVERHEAD",
    "STRATEGIES",
    "TrimResult",
    "content_text",
    "count_tokens",
    "estimate_tokens",
    "group_messages",
    "message_tokens",
    "trim_history",
    "truncate_text",
]
