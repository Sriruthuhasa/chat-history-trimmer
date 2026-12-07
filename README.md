# chat-history-trimmer

Fit an LLM chat history into a token budget **without breaking it**. Pure Python 3.9+, no
dependencies.

Long-running chats and agent loops eventually overflow the context window. The naive fix,
"drop the oldest messages", tends to break things:

- it drops the system prompt,
- it drops an assistant `tool_calls` message but keeps the `tool` result (or the other way
  round), and both OpenAI and Anthropic reject the request,
- it drops the user's original task, so the agent forgets what it was asked to do.

This library trims in whole *groups* (a tool call always stays with its results), protects the
messages you choose, and can optionally truncate a huge message or insert a summary of what was
removed.

## Install

```bash
pip install git+https://github.com/Sriruthuhasa/chat-history-trimmer
```

## Usage

```python
from chat_trimmer import trim_history

result = trim_history(messages, max_tokens=8000)

result.messages       # new list that fits the budget (input is not mutated)
result.dropped        # messages that were removed, in order
result.tokens_before  # e.g. 14210
result.tokens_after   # e.g. 7984
```

### Options

| Option | Default | What it does |
|---|---|---|
| `keep_system` | `True` | leading `system` messages are never dropped |
| `keep_last` | `1` | the last N groups (turns) are never dropped |
| `strategy` | `"drop_oldest"` | `"keep_first_user"` also protects the first user message (the task) and drops from the middle |
| `truncate_long` | `False` | if protected messages still overflow, shorten them keeping head + tail (`... [...] ...`) |
| `summarizer` | `None` | `fn(dropped_messages) -> str`; the text is inserted after the system prompt if it fits |
| `counter` | built-in estimate | any `fn(str) -> int`, e.g. a real tokenizer |

If the protected messages cannot fit, `BudgetError` is raised instead of silently returning an
over-budget history.

### Tool calls stay paired

Both formats are understood:

- OpenAI: assistant `tool_calls` + following `{"role": "tool", "tool_call_id": ...}` messages
  (including parallel calls)
- Anthropic: `tool_use` content blocks + following `tool_result` blocks

```python
from chat_trimmer import group_messages

group_messages([
    {"role": "user", "content": "weather?"},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
    {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    {"role": "assistant", "content": "It is sunny."},
])
# [[0], [1, 2], [3]]
```

### Summarize what was dropped

```python
def summarize(dropped):
    # call a cheap model here, or build a short note yourself
    return f"(Earlier: {len(dropped)} messages omitted.)"

result = trim_history(messages, 4000, strategy="keep_first_user", summarizer=summarize)
```

### Use a real tokenizer

The default counter is a fast estimate (~4 characters per token, plus a few tokens of framing
per message). For exact numbers, pass your tokenizer:

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
result = trim_history(messages, 8000, counter=lambda s: len(enc.encode(s)))
```

### Command line

```bash
python -m chat_trimmer history.json --max-tokens 2000 --strategy keep_first_user --stats > trimmed.json
```

Exit code `2` means the budget is too small for the protected messages.

## Example

```bash
python examples/demo.py
```

```
messages: 18 -> 11
tokens:   588 -> 294 (budget 300)
     system: You are a travel assistant. Be concise.
     system: (Earlier: 3 restaurant searches were done; details omitted.)
       user: Plan a 3-day trip to Austin for a food lover.
  ...
       user: Great, now make day 2 vegetarian.
```

## Tests

```bash
python -m pytest            # unit tests + doctests
python -m unittest discover -s tests
```

## License

MIT
