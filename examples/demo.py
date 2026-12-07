"""Trim a long agent conversation (with tool calls) to a 300-token budget."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chat_trimmer import count_tokens, trim_history  # noqa: E402

history = [{"role": "system", "content": "You are a travel assistant. Be concise."},
           {"role": "user", "content": "Plan a 3-day trip to Austin for a food lover."}]
for day in range(1, 6):
    history += [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{day}", "type": "function",
             "function": {"name": "search_restaurants", "arguments": f'{{"day": {day}}}'}}]},
        {"role": "tool", "tool_call_id": f"call_{day}",
         "content": f"Day {day} results: " + "BBQ place, taco truck, coffee shop. " * 8},
        {"role": "assistant", "content": f"Day {day}: brisket lunch, tacos for dinner."},
    ]
history.append({"role": "user", "content": "Great, now make day 2 vegetarian."})


def summarize(dropped):
    days = sum(1 for m in dropped if m["role"] == "tool")
    return f"(Earlier: {days} restaurant searches were done; details omitted.)"


result = trim_history(history, 300, strategy="keep_first_user", summarizer=summarize)

print(f"messages: {len(history)} -> {len(result.messages)}")
print(f"tokens:   {result.tokens_before} -> {result.tokens_after} (budget 300)")
for m in result.messages:
    text = m["content"] or f"<tool call {m['tool_calls'][0]['function']['name']}>"
    print(f"  {m['role']:>9}: {text[:60]}")
assert count_tokens(result.messages) <= 300
