import copy
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from chat_trimmer import (
    BudgetError,
    count_tokens,
    estimate_tokens,
    group_messages,
    trim_history,
    truncate_text,
)
from chat_trimmer.__main__ import main

WORDS = lambda s: len(s.split())  # simple, exact counter for readable tests


def msg(role, words, **extra):
    return dict({"role": role, "content": " ".join(["w"] * words)}, **extra)


def long_chat():
    return [
        msg("system", 10),
        msg("user", 20),
        msg("assistant", 20),
        msg("user", 20),
        msg("assistant", 20),
        msg("user", 5),
    ]


class GroupingTest(unittest.TestCase):
    def test_plain_messages_are_single_groups(self):
        self.assertEqual(group_messages(long_chat()), [[0], [1], [2], [3], [4], [5]])

    def test_openai_parallel_tool_calls_grouped(self):
        msgs = [
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "a"}, {"id": "b"}]},
            {"role": "tool", "tool_call_id": "a", "content": "1"},
            {"role": "tool", "tool_call_id": "b", "content": "2"},
            {"role": "user", "content": "thanks"},
        ]
        self.assertEqual(group_messages(msgs), [[0, 1, 2], [3]])

    def test_anthropic_tool_use_grouped(self):
        msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "let me check"},
                {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "found"}]},
            {"role": "assistant", "content": "done"},
        ]
        self.assertEqual(group_messages(msgs), [[0], [1, 2], [3]])

    def test_unmatched_tool_result_is_own_group(self):
        msgs = [{"role": "user", "content": "x"},
                {"role": "tool", "tool_call_id": "zzz", "content": "orphan"}]
        self.assertEqual(group_messages(msgs), [[0], [1]])


class TrimHistoryTest(unittest.TestCase):
    def test_under_budget_returns_copy_unchanged(self):
        chat = long_chat()
        result = trim_history(chat, 10_000)
        self.assertEqual(result.messages, chat)
        self.assertIsNot(result.messages[0], chat[0])
        self.assertFalse(result.changed)

    def test_does_not_mutate_input(self):
        chat = long_chat()
        snapshot = copy.deepcopy(chat)
        trim_history(chat, 60, counter=WORDS, truncate_long=True)
        self.assertEqual(chat, snapshot)

    def test_drops_oldest_first_and_keeps_system(self):
        # sizes with WORDS counter: 14, 24, 24, 24, 24, 9 = 119
        result = trim_history(long_chat(), 75, counter=WORDS)
        self.assertEqual([len(m["content"].split()) for m in result.messages], [10, 20, 20, 5])
        self.assertEqual(result.messages[0]["role"], "system")
        self.assertEqual(result.dropped_count, 2)
        self.assertLessEqual(result.tokens_after, 75)

    def test_tokens_after_matches_recount(self):
        result = trim_history(long_chat(), 75, counter=WORDS)
        self.assertEqual(result.tokens_after, count_tokens(result.messages, WORDS))
        self.assertEqual(result.tokens_before, count_tokens(long_chat(), WORDS))

    def test_keep_system_false_allows_dropping_system(self):
        result = trim_history(long_chat(), 35, counter=WORDS, keep_system=False)
        self.assertNotIn("system", [m["role"] for m in result.messages])

    def test_keep_last_protects_recent_turns(self):
        result = trim_history(long_chat(), 75, counter=WORDS, keep_last=3)
        self.assertEqual(result.messages[-3:], long_chat()[-3:])

    def test_keep_last_zero(self):
        result = trim_history(long_chat(), 14, counter=WORDS, keep_last=0)
        self.assertEqual([m["role"] for m in result.messages], ["system"])

    def test_budget_error_when_protected_too_big(self):
        with self.assertRaises(BudgetError):
            trim_history(long_chat(), 20, counter=WORDS)

    def test_keep_first_user_strategy(self):
        result = trim_history(long_chat(), 75, counter=WORDS, strategy="keep_first_user")
        roles = [m["role"] for m in result.messages]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])
        self.assertEqual(result.messages[1], long_chat()[1])
        self.assertEqual(result.dropped, long_chat()[2:4])

    def test_tool_pair_dropped_together(self):
        chat = [
            msg("user", 5),
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": " ".join(["r"] * 30)},
            msg("assistant", 5),
            msg("user", 5),
        ]
        result = trim_history(chat, 30, counter=WORDS)
        roles = [m["role"] for m in result.messages]
        self.assertNotIn("tool", roles)
        self.assertFalse(any(m.get("tool_calls") for m in result.messages))

    def test_tool_pair_never_split_when_kept(self):
        chat = [
            msg("user", 50),
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        result = trim_history(chat, 20, counter=WORDS)
        self.assertEqual([m["role"] for m in result.messages], ["assistant", "tool"])

    def test_truncate_long_shortens_protected_message(self):
        chat = [msg("system", 5), msg("user", 200)]
        result = trim_history(chat, 60, counter=WORDS, truncate_long=True)
        self.assertEqual(result.truncated, 1)
        self.assertIn("[...]", result.messages[-1]["content"])
        self.assertLessEqual(count_tokens(result.messages, WORDS), 60)

    def test_summarizer_inserted_after_system(self):
        seen = []

        def summarize(dropped):
            seen.extend(dropped)
            return f"Earlier: {len(dropped)} messages omitted."

        result = trim_history(long_chat(), 85, counter=WORDS, summarizer=summarize)
        self.assertTrue(result.summary_added)
        self.assertEqual(result.messages[1]["content"], "Earlier: 2 messages omitted.")
        self.assertEqual(result.messages[1]["role"], "system")
        self.assertEqual(len(seen), 2)
        self.assertLessEqual(result.tokens_after, 85)

    def test_summary_skipped_if_it_does_not_fit(self):
        result = trim_history(long_chat(), 75, counter=WORDS,
                              summarizer=lambda d: "x " * 100)
        self.assertFalse(result.summary_added)
        self.assertLessEqual(count_tokens(result.messages, WORDS), 75)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            trim_history(long_chat(), 0)
        with self.assertRaises(ValueError):
            trim_history(long_chat(), 10, strategy="random")
        with self.assertRaises(ValueError):
            trim_history(long_chat(), 10, keep_last=-1)

    def test_default_estimator_end_to_end(self):
        chat = [{"role": "system", "content": "Be brief."}]
        for i in range(50):
            chat.append({"role": "user", "content": f"Question {i}: " + "context " * 40})
            chat.append({"role": "assistant", "content": f"Answer {i}."})
        result = trim_history(chat, 500, keep_last=2)
        self.assertLessEqual(count_tokens(result.messages), 500)
        self.assertEqual(result.messages[-1], chat[-1])
        self.assertEqual(len(result.messages) + result.dropped_count, len(chat))


class TruncateTextTest(unittest.TestCase):
    def test_keeps_head_and_tail(self):
        text = "START " + "middle " * 300 + "END"
        out = truncate_text(text, 30)
        self.assertTrue(out.startswith("START"))
        self.assertTrue(out.endswith("END"))
        self.assertLessEqual(estimate_tokens(out), 30)

    def test_tiny_budget_returns_empty(self):
        self.assertEqual(truncate_text("a b c d e f g h " * 10, 1), "")


class CliTest(unittest.TestCase):
    def run_cli(self, messages, *args):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(messages, fh)
        out, err = io.StringIO(), io.StringIO()
        try:
            with redirect_stdout(out), redirect_stderr(err):
                code = main([fh.name, *args])
        finally:
            os.unlink(fh.name)
        return code, out.getvalue(), err.getvalue()

    def test_cli_trims_and_reports_stats(self):
        chat = [{"role": "user", "content": "old " * 400}, {"role": "user", "content": "new"}]
        code, out, err = self.run_cli(chat, "--max-tokens", "50", "--stats")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), [{"role": "user", "content": "new"}])
        self.assertIn("dropped 1", err)

    def test_cli_budget_error_exit_code(self):
        chat = [{"role": "user", "content": "big " * 400}]
        code, out, err = self.run_cli(chat, "--max-tokens", "10")
        self.assertEqual(code, 2)
        self.assertIn("error", err)


if __name__ == "__main__":
    unittest.main()
