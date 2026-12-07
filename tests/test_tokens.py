import unittest

from chat_trimmer import (
    MESSAGE_OVERHEAD,
    content_text,
    count_tokens,
    estimate_tokens,
    message_tokens,
)


class EstimateTokensTest(unittest.TestCase):
    def test_empty_is_zero(self):
        self.assertEqual(estimate_tokens(""), 0)

    def test_single_char_is_one(self):
        self.assertEqual(estimate_tokens("a"), 1)

    def test_long_text_scales_with_length(self):
        self.assertEqual(estimate_tokens("x" * 4000), 1000)

    def test_punctuation_heavy_text_counts_pieces(self):
        # 20 punctuation marks: 20 chars / 4 = 5, but 20 pieces * 0.75 = 15
        self.assertEqual(estimate_tokens("!" * 20), 15)

    def test_monotonic(self):
        self.assertLessEqual(estimate_tokens("hello"), estimate_tokens("hello world again"))


class ContentTextTest(unittest.TestCase):
    def test_string_passthrough(self):
        self.assertEqual(content_text("abc"), "abc")

    def test_openai_text_parts(self):
        parts = [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "x"}}]
        text = content_text(parts)
        self.assertTrue(text.startswith("a\n"))
        self.assertIn("image_url", text)

    def test_anthropic_tool_blocks(self):
        blocks = [
            {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"q": "x"}},
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "ok"}]},
        ]
        text = content_text(blocks)
        self.assertIn("lookup", text)
        self.assertIn('"q": "x"', text)
        self.assertIn("ok", text)


class MessageTokensTest(unittest.TestCase):
    def test_overhead_only_for_empty_message(self):
        self.assertEqual(message_tokens({"role": "user", "content": ""}), MESSAGE_OVERHEAD)

    def test_tool_calls_are_counted(self):
        plain = {"role": "assistant", "content": None}
        with_call = dict(plain, tool_calls=[
            {"id": "c1", "type": "function",
             "function": {"name": "get_weather", "arguments": '{"city": "Austin"}'}}])
        self.assertGreater(message_tokens(with_call), message_tokens(plain))

    def test_custom_counter(self):
        words = lambda s: len(s.split())
        msgs = [{"role": "user", "content": "one two three"}]
        self.assertEqual(count_tokens(msgs, words), MESSAGE_OVERHEAD + 3)


if __name__ == "__main__":
    unittest.main()
