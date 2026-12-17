"""A code fence the model closes right before `</think>` ends the thinking (ported from Niko1221/Strata a16119dac, 2026-12-08).

Qwen4 writes a draft code block in its thinking, then the closing fence, the tag and the answer in one piece:
"```</think>```python ...".  The quote rule (#537) took the tag between two backtick runs for an inline quote, so the
answer stayed reasoning and the reply was empty.  Three backticks or more right before the tag are a closed fence."""
import unittest

from serve.frontend import OutputParser

END = "</think>"


class FenceGluedThinkEnd(unittest.TestCase):
    def split(self, text, k=None):
        p = OutputParser(thinking=True)
        ev = (p.feed(text) if k is None else p.feed(text[:k]) + p.feed(text[k:])) + p.finish()
        return {kind: "".join(e.text for e in ev if e.kind == kind) for kind in ("reasoning", "content")}

    def check(self, text, reasoning, content):
        want = {"reasoning": reasoning, "content": content}
        self.assertEqual(self.split(text), want, text)
        for k in range(len(text) + 1):   # every split position, the tag and the fence cut included
            self.assertEqual(self.split(text, k), want, (text, k))

    def test_closed_fence_glued_to_the_tag_ends_the_thinking(self):
        f3 = "`" * 3
        draft = f3 + "python\ndef f(n):\n    return n > 1\n" + f3
        self.check(draft + END + draft, draft, draft)
        self.check("Simple.\n" + draft + END + "\n\n" + draft, "Simple.\n" + draft, draft)
        self.check(draft + END + "x", draft, "x")
        self.check("code: " + f3 + END + "ok", "code: " + f3, "ok")
        self.check(f3 + "python\nx\n" + "`" * 4 + END + "ok", f3 + "python\nx\n" + "`" * 4, "ok")

    def test_fence_glued_tag_at_the_end_of_the_turn(self):
        f3 = "`" * 3
        self.check(f3 + "python\nx\n" + f3 + END, f3 + "python\nx\n" + f3, "")

    def test_inline_quotes_of_the_tag_stay_reasoning(self):
        self.check("the tag `" + END + "` ends it\n" + END + "\n\nanswer", "the tag `" + END + "` ends it\n", "answer")
        self.check('say "' + END + '" here\n' + END + "\nanswer", 'say "' + END + '" here\n', "answer")
        self.check("two ``" + END + "`` quoted\n" + END + "\nanswer", "two ``" + END + "`` quoted\n", "answer")


if __name__ == "__main__":
    unittest.main()
