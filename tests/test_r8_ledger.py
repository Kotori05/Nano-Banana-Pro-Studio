import tempfile
import unittest
from pathlib import Path

from nbp.costing import cost_from_usage
from nbp.export import ensure_export_session_dir, log_turn_to_md
from nbp.params import GenerationParams


class OpenAIUsageTests(unittest.TestCase):
    def test_output_details_do_not_change_input_cost(self):
        for mode, scale in (("standard", 1), ("background", 1), ("batch", .5)):
            with self.subTest(mode=mode):
                usage = {"input_tokens": 100, "output_tokens": 1000}

                def charge():
                    return cost_from_usage("OpenAI", "gpt-image-2.6-sunburst", mode, usage)[0]

                self.assertAlmostEqual(charge(), .0305 * scale)
                usage["output_tokens_details"] = {"image_tokens": 1000, "text_tokens": 0}
                self.assertAlmostEqual(charge(), .0305 * scale)
                usage["input_tokens_details"] = {"image_tokens": 40, "text_tokens": 60}
                self.assertAlmostEqual(charge(), .03062 * scale)
                del usage["output_tokens"]
                self.assertAlmostEqual(charge(), .03062 * scale)

    def test_unrelated_counts_do_not_supply_image_output(self):
        usage = {"output_tokens_details": {"text_tokens": 100},
                 "input_tokens_details": {"image_tokens": 20}, "other": {"output_tokens": 1000}}
        self.assertIsNone(cost_from_usage("OpenAI", "gpt-image-2", "standard", usage))


class MarkdownRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.session = ensure_export_session_dir(tmp.name)
        self.md = Path(self.session) / "chat.md"
        self.source = Path(tmp.name) / "input.png"
        self.source.write_bytes(b"preserved by NB3")
        self.params = GenerationParams(prompt="字" * 20000, system_instruction="布局\n" * 20000)

    def replay(self):
        params = GenerationParams.from_dict(self.params.public_dict())
        log_turn_to_md(self.session, params.prompt, [str(self.source)], "Image generated.",
                       [str(self.source)], params, job_id="restart")

    def test_restart_after_markdown_before_metadata_and_legacy_replay(self):
        self.replay()
        original = self.md.read_bytes()
        self.replay()
        self.assertEqual(self.md.read_bytes(), original)
        source = self.source
        self.source = source.with_name("missing.png")
        self.replay()
        self.assertEqual(self.md.read_bytes(), original)
        self.source = source
        legacy = original.split(b"<!-- job-complete:")[0].rstrip() + b"\n"
        legacy = legacy.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        self.md.write_bytes(legacy)
        self.replay()
        self.assertEqual(self.md.read_bytes(), legacy)
        self.assertEqual(len(list((Path(self.session) / "images").iterdir())), 2)

    def test_repair_truncated_header_body_parameters_media_and_footer(self):
        self.replay()
        original = self.md.read_bytes()
        for token in (b"<!-- job:restart -->", b"## Turn @ 20", "字".encode()[:2],
                      b"System instruction:", b"_a.p", b"<!-- job-comp"):
            with self.subTest(token=token):
                self.md.write_bytes(original[:original.index(token) + len(token)])
                self.replay()
                self.replay()
                text = self.md.read_text(encoding="utf-8")
                self.assertEqual(text.count("## Turn @"), 1)
                self.assertEqual(text.count("<!-- job:restart -->"), 1)
                self.assertIn(self.params.system_instruction.strip(), text)
                self.assertIn("_a.png)", text)
                self.assertTrue(text.endswith("<!-- job-complete:restart -->\n"))

    def test_marker_in_other_user_content_is_preserved(self):
        self.params = GenerationParams(prompt="short")
        log_turn_to_md(self.session, "quoted\n---\n\n<!-- job:restart -->\n\nkeep this\n<!-- job-complete:restart -->", [], "reply", [])
        history = self.md.read_bytes()
        self.replay()
        self.replay()
        self.assertTrue(self.md.read_bytes().startswith(history))
        self.assertEqual(self.md.read_text(encoding="utf-8").count("## Turn @"), 2)

    def test_quoted_footer_in_truncated_prompt_is_not_completion(self):
        self.params = GenerationParams(prompt="first\n<!-- job-complete:restart -->\nlast")
        self.replay()
        original = self.md.read_bytes()
        self.md.write_bytes(original[:original.index(b"last")])
        self.replay()
        text = self.md.read_text(encoding="utf-8")
        self.assertEqual(text.count("## Turn @"), 1)
        self.assertIn("### Assistant", text)
