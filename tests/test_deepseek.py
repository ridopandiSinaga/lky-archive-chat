import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lky.chat import Chatbot, InvalidEvidence, format_answer
from lky.models import model_settings


def saved_response(payload):
    return SimpleNamespace(
        model="deepseek-flash",
        output_text=json.dumps(payload),
        usage=SimpleNamespace(
            input_tokens=20, output_tokens=5,
            input_tokens_details=SimpleNamespace(cached_tokens=3),
        ),
    )


class DeepSeekTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "DEEPSEEK_API_KEY": "deepseek-test-key",
            "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
            "OPENAI_API_KEY": "openai-test-key",
            "OPENAI_MODEL": "openai-test-model",
        }, clear=True))
        no_usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
        self.enterContext(patch("lky.chat.plan_search", return_value=("search", ["Stikfas"], "", no_usage)))
        archive = self.enterContext(patch("lky.chat.Archive"))
        archive.return_value.search.return_value = [{
            "id": "memoir-stikfas",
            "title": "The Singapore Story",
            "date": "1998",
            "text": "Lee sold stationery gum under the name Stikfas.",
        }]

    def test_key_endpoint_and_model_follow_the_selected_provider(self):
        self.assertEqual(model_settings().provider, "openai")
        os.environ["LLM_PROVIDER"] = "deepseek"
        settings = model_settings()
        self.assertEqual((settings.provider, settings.model, settings.api_key),
                         ("deepseek", "deepseek-flash", "deepseek-test-key"))
        self.assertEqual(settings.base_url.rstrip("/"), "https://api.deepseek.com")
        self.assertEqual(model_settings(provider="openai").api_key, "openai-test-key")
        with patch("lky.models.OpenAI") as client_factory:
            settings.make_client(timeout=45, max_retries=1)
            kwargs = client_factory.call_args.kwargs
            self.assertEqual(kwargs["api_key"], "deepseek-test-key")
            self.assertEqual(kwargs["base_url"].rstrip("/"), "https://api.deepseek.com")

        del os.environ["LLM_PROVIDER"]
        del os.environ["OPENAI_API_KEY"]
        self.assertEqual(model_settings().provider, "deepseek")

    def test_explicit_deepseek_without_its_key_never_uses_openai_credentials(self):
        del os.environ["DEEPSEEK_API_KEY"]
        with patch("lky.models.OpenAI") as client_factory:
            with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                Chatbot(provider="deepseek")
            client_factory.assert_not_called()

    def test_recovers_from_malformed_payload_and_validates_the_citation(self):
        question = "What did Lee sell under the name Stikfas?"
        invalid = {"mode": "archive", "paragraphs": [{"text": "A claim.", "source_ids": 12}]}
        valid = {"mode": "archive", "paragraphs": [
            {"text": "Lee sold stationery gum.", "source_ids": ["memoir-stikfas"]},
        ]}
        with patch("lky.models.OpenAI") as client_factory:
            endpoint = client_factory.return_value.responses.create
            endpoint.side_effect = [saved_response(invalid), saved_response(valid)]
            result = Chatbot(provider="deepseek").ask(question)
        self.assertEqual(endpoint.call_count, 2)
        self.assertEqual(result["engine"], "deepseek")
        self.assertEqual(result["answer"], "Lee sold stationery gum. [1]")
        self.assertEqual([c["id"] for c in result["citations"]], ["memoir-stikfas"])
        self.assertEqual(result["usage"], {"input_tokens": 40, "cached_input_tokens": 6, "output_tokens": 10})
        first, second = [call.kwargs for call in endpoint.call_args_list]
        self.assertEqual(first["model"], "deepseek-flash")
        self.assertEqual(first["reasoning"]["effort"], "none")
        self.assertTrue(first["text"]["format"]["strict"])
        self.assertEqual(json.loads(first["input"])["question"], question)
        self.assertTrue(json.loads(second["input"])["validation_feedback"])

    def test_invalid_mode_and_fabricated_source_never_render(self):
        bad_mode = {"mode": "invented", "paragraphs": [
            {"text": "A claim.", "source_ids": ["memoir-stikfas"]},
        ]}
        bad_source = {"mode": "archive", "paragraphs": [
            {"text": "A claim.", "source_ids": ["not-in-this-archive"]},
        ]}
        with patch("lky.models.OpenAI") as client_factory:
            endpoint = client_factory.return_value.responses.create
            endpoint.side_effect = [saved_response(bad_mode), saved_response(bad_source)]
            result = Chatbot(provider="deepseek").ask("What was Stikfas?")
        self.assertEqual(endpoint.call_count, 2)
        self.assertTrue(result["validation_failed"])
        self.assertEqual(result["mode"], "limit")
        self.assertEqual(result["citations"], [])

    def test_narrator_guard_applies_to_interpretations_and_allows_numerals(self):
        def format_text(mode, text):
            return format_answer({"mode": mode, "paragraphs": [{"text": text, "source_ids": ["note"]}]},
                                 [{"id": "note"}], True)[1]

        historical = "I described the changes after the war."
        self.assertEqual(format_text("archive", historical), historical + " [1]")
        factual = "A US reader could look at World War I, a Type I designation, or a local mine."
        self.assertEqual(format_text("interpretation", factual), factual + " [1]")
        for wording in (historical, "The idea came from my family.", "That experience influenced me.",
                        "One might wonder what I would do.", "Here is the lesson: I learned to write clearly."):
            with self.subTest(wording=wording), self.assertRaisesRegex(InvalidEvidence, "third person"):
                format_text("interpretation", wording)

    def test_retries_first_person_modern_advice_with_the_same_sources(self):
        ambiguous = {"mode": "interpretation", "paragraphs": [
            {"text": "I would advise a founder to assess demand.", "source_ids": ["memoir-stikfas"]},
        ]}
        neutral = {"mode": "interpretation", "paragraphs": [
            {"text": "A founder today might use Lee's example to assess demand.", "source_ids": ["memoir-stikfas"]},
        ]}
        with patch("lky.models.OpenAI") as client_factory:
            endpoint = client_factory.return_value.responses.create
            endpoint.side_effect = [saved_response(ambiguous), saved_response(neutral)]
            result = Chatbot(provider="deepseek").ask("What lesson might Stikfas offer today?")
        first, second = [json.loads(call.kwargs["input"]) for call in endpoint.call_args_list]
        self.assertIn("third person", second["validation_feedback"])
        self.assertEqual(first["records"], second["records"])
        self.assertEqual(result["mode"], "interpretation")
        self.assertEqual(result["answer"], neutral["paragraphs"][0]["text"] + " [1]")
