import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from lky.chat import Chatbot


def plan(strategy, queries=(), clarification=""):
    return {"strategy": strategy, "queries": list(queries), "clarification": clarification}


def passage(source_id, text="An archive note."):
    return {"id": source_id, "title": "Memoir", "date": "1998", "text": text}


def reply(text, *source_ids):
    return {"mode": "archive", "paragraphs": [{"text": text, "source_ids": list(source_ids)}]}


class SearchPlanTests(unittest.TestCase):
    def setUp(self):
        self.search = self.enterContext(patch("lky.chat.Archive")).return_value.search
        self.bot = Chatbot(use_llm=False, provider="deepseek")
        self.bot.client = Mock()
        self.endpoint = self.bot.client.responses.create

    def respond_with(self, *payloads):
        self.endpoint.side_effect = [
            SimpleNamespace(
                output_text=json.dumps(payload),
                model="deepseek-flash",
                usage=SimpleNamespace(input_tokens=10, output_tokens=4, input_tokens_details=None),
            )
            for payload in payloads
        ]

    def test_two_queries_share_five_slots_and_preserve_the_original_request(self):
        question = "Why Cambridge, and which language did Singapore choose for its anthem? Be brief."
        history = [{"role": "user", "content": "Let's discuss Lee."}]
        queries = ["Why did Lee choose Cambridge?", "Singapore national anthem language"]
        self.search.side_effect = [
            [passage(key) for key in ("cambridge", "shared", "law", "london", "offer")],
            [passage(key) for key in ("anthem", "shared", "language", "schools", "policy")],
        ]
        self.respond_with(
            plan("search", queries),
            reply("Cambridge was quieter. The anthem is in Malay.", "cambridge", "anthem"),
        )

        result = self.bot.ask(question, history)

        self.assertEqual(self.search.call_args_list, [call(query, k=5) for query in queries])
        self.assertEqual(
            [p["id"] for p in result["retrieved"]],
            ["cambridge", "anthem", "shared", "law", "language"],
        )
        planning_input = json.loads(self.endpoint.call_args_list[0].kwargs["input"])
        self.assertEqual((planning_input["question"], planning_input["history"]), (question, history))
        packet = json.loads(self.endpoint.call_args.kwargs["input"])
        self.assertEqual((packet["question"], packet["history"]), (question, history))
        self.assertEqual(packet["records"], result["retrieved"])
        self.assertEqual(result["usage"]["input_tokens"], 20)

    def test_dependent_second_query_uses_evidence_from_the_first_search(self):
        question = "Why did Lee stop making the product Basrai Brothers asked for?"
        first = "What product did Basrai Brothers request?"
        second = "Why did Lee stop making glue?"
        self.search.side_effect = [
            [passage("a"), passage("b"), passage("c"), passage("d"),
             passage("product", "Basrai Brothers asked Lee to find glue.")],
            [passage("market", "Offices no longer needed glue."), passage("e"), passage("f")],
        ]
        self.respond_with(
            plan("follow_up", [first]),
            {"mode": "limit", "paragraphs": [], "next_query": second,
             "bridge_term": "glue", "bridge_source_id": "product"},
            reply("Offices no longer needed the glue.", "product", "market"),
        )

        result = self.bot.ask(question)

        self.assertEqual(self.search.call_args_list, [call(first, k=5), call(second, k=5)])
        self.assertEqual(len(result["retrieved"]), 5)
        self.assertEqual([p["id"] for p in result["citations"]], ["product", "market"])
        self.assertEqual(json.loads(self.endpoint.call_args.kwargs["input"])["question"], question)
        self.assertEqual(result["usage"]["input_tokens"], 30)

    def test_first_search_can_already_answer_a_dependent_question(self):
        question = "Why did production of the product Basrai requested end?"
        self.search.return_value = [passage("both", "Basrai requested glue. Offices stopped buying it.")]
        answer = reply("Offices stopped buying the glue.", "both")
        answer.update(next_query="", bridge_term="", bridge_source_id="")
        self.respond_with(plan("follow_up", ["Basrai product"]), answer)

        result = self.bot.ask(question)

        self.search.assert_called_once_with("Basrai product", k=5)
        self.assertEqual(self.endpoint.call_count, 2)
        self.assertEqual(result["answer"], "Offices stopped buying the glue. [1]")

    def test_a_term_missing_from_the_cited_passage_cannot_trigger_a_second_search(self):
        first = "Basrai product"
        self.search.return_value = [passage("product", "Basrai requested glue.")]
        unsupported = {"mode": "limit", "paragraphs": [], "next_query": "Why did he stop making toys?",
                       "bridge_term": "toys", "bridge_source_id": "product"}
        self.respond_with(plan("follow_up", [first]), unsupported, unsupported)

        self.bot.ask("Why did Lee stop producing the product Basrai asked for?")

        self.search.assert_called_once_with(first, k=5)

    def test_ambiguous_references_and_greetings_do_not_trigger_retrieval(self):
        for kind, question, message in [
            ("clarify", "What did that country do?", "Which country do you mean?"),
            ("skip", "Hi!", "Hello! What would you like to explore?"),
        ]:
            with self.subTest(kind=kind):
                self.endpoint.reset_mock()
                self.respond_with(plan(kind, clarification=message))
                result = self.bot.ask(question)
                self.search.assert_not_called()
                self.assertEqual(self.endpoint.call_count, 1)
                self.assertEqual((result["mode"], result["answer"], result["citations"]), (kind, message, []))

    def test_invalid_plan_falls_back_to_the_original_question(self):
        question = "Which language was chosen for the anthem?"
        self.search.return_value = [passage("anthem", "The anthem uses Malay.")]
        self.respond_with(plan("search", ["first", "second", "third"]), reply("Malay.", "anthem"))

        result = self.bot.ask(question)

        self.search.assert_called_once_with(question, k=5)
        self.assertEqual(result["answer"], "Malay. [1]")

    def test_disabling_archive_also_skips_planning(self):
        self.respond_with(reply("Malay."))
        result = self.bot.ask("Which language was chosen for the anthem?", rag=False)

        self.search.assert_not_called()
        self.assertEqual(self.endpoint.call_count, 1)
        self.assertEqual(result["retrieved"], [])
