"""Offline regression tests, including a real SDK request through HTTP mock transport."""

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from typing import Any

from ssc_data import Sentence, group_abstracts, read_csv, read_pubmed, write_csv
from classify import build_prompt, check_examples, classify_groups, create_generator, parse_response, RESPONSE_SCHEMA
from evaluate import read_predictions, score_predictions


def json_response(labels: list[str]) -> str:
    """Create a model-response fixture with local one-based sentence IDs."""
    return json.dumps({"predictions": [{"sentence_id": i, "label": label}
                                      for i, label in enumerate(labels, 1)]})


class PipelineTests(unittest.TestCase):
    """Test preparation, isolated prompts, strict responses and complete evaluation."""

    def setUp(self) -> None:
        """Create a tiny, labelled fixture without real patient data."""
        self.data = [Sentence("a", 1, "Our aim was to test an intervention.", "OBJECTIVE"),
                     Sentence("a", 2, "Participants were assigned to groups.", "METHODS"),
                     Sentence("b", 1, "The findings support further study.", "CONCLUSIONS")]

    def test_pubmed_conversion_preserves_ids_and_tabs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "source.txt"
            input_path.write_text("###123\nOBJECTIVE\tAim.\nMETHODS\tA\tB.\n\n###456\nRESULTS\tResult.\n", encoding="utf-8")
            records = read_pubmed(input_path)
            self.assertEqual([s.key for s in records], [("123", 1), ("123", 2), ("456", 1)])
            self.assertEqual(records[1].text, "A\tB.")
            output = root / "data.csv"
            write_csv(output, records)
            self.assertEqual(records, read_csv(output, require_gold=True))
            with self.assertRaises(FileExistsError):
                write_csv(output, records)

    def test_invalid_gold_and_positions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            for body in ("a,1,text,WRONG\n", "a,2,text,METHODS\n", "a,1,text,METHODS\na,1,other,RESULTS\n"):
                path.write_text("abstract_id,sentence_id,text,gold_label\n" + body)
                with self.assertRaises(ValueError):
                    read_csv(path, require_gold=True)

    def test_group_order(self) -> None:
        groups = group_abstracts([self.data[1], self.data[2], self.data[0]])
        self.assertEqual([[s.key for s in group] for group in groups],
                         [[("a", 1), ("a", 2)], [("b", 1)]])

    def test_prompts_never_include_gold_or_previous_targets(self) -> None:
        prompts: list[str] = []
        def generate(prompt: str) -> str:
            """Record prompts for isolation checks and return a valid response."""
            prompts.append(prompt)
            return json_response(["METHODS"])
        results = list(classify_groups(self.data, [], "sentence", "test-model", generate))
        self.assertEqual(len(prompts), 3)
        for sentence, prompt in zip(self.data, prompts):
            payload = json.loads(prompt.split("\n", 1)[1])
            self.assertEqual(payload["target"], [{"sentence_id": 1, "text": sentence.text}])
            self.assertEqual(payload["examples"], [])
        self.assertTrue(all(result.status == "ok" for result in results))
        self.assertNotIn(self.data[0].text, prompts[1])

    def test_abstract_mode_aligns_by_number_not_response_order(self) -> None:
        def generate(prompt: str) -> str:
            """Return out-of-order results to test ID alignment."""
            payload = json.loads(prompt.split("\n", 1)[1])
            if len(payload["target"]) == 2:
                return json.dumps({"predictions": [{"sentence_id": 2, "label": "METHODS"},
                                                   {"sentence_id": 1, "label": "OBJECTIVE"}]})
            return json_response(["CONCLUSIONS"])
        results = list(classify_groups(self.data, [], "abstract", "test-model", generate))
        self.assertEqual([r.prediction for r in results], ["OBJECTIVE", "METHODS", "CONCLUSIONS"])
        self.assertEqual([r.sentence_id for r in results], [1, 2, 1])

    def test_invalid_responses_are_rejected(self) -> None:
        fixtures = [None, "", "not JSON", json_response(["TITLE"]), json_response(["METHODS"]),
                    '{"predictions":[{"sentence_id":1,"label":"METHODS"},{"sentence_id":1,"label":"RESULTS"}]}',
                    '{"predictions":[{"sentence_id":true,"label":"METHODS"},{"sentence_id":2,"label":"RESULTS"}]}',
                    '{"predictions":[],"predictions":[{"sentence_id":1,"label":"METHODS"},{"sentence_id":2,"label":"RESULTS"}]}']
        for response in fixtures:
            with self.subTest(response=response):
                with self.assertRaises(ValueError):
                    parse_response(response, 2)
        results = list(classify_groups(self.data, [], "abstract", "test-model", lambda _: "invalid"))
        self.assertEqual(len(results), len(self.data))
        self.assertTrue(all(r.status == "invalid_response" and not r.prediction for r in results))

    def test_demo_overlap_and_target_schema(self) -> None:
        with self.assertRaises(ValueError):
            check_examples(self.data, [self.data[0]])
        with self.assertRaises(ValueError):
            check_examples(self.data, [Sentence("other", 1, self.data[0].text, "OBJECTIVE")])
        example = Sentence("example", 1, "Example sentence.", "BACKGROUND")
        prompt = build_prompt([self.data[0]], [[example]], "sentence")
        payload = json.loads(prompt.split("\n", 1)[1])
        self.assertEqual(payload["examples"][0][0]["label"], "BACKGROUND")
        self.assertNotIn("label", payload["target"][0])
        self.assertNotIn("abstract_id", payload["target"][0])

    def test_evaluation_counts_invalid_and_missing(self) -> None:
        records = {("a", 1): {"status": "ok", "prediction": "OBJECTIVE"},
                   ("a", 2): {"status": "ok", "prediction": "TITLE"}}
        scores = score_predictions(self.data, records)
        self.assertAlmostEqual(scores["coverage"], 1 / 3)
        self.assertAlmostEqual(scores["accuracy"], 1 / 3)
        self.assertEqual(scores["accuracy_valid_only"], 1.0)
        self.assertEqual(scores["status_counts"], {"ok": 1, "invalid_label": 1, "missing": 1})
        with self.assertRaises(ValueError):
            score_predictions(self.data, {("unknown", 1): {"status": "ok", "prediction": "METHODS"}})

    def test_predictions_duplicate_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            path.write_text("abstract_id,sentence_id,prediction,status\na,1,METHODS,ok\na,1,RESULTS,ok\n")
            with self.assertRaises(ValueError):
                read_predictions(path)

    def test_api_failure_redaction_and_stop(self) -> None:
        class MockError(Exception):
            code = 401
        def fail(_: str) -> str:
            """Simulate an API error containing sensitive diagnostic text."""
            raise MockError("SYNTHETIC_SECRET_SHOULD_NOT_APPEAR")
        results = list(classify_groups(self.data, [], "sentence", "test-model", fail))
        self.assertEqual([r.status for r in results], ["api_error_401", "not_attempted", "not_attempted"])
        self.assertNotIn("SYNTHETIC_SECRET", repr(results))

    def test_no_key_fails_before_network(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=True):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                create_generator("test-model", 0.0, 100, 1000)

    def test_actual_sdk_config_with_mock_transport(self) -> None:
        """Exercise SDK serialization and parsing offline using a synthetic credential and HTTP response."""
        import httpx
        from google import genai
        from google.genai import types

        calls: list[dict[str, Any]] = []
        fake_key: str = "offline-test-placeholder"
        def handler(request: httpx.Request) -> httpx.Response:
            """Intercept every HTTP request; no external network is used."""
            self.assertEqual(request.headers.get("x-goog-api-key"), fake_key)
            body = json.loads(request.content)
            calls.append(body)
            return httpx.Response(200, json={"candidates": [{"content": {"role":"model", "parts":[
                {"text": json_response(["METHODS"])}]}, "finishReason":"STOP"}]})
        real_client = genai.Client
        def build_mock_client(**kwargs: Any) -> Any:
            """Route the real SDK through an in-process mock HTTP client."""
            options = kwargs["http_options"]
            kwargs["http_options"] = types.HttpOptions(
                timeout=options.timeout, retry_options=options.retry_options,
                httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
            )
            return real_client(**kwargs)
        with patch.dict(os.environ, {"GEMINI_API_KEY": fake_key}, clear=True):
            with patch("google.genai.Client", side_effect=build_mock_client):
                generate, close = create_generator("test-model", 0.0, 100, 1000)
                try:
                    output = generate("test prompt")
                finally:
                    close()
        self.assertEqual(parse_response(output, 1), {1: "METHODS"})
        self.assertEqual(len(calls), 1)
        self.assertNotIn(fake_key, json.dumps(calls))
        self.assertEqual(calls[0]["generationConfig"]["responseMimeType"], "application/json")


if __name__ == "__main__":
    unittest.main()
