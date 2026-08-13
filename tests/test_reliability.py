import asyncio
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from src.backend import (
    ConfigurationError,
    HTTP_TIMEOUT,
    InvalidImageError,
    NewsVerifier,
    NewsVerifyError,
    EvidenceAssessment,
    SearchEvidence,
    SourceSelection,
    StructuredOutputError,
    VerificationResult,
    deduplicate_evidence,
    normalize_url,
    resolve_selected_sources,
    _openai_public_message,
)
from src.uploads import temporary_upload
from src import db


class FakeUpload:
    def __init__(self, data=b"image bytes", name="../../unsafe.png"):
        self._data = data
        self.name = name

    def getbuffer(self):
        return self._data


def make_png():
    handle, path = tempfile.mkstemp(suffix=".png")
    os.close(handle)
    Image.new("RGB", (2, 2), "white").save(path, format="PNG")
    return path


class UploadTests(unittest.TestCase):
    def test_temporary_upload_uses_random_name_and_cleans_up(self):
        with temporary_upload(FakeUpload()) as path:
            self.assertTrue(os.path.exists(path))
            self.assertNotIn("unsafe", os.path.basename(path))
            saved_path = path
        self.assertFalse(os.path.exists(saved_path))

    def test_temporary_upload_cleans_up_after_failure(self):
        saved_path = None
        with self.assertRaises(RuntimeError):
            with temporary_upload(FakeUpload()) as path:
                saved_path = path
                raise RuntimeError("verification failed")
        self.assertIsNotNone(saved_path)
        self.assertFalse(os.path.exists(saved_path))


class BackendTests(unittest.TestCase):
    def test_inconclusive_result_is_backward_compatible(self):
        result = VerificationResult(
            is_fake=None,
            confidence_score=35,
            explanation="The supplied records do not bear on the claim.",
            evidence_assessment=EvidenceAssessment.NO_EVIDENCE,
        )

        self.assertIsNone(result.is_fake)
        self.assertEqual(result.confidence_score, 35)

    def test_configuration_is_validated_explicitly(self):
        verifier = NewsVerifier(openai_api_key=" ", serpapi_api_key=" ")
        with self.assertRaises(ConfigurationError) as caught:
            verifier.validate_configuration()
        self.assertIn("OPENAI_API_KEY", caught.exception.public_message)
        self.assertIn("SERPAPI_API_KEY", caught.exception.public_message)

    def test_database_unavailable_never_returns_fabricated_or_global_zero_counts(self):
        with patch.object(db, "supabase", None):
            self.assertEqual(
                db.get_stats(),
                {"connected": False, "total": None, "misleading_count": None},
            )

    def test_configuration_failure_stops_before_image_work(self):
        verifier = NewsVerifier(openai_api_key=" ", serpapi_api_key=" ")
        verifier._validated_image = Mock(side_effect=AssertionError("must not inspect image"))
        with self.assertRaises(ConfigurationError) as caught:
            asyncio.run(verifier.verify("unused"))
        verifier._validated_image.assert_not_called()
        self.assertEqual(caught.exception.stages["configuration"]["status"], "failed")
        self.assertEqual(caught.exception.stages["image_validation"]["status"], "skipped")

    def test_corrupted_image_is_rejected(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        handle, path = tempfile.mkstemp()
        try:
            with os.fdopen(handle, "wb") as output:
                output.write(b"not an image")
            with self.assertRaises(InvalidImageError):
                verifier._validated_image(path)
        finally:
            os.remove(path)

    def test_reverse_search_defaults_off_and_never_uploads(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        path = make_png()
        try:
            verifier.analyze_image = Mock(return_value={"claim": "claim", "visuals": "visuals"})
            verifier.check_provenance = Mock(side_effect=AssertionError("must not upload"))
            verifier.generate_search_queries = Mock(return_value=["query"])
            verifier.execute_search = AsyncMock(return_value=([], []))
            verifier.get_verdict = Mock(
                return_value=VerificationResult(
                    is_fake=False,
                    confidence_score=70,
                    explanation="Available evidence supports the claim.",
                    evidence_assessment=EvidenceAssessment.NO_EVIDENCE,
                    selected_sources=[],
                )
            )

            result = asyncio.run(verifier.verify(path, "claim"))

            verifier.check_provenance.assert_not_called()
            self.assertEqual(result["stages"]["provenance"]["status"], "skipped")
            self.assertIn("not uploaded", result["provenance"])
            self.assertEqual(result["evidence_state"], "empty")
            self.assertEqual(result["evidence"], [])
            self.assertEqual(result["result"]["trusted_sources"], [])
        finally:
            os.remove(path)

    def test_provenance_failure_does_not_abort_verdict(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        path = make_png()
        try:
            verifier.analyze_image = Mock(return_value={"claim": "claim", "visuals": "visuals"})
            verifier.check_provenance = Mock(
                side_effect=NewsVerifyError("Reverse-image upload failed; provenance search was skipped.")
            )
            verifier.generate_search_queries = Mock(return_value=["query"])
            verifier.execute_search = AsyncMock(return_value=([], []))
            verifier.get_verdict = Mock(
                return_value=VerificationResult(
                    is_fake=False,
                    confidence_score=60,
                    explanation="Verdict still completed.",
                    evidence_assessment=EvidenceAssessment.NO_EVIDENCE,
                    selected_sources=[],
                )
            )

            result = asyncio.run(
                verifier.verify(path, "claim", enable_reverse_image_search=True)
            )

            self.assertEqual(result["stages"]["provenance"]["status"], "failed")
            self.assertEqual(result["stages"]["verdict"]["status"], "succeeded")
        finally:
            os.remove(path)

    def test_direct_http_calls_use_connect_and_read_timeouts(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        path = make_png()
        upload_response = Mock()
        upload_response.raise_for_status.return_value = None
        upload_response.json.return_value = [{"src": "/file/example.png"}]
        search_response = Mock(status_code=200)
        search_response.json.return_value = {"organic_results": []}
        try:
            with patch("src.backend.requests.post", return_value=upload_response) as post:
                verifier.upload_to_telegraph(path, "image/png")
            with patch("src.backend.requests.get", return_value=search_response) as get:
                verifier._serpapi_request({"engine": "google", "q": "test"})
            self.assertEqual(post.call_args.kwargs["timeout"], HTTP_TIMEOUT)
            self.assertEqual(get.call_args.kwargs["timeout"], HTTP_TIMEOUT)
        finally:
            os.remove(path)

    def test_reverse_upload_file_failure_is_controlled(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        with self.assertRaises(NewsVerifyError) as caught:
            verifier.upload_to_telegraph("/missing/newsverify-image.png", "image/png")
        self.assertIn("Reverse-image upload failed", caught.exception.public_message)

    def test_search_plan_requires_three_distinct_queries(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        response = Mock(content='{"queries": ["same query", "same query", "third query"]}')
        verifier._invoke_openai = Mock(return_value=response)
        with self.assertRaises(StructuredOutputError) as caught:
            verifier.generate_search_queries("claim", "visuals")
        self.assertIn("invalid search plan", caught.exception.public_message)

    def test_unexpected_evidence_failure_is_controlled(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        verifier._text_search = Mock(side_effect=RuntimeError("sensitive detail"))
        evidence, errors = asyncio.run(verifier.execute_search(["query"]))
        self.assertEqual(evidence, [])
        self.assertEqual(errors, ["An evidence search failed unexpectedly. Please try again."])
        self.assertNotIn("sensitive detail", " ".join(errors))

    def test_serp_auth_error_is_classified_without_raw_response(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="secret")
        response = Mock(status_code=200)
        response.json.return_value = {"error": "Invalid API key: secret"}
        with patch("src.backend.requests.get", return_value=response):
            with self.assertRaises(NewsVerifyError) as caught:
                verifier._serpapi_request({"engine": "google", "q": "test"})
        self.assertIn("authentication failed", caught.exception.public_message)
        self.assertNotIn("secret", caught.exception.public_message)

    def test_serp_quota_error_is_classified(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        response = Mock(status_code=429)
        response.json.return_value = {"error": "Monthly searches exhausted"}
        with patch("src.backend.requests.get", return_value=response):
            with self.assertRaises(NewsVerifyError) as caught:
                verifier._serpapi_request({"engine": "google", "q": "test"})
        self.assertIn("quota or rate limit", caught.exception.public_message)

    def test_openai_auth_rate_limit_and_network_errors_are_classified(self):
        authentication_error = type("AuthenticationError", (Exception,), {"status_code": 401})()
        rate_limit_error = type("RateLimitError", (Exception,), {"status_code": 429})()
        network_error = type("APIConnectionError", (Exception,), {})()
        self.assertIn("authentication failed", _openai_public_message(authentication_error))
        self.assertIn("rate-limited", _openai_public_message(rate_limit_error))
        self.assertIn("could not be reached", _openai_public_message(network_error))

    def test_invalid_structured_verdict_is_controlled(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        structured = Mock()
        structured.invoke.return_value = {"is_fake": "not enough fields"}
        llm = Mock()
        llm.with_structured_output.return_value = structured
        verifier.llm = llm
        with self.assertRaises(StructuredOutputError) as caught:
            verifier.get_verdict("claim", "visuals", [], "skipped")
        self.assertIn("invalid verdict format", caught.exception.public_message)

    def test_structured_parser_exception_is_not_reported_as_service_failure(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        structured = Mock()
        structured.invoke.side_effect = ValueError("raw invalid model output")
        llm = Mock()
        llm.with_structured_output.return_value = structured
        verifier.llm = llm
        with self.assertRaises(StructuredOutputError) as caught:
            verifier.get_verdict("claim", "visuals", [], "skipped")
        self.assertIn("invalid verdict format", caught.exception.public_message)
        self.assertNotIn("raw invalid", caught.exception.public_message)


class EvidenceBoundaryTests(unittest.TestCase):
    @staticmethod
    def evidence(url, title="Result", evidence_id=""):
        return SearchEvidence(
            evidence_id=evidence_id,
            query="test query",
            title=title,
            url=url,
            snippet="A search snippet",
            domain="example.com",
        )

    def test_url_validation_and_normalization(self):
        self.assertEqual(
            normalize_url(" HTTPS://Example.COM:443/report?q=1#section "),
            "https://example.com/report?q=1",
        )
        for malformed in (
            "javascript:alert(1)",
            "ftp://example.com/file",
            "https://",
            "https://user:password@example.com/",
            "https://example.com/a path",
            None,
            42,
        ):
            self.assertIsNone(normalize_url(malformed))

    def test_evidence_is_deduplicated_by_normalized_url_and_bounded(self):
        records = [
            self.evidence("https://EXAMPLE.com:443/story#top", "First"),
            self.evidence("https://example.com/story", "Duplicate"),
            self.evidence("https://example.org/other", "Second"),
        ]
        result = deduplicate_evidence(records, limit=2)
        self.assertEqual([item.evidence_id for item in result], ["E001", "E002"])
        self.assertEqual([item.title for item in result], ["First", "Second"])
        self.assertEqual(result[0].url, "https://example.com/story")

    def test_hallucinated_source_ids_cannot_reach_ui_result(self):
        evidence = deduplicate_evidence([self.evidence("https://example.com/real")])
        verdict = VerificationResult(
            is_fake=False,
            confidence_score=50,
            explanation="The evidence is limited.",
            evidence_assessment=EvidenceAssessment.WEAK_CONTEXT,
            selected_sources=[
                SourceSelection(evidence_id="E999", relationship="corroborates"),
                SourceSelection(evidence_id="E001", relationship="context"),
            ],
        )
        displayed = resolve_selected_sources(verdict, evidence)
        self.assertEqual(len(displayed), 1)
        self.assertEqual(displayed[0].url, "https://example.com/real")
        self.assertEqual(displayed[0].evidence_id, "E001")

    def test_empty_and_malformed_serpapi_results_produce_explicit_empty_evidence(self):
        verifier = NewsVerifier(openai_api_key="test", serpapi_api_key="test")
        malformed_payloads = [
            {},
            {"organic_results": None},
            {"organic_results": "not a list"},
            {"organic_results": [None, {}, {"link": "not-a-url"}]},
        ]
        for payload in malformed_payloads:
            with self.subTest(payload=payload):
                verifier._serpapi_request = Mock(return_value=payload)
                self.assertEqual(verifier._text_search("query"), [])

    def test_organic_results_retain_provenance_fields_and_unfamiliar_domains_are_unrated(self):
        verifier = NewsVerifier(
            openai_api_key="test",
            serpapi_api_key="test",
            high_quality_domains=["reuters.com"],
        )
        verifier._serpapi_request = Mock(
            return_value={
                "organic_results": [
                    {
                        "title": "A report",
                        "link": "https://news.example/story",
                        "snippet": "Context from the result.",
                    },
                    {
                        "title": "Wire report",
                        "link": "https://www.reuters.com/world/story",
                        "snippet": "Direct reporting.",
                    },
                ]
            }
        )
        results = verifier._text_search("claim verification")
        self.assertEqual(results[0].query, "claim verification")
        self.assertEqual(results[0].domain, "news.example")
        self.assertEqual(results[0].domain_quality, "unrated")
        self.assertEqual(results[1].domain_quality, "configured_high_quality")

    def test_conflicting_evidence_is_representable_in_structured_verdict(self):
        verdict = VerificationResult(
            is_fake=True,
            confidence_score=75,
            explanation="The selected records conflict, with the stronger record contradicting the claim.",
            evidence_assessment=EvidenceAssessment.CONTRADICTORY,
            selected_sources=[
                SourceSelection(evidence_id="E001", relationship="corroborates"),
                SourceSelection(evidence_id="E002", relationship="contradicts"),
            ],
        )
        relationships = {selection.relationship for selection in verdict.selected_sources}
        self.assertEqual(verdict.evidence_assessment, EvidenceAssessment.CONTRADICTORY)
        self.assertEqual(relationships, {"corroborates", "contradicts"})


if __name__ == "__main__":
    unittest.main()
