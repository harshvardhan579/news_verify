import asyncio
import base64
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from src import db
from src.backend import (
    EvidenceAssessment,
    InvalidImageError,
    NewsVerifier,
    NewsVerifyError,
    OpenAIServiceError,
    SearchEvidence,
    SourceSelection,
    StructuredOutputError,
    VerificationResult,
    deduplicate_evidence,
    normalize_url,
    resolve_selected_sources,
)
from src.uploads import temporary_upload


FIXTURE_IMAGE = Path(__file__).parent / "data" / "pope_puffer.jpeg"


class FakeUpload:
    def __init__(self, data=b"fixture bytes"):
        self._data = data
        self.name = "../../untrusted-name.jpg"

    def getbuffer(self):
        return self._data


def verifier(**kwargs):
    return NewsVerifier(openai_api_key="offline", serpapi_api_key="offline", **kwargs)


def evidence(url, evidence_id=""):
    return SearchEvidence(
        evidence_id=evidence_id,
        query="verification query",
        title="A result",
        url=url,
        snippet="Relevant context",
        domain="example.com",
    )


def test_valid_fixture_is_encoded_exactly():
    encoded, media_type = verifier()._validated_image(str(FIXTURE_IMAGE))
    assert media_type == "image/jpeg"
    assert base64.b64decode(encoded) == FIXTURE_IMAGE.read_bytes()


@pytest.mark.parametrize("kind", ["missing", "corrupted"])
def test_missing_or_corrupted_images_are_rejected(tmp_path, kind):
    path = tmp_path / "image.jpg"
    if kind == "corrupted":
        path.write_bytes(b"not an image")
    with pytest.raises(InvalidImageError, match="not a valid image|corrupted"):
        verifier()._validated_image(str(path))


def test_structured_search_results_are_sanitized_and_typed():
    payload = {
        "organic_results": [
            {"title": " Report ", "link": "HTTPS://Reuters.com:443/world/item#top", "snippet": " Facts "},
            {"title": "Bad", "link": "javascript:alert(1)", "snippet": "ignored"},
            "malformed",
        ]
    }
    results = verifier(high_quality_domains=["reuters.com"])._extract_evidence(
        payload, "claim check", "organic_results", "organic"
    )
    assert len(results) == 1
    assert results[0].url == "https://reuters.com/world/item"
    assert results[0].domain_quality == "configured_high_quality"
    assert results[0].snippet == "Facts"


def test_url_validation_and_deduplication():
    assert normalize_url(" HTTPS://Example.COM:443/story#section ") == "https://example.com/story"
    assert normalize_url("javascript:alert(1)") is None
    assert normalize_url("https://user:secret@example.com/") is None
    unique = deduplicate_evidence(
        [evidence("https://EXAMPLE.com:443/story#one"), evidence("https://example.com/story")]
    )
    assert [(item.evidence_id, item.url) for item in unique] == [
        ("E001", "https://example.com/story")
    ]


def test_structured_verdict_dict_is_parsed():
    structured = Mock()
    structured.invoke.return_value = {
        "is_fake": None,
        "confidence_score": 25,
        "explanation": "Evidence is insufficient.",
        "evidence_assessment": "no_evidence",
        "selected_sources": [],
    }
    llm = Mock()
    llm.with_structured_output.return_value = structured
    result = verifier(llm=llm).get_verdict("claim", "visuals", [], "skipped")
    assert result == VerificationResult(
        is_fake=None,
        confidence_score=25,
        explanation="Evidence is insufficient.",
        evidence_assessment=EvidenceAssessment.NO_EVIDENCE,
        selected_sources=[],
    )


@pytest.mark.parametrize(
    "output",
    [
        {"is_fake": False},
        {"is_fake": False, "confidence_score": 101, "explanation": "x", "evidence_assessment": "weak_context"},
        "not structured",
    ],
)
def test_invalid_or_incomplete_model_output_is_controlled(output):
    structured = Mock()
    structured.invoke.return_value = output
    llm = Mock()
    llm.with_structured_output.return_value = structured
    with pytest.raises(StructuredOutputError, match="invalid verdict format"):
        verifier(llm=llm).get_verdict("claim", "visuals", [], "skipped")


def test_openai_failure_is_wrapped_without_leaking_details():
    llm = Mock()
    llm.invoke.side_effect = type("APIConnectionError", (Exception,), {})("secret payload")
    with pytest.raises(OpenAIServiceError) as caught:
        verifier(llm=llm).analyze_image("encoded", "image/jpeg")
    assert "could not be reached" in caught.value.public_message
    assert "secret" not in caught.value.public_message


def test_serpapi_failure_is_wrapped_without_network_access():
    http = Mock()
    http.get.side_effect = requests.ConnectionError("secret URL and key")
    with pytest.raises(NewsVerifyError) as caught:
        verifier(http_client=http)._serpapi_request({"engine": "google", "q": "claim"})
    assert "could not be reached" in caught.value.public_message
    assert "secret" not in caught.value.public_message


def test_provenance_disabled_never_uploads():
    service = verifier()
    service.analyze_image = Mock(return_value={"claim": "caption", "visuals": "scene"})
    service.upload_to_telegraph = Mock(side_effect=AssertionError("must not upload"))
    service.generate_search_queries = Mock(return_value=["one", "two", "three"])

    async def no_results(_queries):
        return [], []

    service.execute_search = no_results
    service.get_verdict = Mock(
        return_value=VerificationResult(
            is_fake=None,
            confidence_score=10,
            explanation="No evidence.",
            evidence_assessment="no_evidence",
        )
    )
    result = asyncio.run(service.verify(str(FIXTURE_IMAGE)))
    service.upload_to_telegraph.assert_not_called()
    assert result["stages"]["provenance"]["status"] == "skipped"
    assert "not uploaded" in result["provenance"]


@pytest.mark.parametrize("fail", [False, True])
def test_temporary_upload_is_cleaned_after_success_and_failure(fail):
    saved_path = None
    with pytest.raises(RuntimeError) if fail else nullcontext():
        with temporary_upload(FakeUpload()) as path:
            saved_path = Path(path)
            assert saved_path.exists()
            assert "untrusted-name" not in saved_path.name
            if fail:
                raise RuntimeError("pipeline failed")
    assert saved_path is not None and not saved_path.exists()


def test_database_unavailable_and_query_failure_fall_back(monkeypatch):
    monkeypatch.setattr(db, "supabase", None)
    assert db.log_verification("claim", "Inconclusive", 10, 0) is False
    assert db.get_stats() == {"connected": False, "total": None, "misleading_count": None}

    failing_database = Mock()
    failing_database.table.side_effect = ConnectionError("database unavailable")
    monkeypatch.setattr(db, "supabase", failing_database)
    assert db.log_verification("claim", "Inconclusive", 10, 0) is False
    assert db.get_stats() == {"connected": False, "total": None, "misleading_count": None}


def test_hallucinated_source_ids_and_urls_cannot_reach_display():
    retained = deduplicate_evidence([evidence("https://example.com/real")])
    verdict = VerificationResult(
        is_fake=False,
        confidence_score=60,
        explanation="Limited support.",
        evidence_assessment="weak_context",
        selected_sources=[
            SourceSelection(evidence_id="https://invented.example/fake", relationship="corroborates"),
            SourceSelection(evidence_id="E999", relationship="corroborates"),
            SourceSelection(evidence_id="E001", relationship="context"),
        ],
    )
    displayed = resolve_selected_sources(verdict, retained)
    assert [item.url for item in displayed] == ["https://example.com/real"]


def test_network_guard_rejects_accidental_socket_access():
    import socket

    with pytest.raises(AssertionError, match="external network"):
        socket.create_connection(("example.com", 443))
