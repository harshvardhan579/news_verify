import asyncio
import os
from pathlib import Path

import pytest

from src.backend import NewsVerifier


@pytest.mark.live
def test_live_verification_smoke():
    """Opt-in paid integration check; credentials must be exported by the caller."""
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("SERPAPI_API_KEY"):
        pytest.skip("export OPENAI_API_KEY and SERPAPI_API_KEY to run the live smoke test")
    image = Path(__file__).parent / "data" / "pope_puffer.jpeg"
    result = asyncio.run(
        NewsVerifier().verify(str(image), user_claim="A person is wearing a white coat.")
    )
    assert result["result"]["evidence_assessment"] in {
        "strong_corroboration",
        "weak_context",
        "contradictory",
        "no_evidence",
    }
