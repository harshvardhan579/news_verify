# NewsVerify

NewsVerify is a Streamlit portfolio project that combines image understanding and web-search evidence to help a reviewer assess the context of a news image and caption.

It produces **likely supported**, **likely misleading**, or **inconclusive** assessments for human review. It is not an authoritative fact-checking service or a forensic media detector.

## What it does

- Accepts a JPG or PNG and an optional claim; otherwise, it uses text transcribed from the image.
- Uses OpenAI GPT-4o to describe the image and create three distinct verification queries.
- Searches Google through SerpApi, normalizes and deduplicates results, and asks the model for a typed assessment grounded by evidence IDs.
- Optionally searches Google Lens after an explicit opt-in to upload the image to Telegra.ph.
- Shows stage-level failures and can record summary metrics in Supabase when persistence is configured.

> **Demo asset needed:** no verified screenshot or demo GIF of the running application is currently committed. Add a real capture under `docs/` and replace this instruction with the rendered asset; do not use the images under `tests/` as UI screenshots.

## Architecture

```mermaid
flowchart LR
    A["Streamlit: image + optional claim"] --> B["Random temporary file"]
    B --> C["Validate JPG/PNG"]
    C --> D["GPT-4o vision analysis"]
    D --> E["Choose user claim or transcribed text"]
    E --> F["GPT-4o: 3 search queries"]
    F --> G["3 concurrent SerpApi Google searches"]
    B -. "explicit opt-in" .-> H["Telegra.ph public upload"]
    H --> I["SerpApi Google Lens"]
    G --> J["Normalize, deduplicate, cap at 15, assign E001..."]
    I --> J
    J --> K["GPT-4o structured assessment"]
    K --> L["Resolve selected IDs to retained URLs"]
    L --> M["Streamlit report"]
    M -. "if configured" .-> N["Supabase summary row"]
    B --> O["Delete temporary file"]
```

The main orchestration is `NewsVerifier.verify()` in [`src/backend.py`](src/backend.py). The UI wraps an upload in the cleanup context from [`src/uploads.py`](src/uploads.py), calls the verifier, renders its stage map, and then attempts optional metric persistence.

## Verification pipeline

1. **Configuration and input validation:** both OpenAI and SerpApi keys are required. Pillow verifies that the upload bytes are JPEG or PNG.
2. **Visual analysis:** GPT-4o receives the image and returns `CLAIM:` and `VISUALS:` sections. A user-entered claim takes precedence over transcribed text.
3. **Optional provenance search:** when enabled, the image is posted to Telegra.ph and its public URL is submitted to Google Lens through SerpApi.
4. **Search strategy:** a JSON parser plus a Pydantic model requires exactly three non-empty, distinct queries.
5. **Evidence collection:** the three Google searches run concurrently. The application retains title, URL, snippet, domain, query, and source type; accepts only normalized HTTP(S) URLs; removes duplicate URLs; and caps combined text/provenance evidence at 15 records.
6. **Assessment:** GPT-4o receives the claim, visual description, provenance status, and structured evidence. Its Pydantic output includes a nullable verdict, a 0–100 model confidence score, an evidence classification, an explanation, and selected evidence IDs.
7. **Display boundary:** application code ignores unknown model-selected IDs and resolves only valid IDs to the URLs originally returned by SerpApi.

This is search-result grounding, not full-document verification: NewsVerify does not fetch and inspect each linked article. Titles and snippets can be incomplete, stale, or misleading.

## Important engineering decisions

- **Structured LLM outputs:** search-plan JSON is parsed and validated; the final verdict uses `with_structured_output(VerificationResult)`. Invalid or incomplete output becomes a controlled error. The vision response is only semi-structured text and is parsed defensively.
- **Evidence/source grounding:** URLs come from validated SerpApi records, not from a model URL field. Evidence IDs prevent invented URLs from reaching the UI. A small domain allowlist adds a hint (`configured_high_quality`); it is not a trust guarantee.
- **Graceful degradation:** provenance failure, individual search failure, and database failure do not crash the whole UI. Required configuration, valid image input, vision, search-plan generation, and final structured output remain hard dependencies and stop the investigation when they fail.
- **Privacy-controlled provenance search:** reverse-image search is off by default because it publishes the image to Telegra.ph. Even with this option off, the image is still sent to OpenAI for vision analysis, and claims/derived queries are sent to OpenAI and SerpApi. Temporary local uploads use random names and are removed on success or failure.
- **Optional persistence:** without Supabase, the UI uses explicitly session-scoped counters. When configured, it writes claim text, verdict, confidence, and source count. The repository currently provides neither a Supabase schema migration nor a declared `supabase` client dependency, so persistence requires an owner-provided compatible `verifications` table and client installation.

## Technology stack

- Python, `asyncio`, Requests, Pillow, Pydantic
- Streamlit and `streamlit-shadcn-ui`
- LangChain and `langchain-openai`, using the `gpt-4o` model
- SerpApi for Google Search and optional Google Lens results
- Supabase as an optional persistence adapter
- pytest, `unittest.mock`, and pytest-cov

Dependency versions are not pinned, so installs are not currently reproducible byte-for-byte. The offline suite described below was verified locally with Python 3.9.16.

## Local setup

From a shell:

```bash
git clone https://github.com/harshvardhan579/news_verify.git
cd news_verify
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example .env
```

`requirements-dev.txt` includes the application requirements and adds pytest tooling. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

### Safe environment configuration

[`.env.example`](.env.example) contains empty credential placeholders and a non-secret default domain list. Copy it to `.env`, fill values locally, and never commit `.env` or paste keys into logs or screenshots:

```dotenv
OPENAI_API_KEY=
SERPAPI_API_KEY=
SUPABASE_URL=
SUPABASE_KEY=
NEWSVERIFY_HIGH_QUALITY_DOMAINS=apnews.com,bbc.com,bbc.co.uk,reuters.com,snopes.com
```

OpenAI and SerpApi are required for an investigation. Supabase values and the domain allowlist are optional. `.env` is ignored by Git; `.env.example` is intentionally committed. Rotate any credential that has ever appeared in Git history or shared output.

## Run the Streamlit app

Run this from the repository root after configuring the required keys:

```bash
python -m streamlit run app.py
```

Streamlit normally opens `http://localhost:8501`. Uploading an image starts no investigation until **Initialize Investigation** is selected.

## Run offline tests

```bash
python -m pytest
```

The default test configuration skips the live test, removes paid-service credentials, blocks socket access, and mocks service boundaries. For a coverage report:

```bash
python -m pytest --cov=src --cov-report=term-missing
```

The offline suite covers image validation, upload cleanup, URL safety and deduplication, evidence-ID resolution, structured-output failures, service-error redaction, fallback behavior, timeouts, and disabled-by-default provenance.

## Optional live checks and benchmark

These commands make network requests and may consume paid OpenAI and SerpApi quota. Check current provider pricing and rate limits before running them. Do not use sensitive images or claims.

```bash
# One end-to-end verification. Credentials must be exported explicitly;
# the live pytest does not read .env.
OPENAI_API_KEY=... SERPAPI_API_KEY=... \
  python -m pytest -m live --run-live

# Diagnostic calls for one vision request and one search request; reads .env.
python src/test_setup.py

# 24 sequential labeled scenarios; reads .env and can make many paid calls.
python tests/benchmark.py
```

The benchmark uses the committed [`tests/synthetic_dataset.json`](tests/synthetic_dataset.json): eight news images, each paired with one model-generated “real,” “subtle,” and “wild” caption. It prints single-run label agreement and treats an inconclusive result as incorrect. It does not control search drift, repeat trials, calibrate confidence, or establish real-world accuracy. No benchmark score is claimed here.

## Example input and output

The following is **illustrative, not a captured run or benchmark result**.

**Input:** a news photo of a flooded street, with the claim: “This image shows flooding in Houston after yesterday’s storm.” Reverse-image search is left off.

**Possible output:**

```json
{
  "is_fake": null,
  "confidence_score": 28,
  "evidence_assessment": "weak_context",
  "explanation": "Search results discuss flooding in Houston, but the retained snippets do not establish that this image depicts that event.",
  "selected_sources": [{"evidence_id": "E002", "relationship": "context"}]
}
```

The UI labels this **Inconclusive** and presents only source IDs that resolve to retained SerpApi URLs. The confidence value is the model’s self-report, not a probability that the claim is true.

## Current limitations

- **Not an authoritative fact-check:** outputs are model-assisted assessments and require source inspection and human judgment.
- **Not forensic deepfake detection:** visual analysis may notice contextual inconsistencies but does not authenticate pixels, provenance metadata, or manipulation history.
- **Search and model dependency:** relevance and conclusions depend on GPT-4o behavior, SerpApi/Google coverage, result snippets, indexing, and service availability.
- **Potential API cost and rate limits:** one verification uses multiple model and search calls; the benchmark multiplies them across 24 cases.
- **Provenance privacy implications:** opting in sends the image to a public temporary host. Disabling it avoids that public upload, not the OpenAI vision request.
- **Confidence is not statistically calibrated:** the 0–100 score has no demonstrated correspondence to empirical correctness.
- Results can vary as models and live search indexes change. Dependencies and model name are not version-locked.
- The app accepts images only, limits display to model-selected search records, and does not retrieve full source documents.

## Future work

- Add a real, redacted UI screenshot or short demo GIF.
- Pin dependencies and add a supported-Python declaration for reproducible setup.
- Add source-page retrieval, publication-date handling, quotation-level citations, and stronger source-quality evaluation.
- Replace public provenance upload with a more privacy-preserving integration where available.
- Add a reviewed evaluation set, repeated runs, per-class metrics, abstention metrics, and confidence calibration.
- Add a Supabase migration, explicit client dependency, retention controls, and a way to disable claim logging.

## Repository structure

```text
app.py                       Streamlit UI and optional metric logging
src/backend.py               Verification orchestration and evidence boundaries
src/uploads.py               Random temporary-upload lifecycle
src/db.py                    Optional Supabase adapter
src/safe_errors.py           Credential-safe error classification
src/test_setup.py            Paid live diagnostics
tests/test_offline.py        Offline pytest coverage
tests/test_reliability.py    Reliability and failure-mode tests
tests/test_live_smoke.py     Explicitly opted-in live integration test
tests/benchmark.py           Paid 24-case benchmark runner
tests/synthetic_dataset.json Benchmark labels and image paths
requirements.txt             Application dependencies
requirements-dev.txt         Application plus test dependencies
.env.example                 Safe environment-variable template
pytest.ini                   Test discovery and live marker configuration
```

## Portfolio discussion points

A candidate can discuss why evidence IDs are safer than model-emitted URLs; why snippets are useful but insufficient grounding; where graceful degradation should stop; the privacy tradeoff of public reverse-image search; why an inconclusive state is preferable to forced binary output; and what is required to turn a synthetic, live-search benchmark into credible evaluation evidence.

## License

No license file is currently included. Unless the repository owner adds a license, the code should be treated as not licensed for reuse or redistribution.
