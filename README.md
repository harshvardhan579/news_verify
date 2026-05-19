# 🛡️ NewsVerify Agent
> **OSINT-Powered Multimodal Fact-Checking System (v2.0)**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-⚡-green?style=for-the-badge)](https://github.com/langchain-ai/langchain)
[![OpenAI GPT-4o](https://img.shields.io/badge/OpenAI-GPT--4o-orange?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com/)

**NewsVerify** is an advanced intelligence agent designed to combat digital misinformation and deepfakes. Combining modern **Multimodal Large Language Models (LLMs)** with real-time **OSINT (Open Source Intelligence)** engines, NewsVerify conducts automated, deep investigations into suspect images and captions. It analyzes visual content, checks image provenance (Reverse Image Search), cross-references active news cycles, and yields structured, highly confident fact-checking verdicts.

---

## 🔍 How It Works (System Architecture)

NewsVerify operates using a five-stage cognitive pipeline, orchestrating vision models and search engines in parallel to evaluate claims:

```mermaid
graph TD
    A[User Image & Claim] --> B[👁️ Multimodal Visual Encoder]
    A --> C[🌐 Provenance Tracker]
    
    B -->|Transcribes text & describes visuals| D[🤔 Query Strategist]
    C -->|Reverse Search Google Lens| D
    
    D -->|Generates 3 targeted search queries| E[⚡ Concurrent Search Engine]
    E -->|Scrapes top trusted outlets| F[⚖️ Deliberation Node]
    
    F -->|Strict verdict rules applied| G[🛡️ Structured Investigation Report]
```

1. **Vision Analysis (GPT-4o)**: Transcribes overlay text (OCR) and describes the visual assets, identifying key components (uniforms, rockets, license plates, locations).
2. **Provenance Tracking (SerpApi & Google Lens)**: Temporarily publishes the asset and queries Google Lens to track where the image has previously appeared on the web, catching **Recycled Media** (the "Time Travel" rule).
3. **Query Generation (LangChain)**: Formulates 3 targeted and distinct research queries based on the combined image description and user claim.
4. **Concurrent Web-Search**: Searches Google in parallel to scrape top verified news outlets and fact-checking organizations.
5. **Deliberation and Verdict**: Synthesizes the visual analysis, provenance report, and search evidence to issue a structured verdict (`is_fake`, `confidence_score`, `explanation`, and `trusted_sources`).

---

## ✨ Features

- 👁️ **Multimodal OCR & Visual Description**: Advanced visual decoding powered by GPT-4o.
- 🌐 **Image Provenance Check**: Google Lens reverse image searching through SerpApi to identify original image contexts.
- ⚡ **Asynchronous Investigation**: Concurrent multi-query Google searching for rapid, real-time results.
- 🔒 **Structured JSON Deliberation**: High factuality with rigid Pydantic verification models.
- 📊 **Beautiful Streamlit Dashboard**: Seamless, premium user experience with responsive cards, live DB counters, and custom styling.
- 📉 **Automated Benchmarking**: An integrated testing suite to benchmark accuracy over synthetic fake-news datasets.

---

## 🚀 Getting Started

### 📋 Prerequisites

Ensure you have the following installed on your local machine:
- **Python 3.9+**
- **pip** (Python package installer)

You will also need:
- An **OpenAI API Key** (for GPT-4o analysis and deliberation).
- A **SerpApi API Key** (for Google Search and Google Lens queries).

### 🛠️ Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/harshvardhan579/news_verify.git
   cd news_verify
   ```

2. **Configure Your Environment:**
   Create a `.env` file in the root directory:
   ```bash
   touch .env
   ```
   Add your keys to `.env`:
   ```env
   OPENAI_API_KEY=sk-proj-...
   SERPAPI_API_KEY=your_serpapi_key_here
   ```

3. **Set Up a Virtual Environment & Install Dependencies:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

---

## 🖥️ Running the Application

### Launch Streamlit Dashboard
Start the premium web user interface locally:
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

---

## 🧪 Testing & Benchmarking

NewsVerify comes equipped with an evaluation and testing suite to analyze the model's performance on real-world test cases.

### Run Key & System Checks
Run the diagnostic setup to ensure your API keys, visual engines, and search tools are functional:
```bash
python src/test_setup.py
```

### Run Accuracy Benchmark
Evaluate the verifier against an existing dataset containing both true claims and adversarial subtle/wild lies:
```bash
python tests/benchmark.py
```

---

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/) & [streamlit-shadcn-ui](https://github.com/okld/streamlit-shadcn-ui)
- **Agent Framework**: [LangChain](https://github.com/langchain-ai/langchain)
- **Visual Intelligence**: [OpenAI GPT-4o](https://openai.com/)
- **OSINT Engines**: [SerpApi](https://serpapi.com/) (Google Search / Google Lens)
- **Storage/Metrics**: [Supabase](https://supabase.com/) (Optional, falls back to memory stats seamlessly)

---

## 🛡️ Verdict Rules

To maximize accuracy and prevent hallucinations, the Deliberation Node adheres to strict verification principles:
1. **The AI/Doctoring Rule**: Any AI-generated or visually modified media supporting a factual claim is flagged as `FAKE`.
2. **The Time Travel Rule**: Real images used to depict a different, recent event, or associated with incorrect dates are flagged as `FAKE`.
3. **The Purely Descriptive Rule**: If a user claim simply describes what is literally in a real image (without claiming incorrect dates or specific event fabrications), the image is marked `REAL` (even if old).
4. **The Location Inconsistency Rule**: Strict verification of environmental elements (e.g., street signs, rocket launch pad details, flag badges) must align with the claimed context.

---

## 📝 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for more details.
