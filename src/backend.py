import asyncio
import base64
import os
import json
import requests
from datetime import datetime
from dotenv import load_dotenv
from typing import List, Optional

# LangChain / Pydantic Imports
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.utilities import SerpAPIWrapper
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

load_dotenv()

# --- STRUCTURED OUTPUT MODELS ---
class SearchQueries(BaseModel):
    queries: List[str] = Field(description="List of 3 distinct Google search queries.")

class VerificationResult(BaseModel):
    is_fake: bool = Field(description="True if the image/claim contains misinformation, False if true.")
    confidence_score: int = Field(description="0-100 score of how confident the model is in this verdict.")
    explanation: str = Field(description="Detailed 2-3 sentence reasoning for the verdict citing evidence.")
    trusted_sources: List[str] = Field(description="List of reliable URLs that support this verdict.")

class NewsVerifier:
    def __init__(self):
        # Temperature 0 for maximum factuality
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.0)
        self.search = SerpAPIWrapper()
        
    def _encode_image(self, image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def upload_to_telegraph(self, image_path):
        """
        Helper: Uploads a local image to Telegra.ph to get a public URL for Google Lens.
        """
        url = "https://telegra.ph/upload"
        try:
            with open(image_path, "rb") as f:
                # Telegra.ph expects a multipart/form-data upload
                response = requests.post(
                    url, 
                    files={"file": ("image.jpg", f, "image/jpeg")}
                )
            
            key = response.json()
            if isinstance(key, list) and "src" in key[0]:
                return f"https://telegra.ph{key[0]['src']}"
            return None
        except Exception as e:
            print(f"⚠️ Upload failed: {e}")
            return None

    def check_provenance(self, image_path):
        """
        Feature 1: Provenance Mode (Reverse Image Search)
        1. Uploads local image to public host.
        2. Sends Public URL to SerpApi (Google Lens).
        """
        print("🕵️‍♀️ Checking image provenance (Reverse Search)...")
        
        # 1. Get Public URL
        public_url = self.upload_to_telegraph(image_path)
        if not public_url:
            return "Could not upload image for reverse search."
            
        print(f"🌐 Public Image URL: {public_url}")

        # 2. Call SerpApi with the URL
        params = {
            "engine": "google_lens",
            "url": public_url,
            "api_key": os.getenv("SERPAPI_API_KEY")
        }
        
        try:
            response = requests.get("https://serpapi.com/search", params=params)
            data = response.json()
            
            if "visual_matches" not in data:
                return "No visual matches found."
            
            matches = data["visual_matches"]
            sources = [m.get("source", "Unknown") for m in matches[:5]]
            titles = [m.get("title", "No Title") for m in matches[:5]]
            
            return f"Image previously appeared on: {', '.join(sources)}. \nContexts: {', '.join(titles)}"
            
        except Exception as e:
            return f"Provenance check failed: {e}"

    def analyze_image(self, image_path):
        print(f"👀 Analyzing image: {image_path}...")
        base64_image = self._encode_image(image_path)

        prompt = """
        Analyze this image for a fact-checker. 
        1. Transcribe any text visible exactly.
        2. Describe the visual content in detail.
        
        Return format:
        CLAIM: [text]
        VISUALS: [description]
        """
        
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
            ]
        )
        response = self.llm.invoke([message])
        content = response.content
        
        try:
            claim = content.split("CLAIM:")[1].split("VISUALS:")[0].strip()
            visuals = content.split("VISUALS:")[1].strip()
        except:
            claim = "No text found"
            visuals = content
            
        return {"claim": claim, "visuals": visuals}

    def generate_search_queries(self, claim, visuals):
        print("🤔 Generating investigation strategy...")
        
        parser = JsonOutputParser(pydantic_object=SearchQueries)
        
        prompt = f"""
        You are a seasoned journalist. Create 3 diverse Google search queries to verify this image.
        1. A direct fact-check query.
        2. A reverse-context query (e.g., "origin of shark in flood photo").
        3. A broad event query.
        
        CLAIM: {claim}
        VISUALS: {visuals}
        
        {parser.get_format_instructions()}
        """
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        try:
            return parser.parse(response.content)['queries']
        except:
            return [f"fact check {claim}", f"origin of {visuals}"]

    async def execute_search(self, queries):
        print(f"⚡ Running {len(queries)} searches concurrently...")
        
        async def safe_search(query):
            try:
                return await self.search.arun(query)
            except Exception as e:
                return f"Error searching for {query}: {e}"

        results = await asyncio.gather(*[safe_search(q) for q in queries])
        
        aggregated = ""
        for q, r in zip(queries, results):
            aggregated += f"Query: {q}\nResult: {r}\n\n"
            
        return aggregated

    def get_verdict(self, claim, visuals, evidence, provenance):
        print("⚖️  Deliberating...")
        
        structured_llm = self.llm.with_structured_output(VerificationResult)
        
        # Get today's date so the model knows what "recent" means
        today_date = datetime.now().strftime("%Y-%m-%d")
        
        system_prompt = f"""
        You are a senior Fact-Checker. Analyze the evidence to verify the claim.
        CURRENT DATE: {today_date}
        
        RULES FOR VERDICT:
        1. AI/EDITED: If image is AI-generated or doctored -> FAKE.
        2. RECYCLED MEDIA (The "Time Travel" Rule):
           - If the claim says "happening now" or "recent" but the image is old -> FAKE.
           - If the claim is purely DESCRIPTIVE (e.g., "This is a photo of a flood") and the image is real -> TRUE (even if old).
           - If the claim uses a specific wrong date/event -> FAKE.
        3. LOCATION/DETAILS:
           - Check specific details (Location, Rocket Type, Uniforms). 
           - Example: If claim says "Paris" but signs are in English -> FAKE.
           - Example: If claim says "Cape Canaveral" but evidence says "Boca Chica" -> FAKE.
        4. PROVENANCE: Use the provenance report to confirm if the image is from a verified source.
        
        Output 'is_fake=True' only if there is a specific deception. Generic descriptions of real photos are 'is_fake=False'.
        """
        
        user_prompt = f"""
        CLAIM: {claim}
        VISUALS: {visuals}
        PROVENANCE REPORT: {provenance}
        SEARCH EVIDENCE: {evidence}
        """
        
        return structured_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])

    async def verify(self, image_path, user_claim=None):
        # 1. Vision
        analysis = self.analyze_image(image_path)
        
        # 2. Provenance
        provenance_report = self.check_provenance(image_path)
        
        # LOGIC CHANGE: If user provides a specific claim (like a tweet), use that.
        # Otherwise, fall back to whatever text was found inside the image (OCR).
        target_claim = user_claim if user_claim else analysis['claim']
        
        print(f"🎯 Verifying Claim: {target_claim}")
        
        # 3. Strategy (Pass the TARGET claim, not just the OCR claim)
        queries = self.generate_search_queries(target_claim, analysis['visuals'])
        
        # 4. Investigation
        evidence = await self.execute_search(queries)
        
        # 5. Verdict
        result_object = self.get_verdict(
            target_claim,  # <--- Use the target claim here
            analysis['visuals'], 
            evidence,
            provenance_report
        )
        
        return {
            "claim": target_claim,
            "visuals": analysis['visuals'],
            "queries": queries,
            "evidence": evidence,
            "provenance": provenance_report,
            "result": result_object.dict()
        }

if __name__ == "__main__":
    print("Backend loaded successfully.")