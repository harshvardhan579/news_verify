import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_community.utilities import SerpAPIWrapper
try:
    from .safe_errors import safe_error_message
except ImportError:  # Support the documented `python src/test_setup.py` command.
    from safe_errors import safe_error_message

# 1. Load environment variables
load_dotenv()
openai_key = os.getenv("OPENAI_API_KEY")
serp_key = os.getenv("SERPAPI_API_KEY")

print("--- System Check ---")

if not openai_key:
    print("❌ OpenAI API Key missing! Check .env file.")
else:
    print("✅ OpenAI API Key detected.")

if not serp_key:
    print("❌ SerpApi Key missing! Check .env file.")
else:
    print("✅ SerpApi Key detected.")

# 2. Test Computer Vision (GPT-4o)
print("\n--- Testing Vision Capabilities ---")
try:
    chat = ChatOpenAI(model="gpt-4o", max_tokens=100)
    
    # Use local test_image.webp encoded in base64 (just like our backend does)
    import base64
    test_image_path = "test_image.webp"
    if not os.path.exists(test_image_path):
        test_image_path = "cali.jpg"
        
    with open(test_image_path, "rb") as image_file:
        base64_image = base64.b64encode(image_file.read()).decode("utf-8")
        
    message = HumanMessage(
        content=[
            {"type": "text", "text": "What is in this image? Be brief."},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
        ]
    )
    
    response = chat.invoke([message])
    print(f"✅ AI Response: {response.content}")

except Exception as error:
    print(f"❌ {safe_error_message('Vision test', error)}")

# 3. Test Search Tool (SerpApi)
print("\n--- Testing Search Capabilities ---")
try:
    search = SerpAPIWrapper()
    result = search.run("Current President of France")
    print(f"✅ Search Result: {result}")
    
except Exception as error:
    print(f"❌ {safe_error_message('Search test', error)}")

print("\n--- Phase 1 Complete ---")
