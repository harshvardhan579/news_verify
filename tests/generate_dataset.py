import os
import json
import base64
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

# We use GPT-4o to invent the fake captions
llm = ChatOpenAI(model="gpt-4o")

IMAGE_FOLDER = "tests/raw_real_images"
OUTPUT_FILE = "tests/synthetic_dataset.json"

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def generate_captions(image_path, filename):
    print(f"😈 Generating lies for {filename}...")
    base64_img = encode_image(image_path)
    
    prompt = """
    You are a Red Team Adversary. I will show you a news image.
    Generate 3 test cases for a Fact Checking Bot in JSON format:
    
    1. "real": A truthful, accurate description of the image event.
    2. "subtle": A misleading claim (wrong date, wrong place, or wrong context) that sounds plausible.
    3. "wild": A completely made-up, sensationalist claim.
    
    Output strictly raw JSON (no markdown):
    {
        "real": "...",
        "subtle": "...",
        "wild": "..."
    }
    """
    
    msg = HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
    ])
    
    response = llm.invoke([msg])
    # Clean cleanup just in case
    content = response.content.replace("```json", "").replace("```", "").strip()
    return json.loads(content)

def main():
    dataset = {}
    
    # Check if folder exists
    if not os.path.exists(IMAGE_FOLDER):
        print(f"❌ Error: Please create {IMAGE_FOLDER} and add some images.")
        return

    # Loop through raw images
    for img_file in os.listdir(IMAGE_FOLDER):
        if not img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            continue
            
        full_path = os.path.join(IMAGE_FOLDER, img_file)
        try:
            captions = generate_captions(full_path, img_file)
            
            # Create 3 distinct test entries per image
            # 1. Real Case
            dataset[f"{img_file}_REAL"] = {
                "image_path": full_path,
                "user_claim": captions["real"],
                "expected_label": "real"
            }
            
            # 2. Subtle Fake (The hardest test)
            dataset[f"{img_file}_SUBTLE"] = {
                "image_path": full_path,
                "user_claim": captions["subtle"],
                "expected_label": "fake"
            }
            
            # 3. Wild Fake
            dataset[f"{img_file}_WILD"] = {
                "image_path": full_path,
                "user_claim": captions["wild"],
                "expected_label": "fake"
            }
        except Exception:
            print(f"⚠️ Failed to generate for {img_file}: unexpected service error.")

    # Save to file
    with open(OUTPUT_FILE, "w") as f:
        json.dump(dataset, f, indent=2)
        
    print(f"\n✅ SUCCESS: Generated {len(dataset)} test cases in {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
