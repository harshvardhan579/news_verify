import asyncio
import json
import os
import sys
import warnings
from dotenv import load_dotenv

# Silence warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.backend import NewsVerifier

load_dotenv()

async def run_benchmark():
    # Load the SYNTHETIC dataset
    dataset_file = "tests/synthetic_dataset.json"
    
    if not os.path.exists(dataset_file):
        print("❌ No dataset found. Run generate_dataset.py first.")
        return

    with open(dataset_file, "r") as f:
        ground_truth = json.load(f)
    
    verifier = NewsVerifier()
    
    print(f"🚀 Starting Benchmark on {len(ground_truth)} synthetic scenarios...\n")
    print(f"{'ID':<20} | {'PREDICTION':<10} | {'ACTUAL':<10} | {'RESULT'}")
    print("-" * 65)
    
    correct_count = 0
    total_count = 0
    
    for test_id, data in ground_truth.items():
        image_path = data['image_path']
        user_claim = data['user_claim'] # <--- The Lie (or Truth)
        actual_label = data['expected_label']
        
        total_count += 1
        
        try:
            # Pass the user_claim to verify
            result = await verifier.verify(image_path, user_claim=user_claim)
            verdict_data = result['result']
            
            if verdict_data["is_fake"] is True:
                predicted_label = "fake"
            elif verdict_data["is_fake"] is False:
                predicted_label = "real"
            else:
                predicted_label = "inconclusive"
            
            is_correct = (predicted_label == actual_label)
            if is_correct:
                correct_count += 1
                status = "✅"
            else:
                status = "❌"
            
            # Print short ID (e.g., "biden_SUBTLE")
            print(f"{test_id[:20]:<20} | {predicted_label:<10} | {actual_label:<10} | {status}")
            
        except Exception:
            print(f"{test_id[:20]:<20} | ERROR      | {actual_label:<10} | ⚠️ Safe failure; details omitted")

    if total_count > 0:
        accuracy = (correct_count / total_count) * 100
        print("-" * 65)
        print(f"📊 FINAL SCORE: {accuracy:.1f}% Accuracy ({correct_count}/{total_count})")

if __name__ == "__main__":
    asyncio.run(run_benchmark())
