import os
from dotenv import load_dotenv

# Try to import supabase, but handle failure if library isn't installed
try:
    from supabase import create_client, Client
    SUPABASE_INSTALLED = True
except ImportError:
    SUPABASE_INSTALLED = False

load_dotenv()

# Initialize Client if keys exist
url = os.getenv("SUPABASE_URL")
key = os.getenv("SUPABASE_KEY")

if SUPABASE_INSTALLED and url and key:
    supabase: Client = create_client(url, key)
else:
    supabase = None

def log_verification(claim, verdict, confidence, source_count):
    """
    Logs a verification run to Supabase.
    Fails silently if DB is not set up.
    """
    if not supabase:
        # Debug print so you know it's being called but not saved
        # print("📝 [Mock DB] Logged verification (No DB connected)")
        return

    try:
        data = {
            "claim": claim[:500] if claim else "No Text",
            "verdict": verdict,
            "confidence": confidence,
            "source_count": source_count
        }
        supabase.table("verifications").insert(data).execute()
    except Exception as e:
        print(f"❌ Database Log Error: {e}")

def get_stats():
    """
    Fetches global stats for the UI.
    Returns dummy data if DB is not set up.
    """
    if not supabase:
        # Return fake "Mock" stats so the UI looks populated
        return {"total": 124, "fake_count": 38}
        
    try:
        # Get count of all rows
        response = supabase.table("verifications").select("*", count="exact").execute()
        total = response.count
        
        # Get count of 'Fake' verdicts
        fake_response = supabase.table("verifications").select("*", count="exact").eq("verdict", "Fake").execute()
        fake_count = fake_response.count
        
        return {"total": total, "fake_count": fake_count}
    except:
        return {"total": 0, "fake_count": 0}