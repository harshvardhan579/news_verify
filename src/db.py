import os

try:
    from .safe_errors import safe_error_message
except ImportError:  # Support running this module directly.
    from safe_errors import safe_error_message

# Try to import supabase, but handle failure if library isn't installed
try:
    from supabase import create_client, Client
    SUPABASE_INSTALLED = True
except ImportError:
    SUPABASE_INSTALLED = False

supabase = None


def initialize_database(url=None, key=None):
    """Initialize optional persistence explicitly, never as an import side effect."""
    global supabase
    database_url = url if url is not None else os.getenv("SUPABASE_URL")
    database_key = key if key is not None else os.getenv("SUPABASE_KEY")
    if not (SUPABASE_INSTALLED and database_url and database_key):
        supabase = None
        return None
    try:
        supabase = create_client(database_url, database_key)
    except Exception as error:
        print(f"❌ {safe_error_message('Database setup', error)}")
        supabase = None
    return supabase

def log_verification(claim, verdict, confidence, source_count):
    """
    Log a completed assessment to Supabase when it is available.

    Returns True only when the row was persisted.
    """
    if not supabase:
        return False

    try:
        data = {
            "claim": claim[:500] if claim else "No Text",
            "verdict": verdict,
            "confidence": confidence,
            "source_count": source_count
        }
        supabase.table("verifications").insert(data).execute()
        return True
    except Exception as error:
        print(f"❌ {safe_error_message('Database log', error)}")
        return False

def get_stats():
    """
    Fetch persisted aggregate counts and report whether they are available.

    Counts are None when no database is configured or a query fails, so callers
    cannot mistake an unavailable global value for a real zero.
    """
    if not supabase:
        return {"connected": False, "total": None, "misleading_count": None}
        
    try:
        # Get count of all rows
        response = supabase.table("verifications").select("*", count="exact").execute()
        total = response.count
        
        # Include legacy "Fake" rows and the current calibrated label.
        misleading_response = (
            supabase.table("verifications")
            .select("*", count="exact")
            .in_("verdict", ["Fake", "Likely misleading"])
            .execute()
        )
        misleading_count = misleading_response.count

        if total is None or misleading_count is None:
            return {"connected": False, "total": None, "misleading_count": None}

        return {
            "connected": True,
            "total": total,
            "misleading_count": misleading_count,
        }
    except Exception as error:
        print(f"❌ {safe_error_message('Database statistics', error)}")
        return {"connected": False, "total": None, "misleading_count": None}
