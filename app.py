import streamlit as st
import asyncio
import io
import streamlit_shadcn_ui as ui
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError

# Loading a local .env is an explicit application action. Library imports and
# offline tests never read it.
load_dotenv()

# Import backend
from src.backend import NewsVerifier, NewsVerifyError
from src.db import get_stats, initialize_database, log_verification
from src.uploads import temporary_upload

initialize_database()

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="NewsVerify | Evidence Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed" # Collapsed for a cleaner look
)

# --- CUSTOM CSS (THE MAGIC SAUCE) ---
st.markdown("""
    <style>
    /* Import modern font (Inter) */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Remove default top padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
    }
    
    /* Hide Streamlit Header & Footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom Card Style */
    .st-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    
    /* Success/Error Banner Text */
    .stAlert {
        font-weight: 600;
        border-radius: 8px;
    }
    
    /* Custom Button Hover */
    button[kind="primary"] {
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
        border: none;
        color: #000;
        font-weight: 700;
        transition: all 0.3s ease;
    }
    button[kind="primary"]:hover {
        transform: scale(1.02);
        box-shadow: 0 0 15px rgba(0, 221, 255, 0.5);
    }
    </style>
""", unsafe_allow_html=True)

# --- HELPER FUNCTIONS ---
def run_verification(file_path, user_claim, enable_reverse_image_search):
    verifier = NewsVerifier()
    return asyncio.run(
        verifier.verify(
            file_path,
            user_claim,
            enable_reverse_image_search=enable_reverse_image_search,
        )
    )


def render_stages(stages):
    labels = {
        "configuration": "Configuration",
        "image_validation": "Image validation",
        "vision": "Vision analysis",
        "provenance": "Provenance search",
        "search_strategy": "Search strategy",
        "evidence_search": "Evidence search",
        "verdict": "Assessment",
        "investigation": "Investigation",
    }
    icons = {"succeeded": "✅", "failed": "❌", "skipped": "⏭️", "pending": "◻️"}
    for stage_name, stage in stages.items():
        status_name = stage.get("status", "pending")
        st.write(
            f"{icons.get(status_name, '◻️')} **{labels.get(stage_name, stage_name)}** — "
            f"{stage.get('message', 'No status available.')}"
        )


# --- HEADER SECTION ---
if "session_checks" not in st.session_state:
    st.session_state.session_checks = 0
if "session_misleading" not in st.session_state:
    st.session_state.session_misleading = 0

col1, col2 = st.columns([0.8, 0.2])
with col1:
    st.title("🛡️ NewsVerify Agent")
    st.caption("Contextual multimodal verification assistant · Portfolio demonstration")

with col2:
    stats = get_stats()
    if stats["connected"]:
        ui.metric_card(
            title="Likely misleading",
            content=f"{stats['misleading_count']}",
            description=f"across {stats['total']} persisted checks",
            key="stats_card",
        )
    else:
        st.warning("🧪 **Demo mode — database not connected**")
        st.caption(
            f"Session only: {st.session_state.session_checks} completed checks · "
            f"{st.session_state.session_misleading} likely misleading"
        )

st.divider()
st.info(
    "**AI-assisted assessment:** NewsVerify helps investigate context using model analysis and "
    "search evidence. It is not an authoritative fact-check or a forensic deepfake detector. "
    "Review the cited evidence and original sources before drawing conclusions."
)

# --- MAIN WORKSPACE ---
# We use a 40/60 split for a dashboard feel
left_panel, right_panel = st.columns([1, 1.5], gap="large")

with left_panel:
    st.markdown("#### 1. Upload Evidence")
    
    # Styled Container
    with st.container(border=True):
        uploaded_file = st.file_uploader("Upload Image (JPG, PNG)", type=["jpg", "jpeg", "png"])
        
        user_claim = st.text_area(
            "Claim Context (Optional)", 
            placeholder="Paste the caption or tweet text here...",
            height=100
        )

        enable_reverse_image_search = st.checkbox(
            "Enable reverse-image search (uploads this image to a public temporary host).",
            value=False,
        )
        st.caption(
            "Privacy warning: when enabled, the image is sent to Telegra.ph and may be publicly accessible. "
            "Leave this off for private vision and text-search verification."
        )
        
        # Professional UI Button
        verify_btn = st.button("🚀 Initialize Investigation", type="primary", use_container_width=True)

    if uploaded_file:
        st.markdown("#### Preview")
        try:
            image = Image.open(io.BytesIO(uploaded_file.getvalue()))
            image.load()
            st.image(image, use_container_width=True, caption="Source Media")
        except (UnidentifiedImageError, OSError, ValueError):
            st.warning("This file cannot be previewed. Choose a valid, uncorrupted JPG or PNG.")

with right_panel:
    st.markdown("#### 2. Assessment Report")
    
    if verify_btn and uploaded_file:
        data = None
        failure_message = None
        failure_stages = {}

        with st.status("⚙️ Gathering and assessing evidence...", expanded=True) as status:
            try:
                # The context manager uses a random server filename and removes it on every path.
                with temporary_upload(uploaded_file) as file_path:
                    data = run_verification(
                        file_path,
                        user_claim if user_claim else None,
                        enable_reverse_image_search,
                    )
            except NewsVerifyError as error:
                failure_message = error.public_message
                failure_stages = error.stages
            except Exception:
                failure_message = "The investigation could not be completed safely. Please try again."
                failure_stages = {
                    "investigation": {
                        "status": "failed",
                        "message": "An unexpected internal failure was handled safely.",
                    }
                }

            stages = data.get("stages", {}) if data else failure_stages
            render_stages(stages)
            if failure_message:
                status.update(label="Investigation Failed", state="error", expanded=True)
            else:
                status.update(label="Investigation Complete", state="complete", expanded=False)

        if failure_message:
            st.error(failure_message)
        elif data:
            result = data["result"]

            if result["is_fake"] is True:
                verdict_str = "Likely misleading"
            elif result["is_fake"] is False:
                verdict_str = "Likely supported"
            else:
                verdict_str = "Inconclusive"

            st.session_state.session_checks += 1
            if result["is_fake"] is True:
                st.session_state.session_misleading += 1
            log_verification(
                claim=data["claim"],
                verdict=verdict_str,
                confidence=result["confidence_score"],
                source_count=len(result["trusted_sources"]),
            )

            st.write("")
            confidence_label = f"Model confidence: {result['confidence_score']}/100"
            if result["is_fake"] is True:
                ui.badges(
                    badge_list=[("LIKELY MISLEADING", "destructive")],
                    class_name="flex gap-2",
                    key="badge_fake",
                )
                st.error(f"ASSESSMENT: LIKELY MISLEADING · {confidence_label}")
            elif result["is_fake"] is False:
                ui.badges(
                    badge_list=[("LIKELY SUPPORTED", "secondary")],
                    class_name="flex gap-2",
                    key="badge_real",
                )
                st.success(f"ASSESSMENT: LIKELY SUPPORTED · {confidence_label}")
            else:
                ui.badges(
                    badge_list=[("INSUFFICIENT EVIDENCE", "outline")],
                    class_name="flex gap-2",
                    key="badge_inconclusive",
                )
                st.warning(f"ASSESSMENT: INCONCLUSIVE · {confidence_label}")

            st.caption(
                "Model confidence is a self-reported assessment score, not a scientifically "
                "calibrated probability of truth."
            )

            st.markdown("#### 📝 Executive Summary")
            st.write(result["explanation"])

            if data["stages"]["provenance"]["status"] == "skipped":
                st.info("Provenance search was skipped. The image was not uploaded publicly.")

            assessment = result.get("evidence_assessment", "no_evidence")
            evidence_headings = {
                "strong_corroboration": "🔗 Strong Corroborating Search Evidence",
                "weak_context": "🔗 Contextual Search Evidence",
                "contradictory": "🔗 Contradictory or Conflicting Search Evidence",
                "no_evidence": "🔗 Search Evidence",
            }
            st.markdown(f"#### {evidence_headings.get(assessment, '🔗 Search Evidence')}")
            trusted_sources = result.get("trusted_sources", [])
            if trusted_sources:
                for source in trusted_sources:
                    if not isinstance(source, dict):
                        continue
                    st.link_button(
                        source.get("title") or source.get("domain") or "Search result",
                        source["url"],
                        use_container_width=True,
                    )
                    quality = (
                        "configured higher-quality domain"
                        if source.get("domain_quality") == "configured_high_quality"
                        else "unrated domain"
                    )
                    st.caption(
                        f"{source.get('domain', 'unknown domain')} · "
                        f"{source.get('relationship', 'context')} · {quality} · "
                        f"{source.get('source_type', 'organic')} search evidence"
                    )
                    if source.get("snippet"):
                        st.write(source["snippet"])
            else:
                st.info(
                    "No model-selected search evidence is available for this conclusion. "
                    "This is explicitly treated as uncertainty, not corroboration."
                )

    elif verify_btn and not uploaded_file:
        ui.alert_dialog(
            show=True, 
            title="Input Error", 
            description="Please upload an image to begin the investigation.", 
            confirm_label="Dismiss", 
            key="alert_no_file"
        )

    else:
        # Empty State
        st.info("Waiting for input...")
