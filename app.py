import streamlit as st
import asyncio
import os
import streamlit_shadcn_ui as ui
from PIL import Image

# Import backend
from src.backend import NewsVerifier
from src.db import log_verification, get_stats

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="NewsVerify | Intelligence Agent",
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
def save_uploaded_file(uploaded_file):
    if not os.path.exists("temp"):
        os.makedirs("temp")
    file_path = os.path.join("temp", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path

@st.cache_data(show_spinner=False)
def run_verification(file_path, user_claim):
    verifier = NewsVerifier()
    return asyncio.run(verifier.verify(file_path, user_claim))

# --- HEADER SECTION ---
col1, col2 = st.columns([0.8, 0.2])
with col1:
    st.title("🛡️ NewsVerify Agent")
    st.caption("OSINT-Powered Multimodal Fact Checking System v2.0")

with col2:
    # Live Database Stats Badge
    stats = get_stats()
    ui.metric_card(
        title="Threats Neutralized", 
        content=f"{stats['fake_count']}", 
        description=f"out of {stats['total']} checks", 
        key="stats_card"
    )

st.divider()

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
        
        # Professional UI Button
        verify_btn = st.button("🚀 Initialize Investigation", type="primary", use_container_width=True)

    if uploaded_file:
        st.markdown("#### Preview")
        image = Image.open(uploaded_file)
        st.image(image, use_column_width=True, caption="Source Media")

with right_panel:
    st.markdown("#### 2. Intelligence Report")
    
    if verify_btn and uploaded_file:
        file_path = save_uploaded_file(uploaded_file)
        
        # Custom Progress UI
        with st.status("⚙️ Running Neural Investigation...", expanded=True) as status:
            st.write("Target acquired. Encoding visual data...")
            st.write("Searching global knowledge base (SerpApi)...")
            st.write("Running provenance checks (Google Lens)...")
            st.write("Cross-referencing trusted nodes...")
            
            # RUN BACKEND
            data = run_verification(file_path, user_claim if user_claim else None)
            result = data['result']
            
            # Log to DB
            verdict_str = "Fake" if result['is_fake'] else "Real"
            log_verification(
                claim=data['claim'],
                verdict=verdict_str,
                confidence=result['confidence_score'],
                source_count=len(result['trusted_sources'])
            )
            
            status.update(label="Investigation Complete", state="complete", expanded=False)
        
        # --- VERDICT CARD ---
        st.write("") # Spacer
        
        if result['is_fake']:
            ui.badges(badge_list=[("MISINFORMATION DETECTED", "destructive")], class_name="flex gap-2", key="badge_fake")
            st.error(f"VERDICT: FAKE / MISLEADING ({result['confidence_score']}% Confidence)")
        else:
            ui.badges(badge_list=[("VERIFIED AUTHENTIC", "secondary")], class_name="flex gap-2", key="badge_real")
            st.success(f"VERDICT: LIKELY REAL ({result['confidence_score']}% Confidence)")

        # --- EXPLANATION & SOURCES ---
        st.markdown(f"""
        <div class="st-card">
            <h4 style="margin-top:0;">📝 Executive Summary</h4>
            <p style="font-size: 16px; line-height: 1.6;">{result['explanation']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Sources as "Cards"
        st.markdown("#### 🔗 Corroborating Evidence")
        if result['trusted_sources']:
            for i, source in enumerate(result['trusted_sources']):
                st.markdown(f"""
                <div style="padding: 10px; background-color: #21262D; border-radius: 5px; margin-bottom: 5px; border-left: 3px solid #00DDFF;">
                    <a href="{source}" target="_blank" style="text-decoration: none; color: #fff; font-weight: 500;">
                        🔗 Source {i+1}: {source[:60]}...
                    </a>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No direct web matches found. Verdict based on visual logic.")

        # Cleanup
        if os.path.exists(file_path):
            os.remove(file_path)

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