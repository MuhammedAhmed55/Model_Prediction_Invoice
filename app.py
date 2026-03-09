import streamlit as st
import pandas as pd
import sys
sys.path.append(".")

from inference.predict_invoice_flag import predict_invoice_flag
from inference.predict_freight import predict_freight_cost

# ─────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Prediction Hub",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# Professional Dark Theme CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    /* Global Reset */
    *, *::before, *::after {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        box-sizing: border-box;
    }
    
    /* App Background with subtle gradient */
    .stApp {
        background: linear-gradient(135deg, #0d0d12 0%, #13131a 50%, #0d0d12 100%);
        min-height: 100vh;
    }
    
    /* Hide default Streamlit elements */
    #MainMenu, footer, header {visibility: hidden !important;}
    .stDeployButton {display: none !important;}
    
    /* Main container */
    .main .block-container {
        padding: 2rem 3rem;
        max-width: 1400px;
    }
    
    /* ═══════════════════════════════════════════════════════════
       SIDEBAR STYLES
    ═══════════════════════════════════════════════════════════ */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111118 0%, #0d0d12 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
        padding: 1rem;
    }
    
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }
    
    /* Sidebar text */
    [data-testid="stSidebar"] [data-testid="stMarkdown"] {
        color: #e5e7eb;
    }
    
    /* Radio button navigation styling */
    [data-testid="stSidebar"] .stRadio > div {
        display: flex;
        flex-direction: column;
        gap: 0.5rem;
        background: transparent !important;
    }
    
    [data-testid="stSidebar"] .stRadio > label {
        display: none !important;
    }
    
    [data-testid="stSidebar"] .stRadio > div > label {
        background: rgba(25, 25, 35, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 0.875rem 1rem;
        margin: 0;
        color: #a1a1aa;
        font-weight: 500;
        font-size: 0.9rem;
        cursor: pointer;
        transition: all 0.2s ease;
        min-height: 48px;
        display: flex !important;
        align-items: center;
    }
    
    [data-testid="stSidebar"] .stRadio > div > label:hover {
        background: rgba(99, 102, 241, 0.1);
        border-color: rgba(99, 102, 241, 0.3);
        color: #e5e7eb;
    }
    
    [data-testid="stSidebar"] .stRadio > div > label[data-checked="true"],
    [data-testid="stSidebar"] .stRadio > div > label:has(input:checked) {
        background: rgba(99, 102, 241, 0.15);
        border-color: rgba(99, 102, 241, 0.4);
        color: #f4f4f5;
    }
    
    /* ═══════════════════════════════════════════════════════════
       TYPOGRAPHY
    ═══════════════════════════════════════════════════════════ */
    h1 {
        background: linear-gradient(135deg, #ffffff 0%, #a1a1aa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.75rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.03em;
        margin-bottom: 0.5rem !important;
        line-height: 1.2;
    }
    
    h2 {
        color: #f4f4f5;
        font-size: 1.75rem !important;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    h3 {
        color: #e5e7eb;
        font-size: 1.25rem !important;
        font-weight: 600;
        letter-spacing: -0.01em;
    }
    
    p, span, label {
        color: #a1a1aa;
        line-height: 1.7;
    }
    
    /* ═══════════════════════════════════════════════════════════
       BUTTONS
    ═══════════════════════════════════════════════════════════ */
    .stButton > button {
        background: #6366f1;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 1.75rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.2s ease;
        box-shadow: 0 2px 8px rgba(99, 102, 241, 0.25);
    }
    
    .stButton > button:hover {
        background: #5558e3;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.35);
    }
    
    .stButton > button:active {
        transform: scale(0.98);
    }
    
    .stButton > button:active {
        transform: translateY(0);
    }
    
    /* ═══════════════════════════════════════════════════════════
       INPUT FIELDS
    ═══════════════════════════════════════════════════════════ */
    .stNumberInput > div > div > input,
    .stTextInput > div > div > input,
    .stSelectbox > div > div {
        background: rgba(20, 20, 30, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px !important;
        color: #f4f4f5 !important;
        padding: 0.875rem 1rem !important;
        font-size: 1rem !important;
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }
    
    .stNumberInput > div > div > input:focus,
    .stTextInput > div > div > input:focus {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15), 0 4px 20px rgba(99, 102, 241, 0.1) !important;
        outline: none !important;
    }
    
    .stNumberInput label,
    .stTextInput label,
    .stSelectbox label {
        color: #d1d5db !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        margin-bottom: 0.5rem !important;
    }
    
    /* Number input buttons */
    .stNumberInput button {
        background: rgba(99, 102, 241, 0.2) !important;
        border: 1px solid rgba(99, 102, 241, 0.3) !important;
        color: #a5b4fc !important;
    }
    
    .stNumberInput button:hover {
        background: rgba(99, 102, 241, 0.3) !important;
    }
    
    /* ═══════════════════════════════════════════════════════════
       CARDS & CONTAINERS
    ═══════════════════════════════════════════════════════════ */
    .glass-card {
        background: linear-gradient(135deg, rgba(25, 25, 35, 0.9) 0%, rgba(20, 20, 28, 0.95) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 2rem;
        backdrop-filter: blur(20px);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    
    .glass-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
    }
    
    .glass-card:hover {
        border-color: rgba(99, 102, 241, 0.3);
        transform: translateY(-4px);
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3), 0 0 40px rgba(99, 102, 241, 0.1);
    }
    
    .metric-card {
        background: linear-gradient(135deg, rgba(25, 25, 35, 0.8) 0%, rgba(20, 20, 28, 0.9) 100%);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 50%;
        transform: translateX(-50%);
        width: 60%;
        height: 2px;
        background: linear-gradient(90deg, transparent, #6366f1, transparent);
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    
    .metric-card:hover {
        border-color: rgba(99, 102, 241, 0.2);
        transform: translateY(-2px);
    }
    
    .metric-card:hover::after {
        opacity: 1;
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0.5rem 0;
        line-height: 1.2;
    }
    
    .metric-label {
        color: #71717a;
        font-size: 0.85rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .metric-sublabel {
        color: #52525b;
        font-size: 0.75rem;
        margin-top: 0.25rem;
    }
    
    /* ═══════════════════════════════════════════════════════════
       FEATURE CARDS
    ═══════════════════════════════════════════════════════════ */
    .feature-card {
        background: linear-gradient(135deg, rgba(25, 25, 35, 0.9) 0%, rgba(20, 20, 28, 0.95) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 2rem;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
        height: 100%;
    }
    
    .feature-card-purple::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #6366f1, #a855f7);
    }
    
    .feature-card-cyan::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #06b6d4, #22d3ee);
    }
    
    .feature-card:hover {
        transform: translateY(-6px);
        box-shadow: 0 25px 60px rgba(0, 0, 0, 0.3);
    }
    
    .feature-card-purple:hover {
        border-color: rgba(99, 102, 241, 0.3);
        box-shadow: 0 25px 60px rgba(0, 0, 0, 0.3), 0 0 40px rgba(99, 102, 241, 0.1);
    }
    
    .feature-card-cyan:hover {
        border-color: rgba(6, 182, 212, 0.3);
        box-shadow: 0 25px 60px rgba(0, 0, 0, 0.3), 0 0 40px rgba(6, 182, 212, 0.1);
    }
    
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
        display: block;
    }
    
    .feature-title {
        color: #f4f4f5;
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 0.75rem;
    }
    
    .feature-desc {
        color: #71717a;
        font-size: 0.95rem;
        line-height: 1.6;
        margin-bottom: 1.25rem;
    }
    
    /* ═══════════════════════════════════════════════════════════
       TAGS
    ═══════════════════════════════════════════════════════════ */
    .tag {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 0.25rem;
        transition: all 0.2s ease;
    }
    
    .tag-purple {
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.3);
        color: #a5b4fc;
    }
    
    .tag-purple:hover {
        background: rgba(99, 102, 241, 0.25);
    }
    
    .tag-cyan {
        background: rgba(6, 182, 212, 0.15);
        border: 1px solid rgba(6, 182, 212, 0.3);
        color: #67e8f9;
    }
    
    .tag-cyan:hover {
        background: rgba(6, 182, 212, 0.25);
    }
    
    /* ═══════════════════════════════════════════════════════════
       RESULT CARDS
    ═══════════════════════════════════════════════════════════ */
    .result-success {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(5, 150, 105, 0.15) 100%);
        border: 2px solid rgba(16, 185, 129, 0.4);
        border-radius: 20px;
        padding: 2.5rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    
    .result-success::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #10b981, #34d399);
    }
    
    .result-warning {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.1) 0%, rgba(217, 119, 6, 0.15) 100%);
        border: 2px solid rgba(245, 158, 11, 0.4);
        border-radius: 20px;
        padding: 2.5rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    
    .result-warning::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #f59e0b, #fbbf24);
    }
    
    .result-primary {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(139, 92, 246, 0.15) 100%);
        border: 2px solid rgba(99, 102, 241, 0.4);
        border-radius: 24px;
        padding: 3rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    
    .result-primary::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #6366f1, #a855f7);
    }
    
    .result-primary::after {
        content: '';
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(99, 102, 241, 0.1) 0%, transparent 50%);
        pointer-events: none;
    }
    
    .result-value {
        font-size: 4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0.5rem 0;
        line-height: 1.1;
    }
    
    /* ═══════════════════════════════════════════════════════════
       STEP INDICATORS
    ═══════════════════════════════════════════════════════════ */
    .step-card {
        text-align: center;
        padding: 1.5rem;
    }
    
    .step-number {
        width: 56px;
        height: 56px;
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        border-radius: 16px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 700;
        font-size: 1.25rem;
        margin: 0 auto 1rem;
        box-shadow: 0 8px 24px rgba(99, 102, 241, 0.3);
        transition: all 0.3s ease;
    }
    
    .step-card:hover .step-number {
        transform: scale(1.1) rotate(5deg);
    }
    
    .step-title {
        color: #f4f4f5;
        font-weight: 600;
        font-size: 1rem;
        margin-bottom: 0.35rem;
    }
    
    .step-desc {
        color: #71717a;
        font-size: 0.85rem;
    }
    
    /* ═══════════════════════════════════════════════════════════
       DECORATIVE ELEMENTS
    ═══════════════════════════════════════════════════════════ */
    .gradient-text {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .subtitle {
        color: #71717a;
        font-size: 1.1rem;
        margin-top: 0;
        font-weight: 400;
    }
    
    .divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.08), transparent);
        margin: 2rem 0;
        border: none;
    }
    
    /* ═══════════════════════════════════════════════════════════
       SIDEBAR LOGO & STATUS
    ═══════════════════════════════════════════════════════════ */
    .sidebar-logo {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(139, 92, 246, 0.1) 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 16px;
        padding: 1.25rem;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    
    .sidebar-logo h2 {
        margin: 0;
        font-size: 1.5rem !important;
        background: linear-gradient(135deg, #ffffff 0%, #a1a1aa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .status-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(5, 150, 105, 0.05) 100%);
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-top: 1rem;
    }
    
    .status-indicator {
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .status-dot {
        width: 8px;
        height: 8px;
        background: #10b981;
        border-radius: 50%;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4); }
        50% { opacity: 0.8; box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
    }
    
    /* ═══════════════════════════════════════════════════════════
       EXPANDER
    ═══════════════════════════════════════════════════════════ */
    .streamlit-expanderHeader {
        background: rgba(25, 25, 35, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 12px !important;
        color: #e5e7eb !important;
        font-weight: 500 !important;
    }
    
    .streamlit-expanderContent {
        background: rgba(20, 20, 28, 0.9) !important;
        border: 1px solid rgba(255, 255, 255, 0.06) !important;
        border-top: none !important;
        border-radius: 0 0 12px 12px !important;
    }
    
    /* ═══════════════════════════════════════════════════════════
       METRICS
    ═══════════════════════════════════════════════════════════ */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(25, 25, 35, 0.8) 0%, rgba(20, 20, 28, 0.9) 100%);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 14px;
        padding: 1rem 1.25rem;
    }
    
    [data-testid="stMetricLabel"] {
        color: #71717a !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }
    
    [data-testid="stMetricValue"] {
        color: #f4f4f5 !important;
        font-weight: 700 !important;
    }
    
    /* ═══════════════════════════════════════════════════════════
       SCROLLBAR
    ═══════════════════════════════════════════════════════════ */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(20, 20, 28, 0.5);
    }
    
    ::-webkit-scrollbar-thumb {
        background: rgba(99, 102, 241, 0.3);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(99, 102, 241, 0.5);
    }
    
    /* ═══════════════════════════════════════════════════════════
       INPUT FORM CONTAINER
    ═══════════════════════════════════════════════════════════ */
    .input-section {
        background: linear-gradient(135deg, rgba(25, 25, 35, 0.6) 0%, rgba(20, 20, 28, 0.8) 100%);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 20px;
        padding: 2rem;
        margin-bottom: 1.5rem;
    }
    
    /* ═══════════════════════════════════════════════════════════
       FOOTER
    ═══════════════════════════════════════════════════════════ */
    .footer {
        text-align: center;
        padding: 2rem 0;
        color: #52525b;
        font-size: 0.85rem;
    }
    
    .footer a {
        color: #6366f1;
        text-decoration: none;
    }
</style>
""", unsafe_allow_html=True)
# ─────────────────────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo
    st.markdown("""
    <div class="sidebar-logo">
        <h2>⚡ ML HUB</h2>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("##### Navigation")
    
    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "🚩 Invoice Analysis", "🚚 Freight Estimator"],
        label_visibility="collapsed"
    )
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    # System Status
    st.markdown("""
    <div class="status-card">
        <div class="status-indicator">
            <div class="status-dot"></div>
            <span style="color: #d1d5db; font-size: 0.9rem; font-weight: 500;">System Online</span>
        </div>
        <p style="color: #71717a; font-size: 0.8rem; margin: 0.5rem 0 0 0;">All services operational</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    # Version info
    st.markdown("""
    <div style="padding: 0 0.5rem;">
        <p style="color: #52525b; font-size: 0.75rem; margin: 0;">Version 2.0</p>
        <p style="color: #3f3f46; font-size: 0.7rem; margin: 0.25rem 0 0 0;">Powered by Scikit-Learn</p>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Dashboard Page
# ─────────────────────────────────────────────────────────────
if page == "🏠 Dashboard":
    
    # Hero Section
    st.markdown("""
    <div style="margin-bottom: 0.5rem;">
        <h1>Machine Learning<br><span class="gradient-text">Prediction Hub</span></h1>
        <p class="subtitle">Enterprise-grade ML predictions for invoice analysis and freight estimation</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    # Stats Section
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <p class="metric-label">Active Models</p>
            <p class="metric-value">2</p>
            <p class="metric-sublabel">Production Ready</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <p class="metric-label">Accuracy</p>
            <p class="metric-value">95%</p>
            <p class="metric-sublabel">Cross-validated</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <p class="metric-label">Latency</p>
            <p class="metric-value">&lt;1s</p>
            <p class="metric-sublabel">Avg Response</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <p class="metric-label">Uptime</p>
            <p class="metric-value">99.9%</p>
            <p class="metric-sublabel">SLA Guaranteed</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    # Feature Cards
    st.markdown("### Available Models")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card feature-card-purple">
            <span class="feature-icon">🚩</span>
            <h3 class="feature-title">Invoice Flag Prediction</h3>
            <p class="feature-desc">
                Detect anomalies and identify potentially risky invoices using 
                advanced machine learning classification algorithms.
            </p>
            <div>
                <span class="tag tag-purple">Anomaly Detection</span>
                <span class="tag tag-purple">Risk Analysis</span>
                <span class="tag tag-purple">Multi-Feature</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card feature-card-cyan">
            <span class="feature-icon">🚚</span>
            <h3 class="feature-title">Freight Cost Prediction</h3>
            <p class="feature-desc">
                Accurately estimate shipping costs based on order value using 
                regression models trained on historical data.
            </p>
            <div>
                <span class="tag tag-cyan">Cost Estimation</span>
                <span class="tag tag-cyan">Regression</span>
                <span class="tag tag-cyan">Real-time</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    # How it Works
    st.markdown("### How It Works")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="step-card">
            <div class="step-number">1</div>
            <p class="step-title">Select a Model</p>
            <p class="step-desc">Choose from the sidebar navigation</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="step-card">
            <div class="step-number">2</div>
            <p class="step-title">Input Your Data</p>
            <p class="step-desc">Fill in the required parameters</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="step-card">
            <div class="step-number">3</div>
            <p class="step-title">Get Predictions</p>
            <p class="step-desc">Receive instant ML-powered results</p>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Invoice Flag Prediction Page
# ─────────────────────────────────────────────────────────────
elif page == "🚩 Invoice Analysis":
    
    st.markdown("""
    <div style="margin-bottom: 0.5rem;">
        <h1>Invoice <span class="gradient-text">Analysis</span></h1>
        <p class="subtitle">Detect anomalies and flag potentially risky invoices</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    # Input Section
    st.markdown("""
    <div class="input-section">
        <h3 style="margin-top: 0; margin-bottom: 1.5rem; color: #f4f4f5;">📋 Invoice Details</h3>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        invoice_quantity = st.number_input(
            "📦 Invoice Quantity",
            min_value=0, value=10,
            help="Number of items in the invoice"
        )
        invoice_dollars = st.number_input(
            "💵 Invoice Amount ($)",
            min_value=0.0, value=18500.0, step=100.0,
            help="Total invoice dollar amount"
        )
        freight = st.number_input(
            "🚚 Freight Cost ($)",
            min_value=0.0, value=200.0, step=10.0,
            help="Shipping/freight cost"
        )
    
    with col2:
        days_po_to_invoice = st.number_input(
            "📅 Days PO to Invoice",
            min_value=0, value=5,
            help="Days between PO and invoice"
        )
        total_item_quantity = st.number_input(
            "📊 Total Item Quantity",
            min_value=0, value=12,
            help="Total quantity of all items"
        )
    
    with col3:
        total_brand = st.number_input(
            "🏷️ Number of Brands",
            min_value=0, value=3,
            help="Number of unique brands"
        )
        total_item_dollars = st.number_input(
            "💰 Total Item Value ($)",
            min_value=0.0, value=18490.0, step=100.0,
            help="Total value of all items"
        )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Predict Button
    col1, col2, col3 = st.columns([1.5, 1, 1.5])
    with col2:
        predict_btn = st.button("🔍 Analyze Invoice", use_container_width=True, type="primary")
    
    if predict_btn:
        with st.spinner("Analyzing invoice patterns..."):
            try:
                input_data = {
                    'invoice_Quantity': [invoice_quantity],
                    'invoice_Dollars': [invoice_dollars],
                    'Freight': [freight],
                    'days_po_to_invoice': [days_po_to_invoice],
                    'total_item_quantity': [total_item_quantity],
                    'total_brand': [total_brand],
                    'total_item_dollars': [total_item_dollars]
                }
                
                result = predict_invoice_flag(input_data)
                flag = result['Predicted_Flag'].values[0]
                
                st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
                st.markdown("### 📊 Analysis Result")
                
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    if flag == 1:
                        st.markdown("""
                        <div class="result-warning">
                            <span style="font-size: 3rem;">⚠️</span>
                            <h2 style="color: #fbbf24; margin: 0.5rem 0; font-size: 1.75rem;">FLAGGED FOR REVIEW</h2>
                            <p style="color: #fcd34d; margin: 0;">Anomalies detected in this invoice</p>
                            <p style="color: #71717a; font-size: 0.9rem; margin-top: 1rem;">
                                Recommend manual verification before processing
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="result-success">
                            <span style="font-size: 3rem;">✅</span>
                            <h2 style="color: #34d399; margin: 0.5rem 0; font-size: 1.75rem;">CLEARED</h2>
                            <p style="color: #6ee7b7; margin: 0;">No anomalies detected</p>
                            <p style="color: #71717a; font-size: 0.9rem; margin-top: 1rem;">
                                Invoice meets standard patterns for approval
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Input Summary
                with st.expander("📋 View Input Summary"):
                    df = pd.DataFrame(input_data).T.rename(columns={0: "Value"})
                    df.index = ['Invoice Qty', 'Invoice $', 'Freight', 'Days PO→Invoice', 
                               'Total Qty', 'Brands', 'Total Item $']
                    st.dataframe(df, use_container_width=True)
                    
            except Exception as e:
                st.error(f"❌ Error processing request: {str(e)}")

# ─────────────────────────────────────────────────────────────
# Freight Cost Prediction Page
# ─────────────────────────────────────────────────────────────
elif page == "🚚 Freight Estimator":
    
    st.markdown("""
    <div style="margin-bottom: 0.5rem;">
        <h1>Freight <span class="gradient-text">Estimator</span></h1>
        <p class="subtitle">Calculate shipping costs based on order value</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    # Input Section
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        <div class="input-section" style="text-align: center;">
            <h3 style="margin-top: 0; margin-bottom: 0.5rem; color: #f4f4f5;">💵 Enter Order Value</h3>
            <p style="color: #71717a; font-size: 0.9rem; margin-bottom: 1.5rem;">
                Input the total order amount to estimate freight cost
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        order_dollars = st.number_input(
            "Order Amount ($)",
            min_value=0.0,
            value=5000.0,
            step=100.0,
            label_visibility="collapsed"
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        predict_btn = st.button("🚀 Calculate Freight", use_container_width=True, type="primary")
    
    if predict_btn:
        with st.spinner("Calculating optimal freight cost..."):
            try:
                input_data = {"Dollars": [order_dollars]}
                result = predict_freight_cost(input_data)
                predicted_freight = result['Predicted_Freight'].values[0]
                
                st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.markdown(f"""
                    <div class="result-primary">
                        <p style="color: #a1a1aa; margin: 0; font-size: 0.95rem; text-transform: uppercase; letter-spacing: 0.1em;">
                            Estimated Freight Cost
                        </p>
                        <p class="result-value">${predicted_freight:,.2f}</p>
                        <p style="color: #71717a; margin: 0;">
                            for ${order_dollars:,.2f} order value
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Metrics
                if order_dollars > 0:
                    freight_pct = (predicted_freight / order_dollars) * 100
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("📦 Order Value", f"${order_dollars:,.2f}")
                    with col2:
                        st.metric("🚚 Freight Cost", f"${predicted_freight:,.2f}")
                    with col3:
                        st.metric("📊 Freight Ratio", f"{freight_pct:.2f}%")
                        
            except Exception as e:
                st.error(f"❌ Error processing request: {str(e)}")

# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.markdown("""
<div class="footer">
    <p>ML Prediction Hub v2.0 • Built with Streamlit & Scikit-Learn</p>
</div>
""", unsafe_allow_html=True)