"""
streamlit_app.py — 🐱 Cat Vocalization Translator (Full SaaS)

A premium Streamlit interface with:
- Supabase Auth (login / signup / guest mode)
- Supabase Database (translation history)
- Supabase Storage (audio upload storage)
- Premium dark UI with glassmorphism

Usage:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import json
import tempfile
import uuid
from datetime import datetime

import numpy as np
import streamlit as st
import torch

# Ensure project root is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import load_fixed_length, to_melspectrogram, LABEL_NAMES
from src.model import build_model


# ── Constants ─────────────────────────────────────────────────────────────────
MAX_FILE_SIZE_MB = 10
GUEST_TRANSLATION_LIMIT = 3
SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "samples")

TRANSLATIONS = {
    0: {
        "emoji": "🍽️",
        "label": "Hungry",
        "message": "I'm hungry — feed me!",
        "detail": "Your cat is vocalizing in a way associated with mealtime anticipation.",
        "color": "#f59e0b",
        "gradient": "linear-gradient(135deg, #f59e0b22, #d9770622)",
    },
    1: {
        "emoji": "😿",
        "label": "Anxious",
        "message": "I'm feeling anxious, this place is unfamiliar…",
        "detail": "This vocalization pattern is associated with isolation or unfamiliar environments.",
        "color": "#8b5cf6",
        "gradient": "linear-gradient(135deg, #8b5cf622, #6d28d922)",
    },
    2: {
        "emoji": "🪮",
        "label": "Being Groomed",
        "message": "I'm being brushed — tolerating it… barely.",
        "detail": "This sound was made during a grooming/brushing session.",
        "color": "#10b981",
        "gradient": "linear-gradient(135deg, #10b98122, #05966922)",
    },
}

SAMPLE_FILES = {
    "🍽️ Hungry meow": "sample_food.wav",
    "😿 Anxious meow": "sample_isolation.wav",
    "🪮 Brushing meow": "sample_brushing.wav",
}


# ── CSS ───────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global ─────────────────────────────────────────────────── */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    .stApp {
        background: #0f0f1a;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* ── Hero Section ───────────────────────────────────────────── */
    .hero-container {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
        position: relative;
        overflow: hidden;
    }

    .hero-container::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 30% 50%, #a78bfa15 0%, transparent 50%),
                    radial-gradient(circle at 70% 50%, #f59e0b10 0%, transparent 50%);
        animation: hero-glow 8s ease-in-out infinite alternate;
    }

    @keyframes hero-glow {
        0% { transform: rotate(0deg) scale(1); }
        100% { transform: rotate(5deg) scale(1.05); }
    }

    .hero-emoji {
        font-size: 4rem;
        display: inline-block;
        animation: float 3s ease-in-out infinite;
        position: relative;
        z-index: 1;
    }

    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }

    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #a78bfa, #f59e0b, #10b981);
        background-size: 200% 200%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: gradient-shift 4s ease infinite;
        margin: 0.5rem 0;
        position: relative;
        z-index: 1;
    }

    @keyframes gradient-shift {
        0%, 100% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
    }

    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        font-weight: 400;
        max-width: 480px;
        margin: 0 auto;
        line-height: 1.6;
        position: relative;
        z-index: 1;
    }

    /* ── Glass Cards ────────────────────────────────────────────── */
    .glass-card {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        transition: all 0.3s ease;
    }

    .glass-card:hover {
        border-color: rgba(167, 139, 250, 0.2);
        box-shadow: 0 8px 32px rgba(167, 139, 250, 0.08);
    }

    /* ── Translation Result ─────────────────────────────────────── */
    .translation-card {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 24px;
        padding: 2.5rem 2rem;
        text-align: center;
        margin: 1.5rem 0;
        position: relative;
        overflow: hidden;
        animation: card-appear 0.6s ease-out;
    }

    @keyframes card-appear {
        0% { opacity: 0; transform: translateY(20px) scale(0.98); }
        100% { opacity: 1; transform: translateY(0) scale(1); }
    }

    .translation-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        border-radius: 24px 24px 0 0;
    }

    .result-emoji {
        font-size: 4rem;
        display: inline-block;
        animation: bounce-in 0.8s cubic-bezier(0.68, -0.55, 0.27, 1.55);
    }

    @keyframes bounce-in {
        0% { transform: scale(0); }
        60% { transform: scale(1.15); }
        100% { transform: scale(1); }
    }

    .result-message {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f1f5f9;
        margin: 0.75rem 0;
        line-height: 1.4;
    }

    .result-detail {
        color: #94a3b8;
        font-size: 0.95rem;
        line-height: 1.5;
        max-width: 500px;
        margin: 0 auto;
    }

    /* ── Confidence Meter ───────────────────────────────────────── */
    .confidence-container {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin: 1.5rem 0;
        padding: 1rem 1.5rem;
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }

    .confidence-label {
        font-size: 0.85rem;
        color: #94a3b8;
        font-weight: 500;
        min-width: 90px;
    }

    .confidence-bar-bg {
        flex: 1;
        background: rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        height: 14px;
        overflow: hidden;
    }

    .confidence-bar-fill {
        height: 100%;
        border-radius: 12px;
        transition: width 1s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
    }

    .confidence-bar-fill::after {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.15) 50%, transparent 100%);
        animation: shimmer 2s ease-in-out infinite;
    }

    @keyframes shimmer {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(100%); }
    }

    .confidence-value {
        font-size: 1.1rem;
        font-weight: 700;
        min-width: 55px;
        text-align: right;
    }

    /* ── Probability Bars ───────────────────────────────────────── */
    .prob-row {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin: 0.6rem 0;
        padding: 0.5rem 0;
    }

    .prob-label {
        font-size: 0.85rem;
        color: #cbd5e1;
        min-width: 120px;
        font-weight: 500;
    }

    .prob-bar-bg {
        flex: 1;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        height: 10px;
        overflow: hidden;
    }

    .prob-bar-fill {
        height: 100%;
        border-radius: 8px;
        transition: width 1s ease;
    }

    .prob-value {
        font-size: 0.85rem;
        font-weight: 600;
        min-width: 48px;
        text-align: right;
        color: #cbd5e1;
    }

    /* ── Divider ────────────────────────────────────────────────── */
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(167,139,250,0.3), transparent);
        margin: 2rem 0;
        border: none;
    }

    /* ── How It Works Section ───────────────────────────────────── */
    .step-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 1.25rem;
        text-align: center;
        transition: all 0.3s ease;
    }

    .step-card:hover {
        background: rgba(255, 255, 255, 0.06);
        transform: translateY(-2px);
    }

    .step-number {
        font-size: 0.75rem;
        font-weight: 700;
        color: #a78bfa;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }

    .step-emoji { font-size: 2rem; margin: 0.5rem 0; }

    .step-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #e2e8f0;
        margin: 0.25rem 0;
    }

    .step-desc {
        font-size: 0.8rem;
        color: #94a3b8;
        line-height: 1.4;
    }

    /* ── Auth Pages ─────────────────────────────────────────────── */
    .auth-container {
        max-width: 400px;
        margin: 2rem auto;
        padding: 2.5rem 2rem;
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 24px;
        text-align: center;
    }

    .auth-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 0.5rem;
    }

    .auth-subtitle {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
    }

    .user-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.4rem 1rem;
        background: rgba(167, 139, 250, 0.15);
        border: 1px solid rgba(167, 139, 250, 0.3);
        border-radius: 20px;
        font-size: 0.85rem;
        color: #a78bfa;
        font-weight: 500;
    }

    .guest-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.4rem 1rem;
        background: rgba(245, 158, 11, 0.15);
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-radius: 20px;
        font-size: 0.85rem;
        color: #f59e0b;
        font-weight: 500;
    }

    /* ── History Table ──────────────────────────────────────────── */
    .history-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 1rem 1.25rem;
        margin: 0.5rem 0;
        display: flex;
        align-items: center;
        gap: 1rem;
        transition: all 0.2s ease;
    }

    .history-card:hover {
        background: rgba(255, 255, 255, 0.06);
    }

    .history-emoji { font-size: 1.5rem; }

    .history-info { flex: 1; }

    .history-label {
        font-size: 0.95rem;
        font-weight: 600;
        color: #e2e8f0;
    }

    .history-meta {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 2px;
    }

    .history-conf {
        font-size: 0.85rem;
        font-weight: 600;
        min-width: 50px;
        text-align: right;
    }

    /* ── Footer ─────────────────────────────────────────────────── */
    .app-footer {
        text-align: center;
        padding: 2rem 0 1rem;
        color: #475569;
        font-size: 0.8rem;
        line-height: 1.6;
    }

    .app-footer a {
        color: #a78bfa;
        text-decoration: none;
    }

    .app-footer a:hover {
        text-decoration: underline;
    }

    /* ── Upload Area ────────────────────────────────────────────── */
    [data-testid="stFileUploader"] { border-radius: 16px; }
    [data-testid="stFileUploader"] > div { border-radius: 16px; }

    /* ── Expander Styling ───────────────────────────────────────── */
    .streamlit-expanderHeader {
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
</style>
"""


# ══════════════════════════════════════════════════════════════════════════════
# SUPABASE CONNECTION
# ══════════════════════════════════════════════════════════════════════════════

def get_supabase_connection():
    """
    Try to connect to Supabase. Returns the connection object or None.
    Gracefully handles missing credentials (app works without Supabase).
    """
    try:
        from st_supabase_connection import SupabaseConnection
        conn = st.connection("supabase", type=SupabaseConnection)
        return conn
    except Exception:
        return None


def is_supabase_configured():
    """Check if Supabase credentials are present in secrets."""
    try:
        url = st.secrets.get("connections", {}).get("supabase", {}).get("SUPABASE_URL", "")
        return url and "your-project-id" not in url
    except Exception:
        return False


# ══════════════════════════════════════════════════════════════════════════════
# AUTHENTICATION
# ══════════════════════════════════════════════════════════════════════════════

def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        "authenticated": False,
        "user": None,
        "access_token": None,
        "refresh_token": None,
        "guest_mode": False,
        "guest_translations": 0,
        "auth_page": "login",       # "login" or "signup"
        "current_page": "translate", # "translate" or "history"
        "auth_error": None,
        "auth_success": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def handle_login(conn, email, password):
    """Attempt to log in with email/password via Supabase Auth."""
    try:
        result = conn.auth.sign_in_with_password({"email": email, "password": password})
        st.session_state.authenticated = True
        st.session_state.user = result.user
        st.session_state.access_token = result.session.access_token
        st.session_state.refresh_token = result.session.refresh_token
        st.session_state.guest_mode = False
        st.session_state.auth_error = None
        st.session_state.auth_success = "Welcome back!"
        st.rerun()
    except Exception as e:
        error_msg = str(e)
        if "Invalid login credentials" in error_msg:
            st.session_state.auth_error = "Invalid email or password. Please try again."
        elif "Email not confirmed" in error_msg:
            st.session_state.auth_error = "Please check your email and confirm your account first."
        else:
            st.session_state.auth_error = f"Login failed: {error_msg}"


def handle_signup(conn, email, password):
    """Attempt to sign up with email/password via Supabase Auth."""
    try:
        result = conn.auth.sign_up({"email": email, "password": password})
        if result.user and result.user.identities:
            st.session_state.auth_success = (
                "Account created! Check your email for a confirmation link, "
                "then come back and log in."
            )
            st.session_state.auth_page = "login"
        else:
            st.session_state.auth_error = (
                "This email is already registered. Try logging in instead."
            )
        st.session_state.auth_error = None
    except Exception as e:
        error_msg = str(e)
        if "already registered" in error_msg.lower():
            st.session_state.auth_error = "This email is already registered. Try logging in."
        elif "password" in error_msg.lower():
            st.session_state.auth_error = "Password must be at least 6 characters."
        else:
            st.session_state.auth_error = f"Signup failed: {error_msg}"


def handle_logout():
    """Clear session and log out."""
    st.session_state.authenticated = False
    st.session_state.user = None
    st.session_state.access_token = None
    st.session_state.refresh_token = None
    st.session_state.guest_mode = False
    st.session_state.guest_translations = 0
    st.session_state.current_page = "translate"
    st.session_state.auth_error = None
    st.session_state.auth_success = None
    st.rerun()


def render_auth_page(conn):
    """Render the login/signup page."""
    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-emoji">🐱</div>
            <div class="hero-title">Cat Translator</div>
            <p class="hero-subtitle">
                Sign in to save your translations, build a history, and
                store your cat's audio clips in the cloud.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # Show success/error messages
    if st.session_state.auth_success:
        st.success(st.session_state.auth_success)
        st.session_state.auth_success = None
    if st.session_state.auth_error:
        st.error(st.session_state.auth_error)
        st.session_state.auth_error = None

    # Toggle login / signup
    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "🔑 Log In",
            use_container_width=True,
            type="primary" if st.session_state.auth_page == "login" else "secondary",
        ):
            st.session_state.auth_page = "login"
            st.rerun()
    with col2:
        if st.button(
            "✨ Sign Up",
            use_container_width=True,
            type="primary" if st.session_state.auth_page == "signup" else "secondary",
        ):
            st.session_state.auth_page = "signup"
            st.rerun()

    st.markdown("")

    if st.session_state.auth_page == "login":
        with st.form("login_form", clear_on_submit=False):
            st.markdown("##### Log in to your account")
            email = st.text_input("Email", placeholder="you@example.com", key="login_email")
            password = st.text_input("Password", type="password", placeholder="Your password", key="login_password")
            submitted = st.form_submit_button("Log In", use_container_width=True, type="primary")
            if submitted and email and password:
                handle_login(conn, email, password)
    else:
        with st.form("signup_form", clear_on_submit=False):
            st.markdown("##### Create a free account")
            email = st.text_input("Email", placeholder="you@example.com", key="signup_email")
            password = st.text_input("Password", type="password", placeholder="Min 6 characters", key="signup_password")
            password2 = st.text_input("Confirm password", type="password", placeholder="Repeat password", key="signup_password2")
            submitted = st.form_submit_button("Create Account", use_container_width=True, type="primary")
            if submitted:
                if not email or not password:
                    st.session_state.auth_error = "Please fill in all fields."
                elif password != password2:
                    st.session_state.auth_error = "Passwords don't match."
                elif len(password) < 6:
                    st.session_state.auth_error = "Password must be at least 6 characters."
                else:
                    handle_signup(conn, email, password)
                st.rerun()

    # Guest mode button
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align:center; color:#64748b; font-size:0.85rem;'>"
        "Just want to try it out?</p>",
        unsafe_allow_html=True,
    )
    if st.button("🐾 Continue as Guest", use_container_width=True):
        st.session_state.guest_mode = True
        st.session_state.guest_translations = 0
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# DATABASE — Save / Load Translations
# ══════════════════════════════════════════════════════════════════════════════

def save_translation(conn, user_id, result, audio_filename=None, storage_path=None):
    """Save a translation result to the Supabase database."""
    try:
        probs_dict = {
            LABEL_NAMES[i]: float(result["probs"][i])
            for i in range(len(LABEL_NAMES))
        }
        data = {
            "user_id": user_id,
            "predicted_class": str(result["class_id"]),
            "predicted_label": result["label"],
            "confidence": result["confidence"],
            "probabilities": json.dumps(probs_dict),
            "message": result["message"],
            "audio_filename": audio_filename,
            "audio_storage_path": storage_path,
        }
        conn.table("translations").insert(data).execute()
        return True
    except Exception:
        return False


def load_history(conn, user_id, limit=20):
    """Load the user's translation history from Supabase."""
    try:
        result = (
            conn.table("translations")
            .select("*")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return result.data if result.data else []
    except Exception:
        return []


# ══════════════════════════════════════════════════════════════════════════════
# STORAGE — Upload / Download Audio
# ══════════════════════════════════════════════════════════════════════════════

def upload_audio_to_storage(conn, user_id, file_bytes, filename):
    """Upload audio bytes to Supabase Storage. Returns the storage path."""
    try:
        unique_name = f"{uuid.uuid4().hex[:8]}_{filename}"
        path = f"{user_id}/{unique_name}"
        conn.storage.from_("cat-audio").upload(
            path=path,
            file=file_bytes,
            file_options={"content-type": "audio/wav"},
        )
        return path
    except Exception:
        return None


def get_audio_url(conn, storage_path, expires_in=3600):
    """Get a signed URL for a stored audio file."""
    try:
        result = conn.storage.from_("cat-audio").create_signed_url(
            storage_path, expires_in
        )
        return result.get("signedURL") or result.get("signedUrl")
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# ML INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def translate(model, audio_path, device="cpu"):
    """
    Run inference on a single audio file and return translation info.

    Returns
    -------
    dict with keys: class_id, label, emoji, message, detail, confidence, probs,
                    color, gradient
    """
    audio = load_fixed_length(audio_path)
    spec = to_melspectrogram(audio)

    # (n_mels, time) → (1, 1, n_mels, time) — batch + channel dims
    spec_t = torch.FloatTensor(spec).unsqueeze(0).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(spec_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class])

    t = TRANSLATIONS[pred_class]
    message = t["message"]
    if confidence < 0.5:
        message += " (but I'm not very sure about this one)"

    return {
        "class_id": pred_class,
        "label": LABEL_NAMES[pred_class],
        "emoji": t["emoji"],
        "message": message,
        "detail": t["detail"],
        "confidence": confidence,
        "probs": probs,
        "color": t["color"],
        "gradient": t["gradient"],
    }


def validate_audio_file(uploaded_file):
    """Validate an uploaded audio file. Returns (is_valid, error_message)."""
    if uploaded_file is None:
        return False, None
    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        return False, f"File too large ({file_size_mb:.1f} MB). Maximum is {MAX_FILE_SIZE_MB} MB."
    name = uploaded_file.name.lower()
    if not name.endswith(".wav"):
        return False, "Please upload a .wav file."
    return True, None


# ══════════════════════════════════════════════════════════════════════════════
# UI COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════

def render_hero():
    """Render the hero/header section."""
    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-emoji">🐱</div>
            <div class="hero-title">Cat Translator</div>
            <p class="hero-subtitle">
                Upload a cat meow and discover what your feline friend might be saying.
                Powered by a CNN trained on 440 real cat vocalizations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_confidence_bar(confidence, color):
    """Render an animated confidence bar."""
    pct = confidence * 100
    st.markdown(
        f"""
        <div class="confidence-container">
            <span class="confidence-label">Confidence</span>
            <div class="confidence-bar-bg">
                <div class="confidence-bar-fill" style="
                    width: {pct}%;
                    background: linear-gradient(90deg, {color}, {color}88);
                "></div>
            </div>
            <span class="confidence-value" style="color: {color};">{pct:.0f}%</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_bars(probs):
    """Render probability breakdown for all classes."""
    html = ""
    for i, name in enumerate(LABEL_NAMES):
        t = TRANSLATIONS[i]
        pct = probs[i] * 100
        html += f"""
        <div class="prob-row">
            <span class="prob-label">{t['emoji']} {name}</span>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="
                    width: {pct}%;
                    background: {t['color']};
                "></div>
            </div>
            <span class="prob-value">{pct:.1f}%</span>
        </div>
        """
    st.markdown(html, unsafe_allow_html=True)


def render_translation_result(result):
    """Render the main translation result card."""
    color = result["color"]
    st.markdown(
        f"""
        <div class="translation-card" style="border-color: {color}22;">
            <div style="
                position: absolute; top: 0; left: 0; right: 0; height: 3px;
                background: linear-gradient(90deg, transparent, {color}, transparent);
                border-radius: 24px 24px 0 0;
            "></div>
            <div class="result-emoji">{result['emoji']}</div>
            <div class="result-message">{result['message']}</div>
            <p class="result-detail">{result['detail']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_confidence_bar(result["confidence"], color)
    with st.expander("📊 Detailed class probabilities"):
        render_probability_bars(result["probs"])


def render_how_it_works():
    """Render the 'How it works' section."""
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    with st.expander("🔬 How it works"):
        cols = st.columns(4)
        steps = [
            ("Step 1", "🎤", "Audio Input", "Upload a short .wav recording of your cat meowing"),
            ("Step 2", "📊", "Spectrogram", "Audio is converted to a mel-spectrogram image"),
            ("Step 3", "🧠", "CNN Analysis", "A 3-layer CNN classifies the spectrogram pattern"),
            ("Step 4", "💬", "Translation", "The predicted context is mapped to a human sentence"),
        ]
        for col, (num, emoji, title, desc) in zip(cols, steps):
            with col:
                st.markdown(
                    f"""
                    <div class="step-card">
                        <div class="step-number">{num}</div>
                        <div class="step-emoji">{emoji}</div>
                        <div class="step-title">{title}</div>
                        <div class="step-desc">{desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.markdown("")
        st.caption(
            "Trained on the [CatMeows dataset](https://zenodo.org/record/4008297) "
            "(Ntalampiras et al., 2019) — 440 clips from 21 cats across 3 contexts: "
            "Food, Isolation, and Brushing."
        )


def render_history_page(conn, user_id):
    """Render the translation history page."""
    st.markdown("#### 📜 Translation History")
    st.caption("Your past translations are saved here.")
    st.markdown("")

    history = load_history(conn, user_id)

    if not history:
        st.markdown(
            """
            <div class="glass-card" style="text-align:center; padding:3rem;">
                <div style="font-size:3rem; margin-bottom:1rem;">📭</div>
                <p style="color:#94a3b8; font-size:1rem;">
                    No translations yet. Go translate some meows!
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(f"**{len(history)}** translation{'s' if len(history) != 1 else ''} found")
    st.markdown("")

    for item in history:
        label = item.get("predicted_label", "Unknown")
        conf = item.get("confidence", 0)
        created = item.get("created_at", "")
        message = item.get("message", "")

        # Find the matching translation info
        emoji = "🐱"
        color = "#94a3b8"
        for t in TRANSLATIONS.values():
            if t["label"] == label:
                emoji = t["emoji"]
                color = t["color"]
                break

        # Format timestamp
        try:
            dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
            time_str = dt.strftime("%b %d, %Y at %I:%M %p")
        except Exception:
            time_str = created[:19] if created else "Unknown time"

        conf_pct = conf * 100
        st.markdown(
            f"""
            <div class="history-card">
                <div class="history-emoji">{emoji}</div>
                <div class="history-info">
                    <div class="history-label">{label}</div>
                    <div class="history-meta">{time_str} &middot; {message[:60]}{'...' if len(message) > 60 else ''}</div>
                </div>
                <div class="history-conf" style="color:{color};">{conf_pct:.0f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar(conn, supabase_available):
    """Render the sidebar with user info, navigation, and logout."""
    with st.sidebar:
        # User info
        if st.session_state.authenticated and st.session_state.user:
            email = st.session_state.user.email or "User"
            st.markdown(
                f'<div class="user-badge">👤 {email}</div>',
                unsafe_allow_html=True,
            )
        elif st.session_state.guest_mode:
            remaining = max(0, GUEST_TRANSLATION_LIMIT - st.session_state.guest_translations)
            st.markdown(
                f'<div class="guest-badge">👻 Guest ({remaining} left)</div>',
                unsafe_allow_html=True,
            )
        st.markdown("")

        # Navigation
        st.markdown("##### Navigate")
        if st.button("🐱 Translate", use_container_width=True,
                     type="primary" if st.session_state.current_page == "translate" else "secondary"):
            st.session_state.current_page = "translate"
            st.rerun()

        if st.session_state.authenticated and supabase_available:
            if st.button("📜 My History", use_container_width=True,
                         type="primary" if st.session_state.current_page == "history" else "secondary"):
                st.session_state.current_page = "history"
                st.rerun()

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # Logout / Sign in
        if st.session_state.authenticated:
            if st.button("🚪 Log Out", use_container_width=True):
                handle_logout()
        elif st.session_state.guest_mode:
            if st.button("🔑 Sign In", use_container_width=True):
                st.session_state.guest_mode = False
                st.rerun()

        st.markdown("")
        st.caption("Built with Supabase + Streamlit")


def render_footer():
    """Render the app footer."""
    st.markdown(
        """
        <div class="app-footer">
            Built with the
            <a href="https://zenodo.org/record/4008297" target="_blank">CatMeows</a>
            dataset (Ntalampiras et al., 2019)
            <br>
            This is a learning project — not a substitute for understanding
            your cat's body language! 🐾
        </div>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="Cat Translator — Decode Your Cat's Meows",
        page_icon="🐱",
        layout="centered",
        initial_sidebar_state="auto",
        menu_items={
            "About": "🐱 Cat Vocalization Translator — A CNN-based audio classifier "
                     "that maps cat meows to human-readable context labels."
        },
    )

    # Inject custom CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Initialize session state
    init_session_state()

    # Try Supabase connection
    supabase_available = is_supabase_configured()
    conn = get_supabase_connection() if supabase_available else None

    # ── Auth Gate ─────────────────────────────────────────────────────────
    # If Supabase is configured, require auth or guest mode
    if supabase_available and conn:
        if not st.session_state.authenticated and not st.session_state.guest_mode:
            render_auth_page(conn)
            render_footer()
            return
        # Show sidebar for logged-in users or guests
        render_sidebar(conn, supabase_available)
    else:
        # No Supabase — run in standalone mode (no auth needed)
        st.session_state.guest_mode = True

    # ── Check guest translation limit ─────────────────────────────────────
    if (
        st.session_state.guest_mode
        and not st.session_state.authenticated
        and supabase_available
        and st.session_state.guest_translations >= GUEST_TRANSLATION_LIMIT
    ):
        render_hero()
        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="glass-card" style="text-align:center; padding:2.5rem;">
                <div style="font-size:3rem; margin-bottom:1rem;">🔒</div>
                <p style="color:#f1f5f9; font-size:1.1rem; font-weight:600;">
                    You've used your 3 free guest translations
                </p>
                <p style="color:#94a3b8; font-size:0.9rem; margin-top:0.5rem;">
                    Create a free account to get unlimited translations
                    and save your history!
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("")
        if st.button("✨ Create Free Account", use_container_width=True, type="primary"):
            st.session_state.guest_mode = False
            st.session_state.auth_page = "signup"
            st.rerun()
        render_footer()
        return

    # ── Route to correct page ─────────────────────────────────────────────
    if st.session_state.current_page == "history" and st.session_state.authenticated and conn:
        render_hero()
        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
        render_history_page(conn, str(st.session_state.user.id))
        render_footer()
        return

    # ── Main Translation Page ─────────────────────────────────────────────
    render_hero()
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # ── Load Model ────────────────────────────────────────────────────────
    model_path = os.path.join(
        os.path.dirname(__file__), "..", "models", "best_model.pth"
    )
    model_path = os.path.abspath(model_path)

    if not os.path.exists(model_path):
        st.error(
            "❌ **Model not found.**\n\n"
            "The trained model file is missing. If you're running locally, "
            "train the model first:\n\n"
            "```bash\npython src/train.py\n```"
        )
        return

    @st.cache_resource
    def load_model():
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        model = build_model(num_classes=checkpoint["num_classes"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model

    try:
        model = load_model()
    except Exception as e:
        st.error(
            f"❌ **Failed to load model.**\n\n"
            f"The model file may be corrupted. Error: `{e}`\n\n"
            f"Try re-training: `python src/train.py`"
        )
        return

    # ── Sample Audio Section ──────────────────────────────────────────────
    st.markdown("#### 🎧 Try a sample")
    st.caption("Click a sample below to see the translator in action — no upload needed.")

    sample_cols = st.columns(len(SAMPLE_FILES))
    sample_clicked = None

    for col, (label, filename) in zip(sample_cols, SAMPLE_FILES.items()):
        with col:
            if st.button(label, use_container_width=True, key=f"sample_{filename}"):
                sample_path = os.path.join(SAMPLES_DIR, filename)
                if os.path.exists(sample_path):
                    sample_clicked = sample_path
                else:
                    st.warning(f"Sample file not found: {filename}")

    if sample_clicked:
        st.audio(sample_clicked, format="audio/wav")
        with st.spinner("🧠 Analyzing meow..."):
            result = translate(model, sample_clicked)
        render_translation_result(result)

        # Save to DB if authenticated
        if st.session_state.authenticated and conn:
            save_translation(
                conn, str(st.session_state.user.id), result,
                audio_filename=os.path.basename(sample_clicked),
            )
            st.caption("✅ Saved to your history")

        # Count guest translations
        if st.session_state.guest_mode and not st.session_state.authenticated:
            st.session_state.guest_translations += 1

    # ── Upload Section ────────────────────────────────────────────────────
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### 📤 Upload your own")

    uploaded = st.file_uploader(
        "Upload a cat meow",
        type=["wav"],
        help="Short mono .wav file, ideally 1–3 seconds. Max 10 MB.",
        label_visibility="collapsed",
    )

    if uploaded is not None:
        is_valid, error_msg = validate_audio_file(uploaded)
        if not is_valid:
            st.error(f"⚠️ {error_msg}")
        else:
            # Read file bytes for storage upload
            file_bytes = uploaded.read()
            uploaded.seek(0)

            # Save to temp file for librosa
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            try:
                # Audio playback
                st.audio(uploaded, format="audio/wav")

                # Inference
                with st.spinner("🧠 Analyzing meow..."):
                    result = translate(model, tmp_path)

                render_translation_result(result)

                # Save to Supabase (DB + Storage) if authenticated
                if st.session_state.authenticated and conn:
                    storage_path = upload_audio_to_storage(
                        conn, str(st.session_state.user.id),
                        file_bytes, uploaded.name,
                    )
                    save_translation(
                        conn, str(st.session_state.user.id), result,
                        audio_filename=uploaded.name,
                        storage_path=storage_path,
                    )
                    st.caption("✅ Saved to your history & cloud storage")

                # Count guest translations
                if st.session_state.guest_mode and not st.session_state.authenticated:
                    st.session_state.guest_translations += 1

            except Exception as e:
                st.error(
                    f"❌ **Could not process this audio file.**\n\n"
                    f"Make sure it's a valid .wav recording of a cat meowing.\n\n"
                    f"Error: `{e}`"
                )
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

    # ── How It Works ──────────────────────────────────────────────────────
    render_how_it_works()

    # ── Footer ────────────────────────────────────────────────────────────
    render_footer()


if __name__ == "__main__":
    main()
