"""YOGAALIGN design system, high-contrast theme CSS, and Markdown-safe HTML helpers."""

from __future__ import annotations

import textwrap

import streamlit as st

PALETTE = {
    "background": "#F5EFE4",
    "sage": "#8FAF96",
    "forest": "#263D35",
    "gold": "#C9A66B",
    "white": "#FFFFFF",
    "main_text": "#26332C",
    "secondary_text": "#58665E",
    "border": "#E3DDD1",
    "correct": "#4E9F68",
    "minor": "#D99B38",
    "significant": "#C94A4A",
    "unable": "#8D9690",
    "target": "#3B82C4",
}

LOTUS_SVG = (
    '<svg width="34" height="34" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M32 10C26 20 26 32 32 42C38 32 38 20 32 10Z" fill="#8FAF96" fill-opacity="0.92"/>'
    '<path d="M32 42C22 36 15 27 16 17C23 20 29 29 32 42Z" fill="#8FAF96" fill-opacity="0.65"/>'
    '<path d="M32 42C42 36 49 27 48 17C41 20 35 29 32 42Z" fill="#8FAF96" fill-opacity="0.65"/>'
    '<path d="M32 42C19 42 10 36 8 27C16 28 24 33 32 42Z" fill="#C9A66B" fill-opacity="0.78"/>'
    '<path d="M32 42C45 42 54 36 56 27C48 28 40 33 32 42Z" fill="#C9A66B" fill-opacity="0.78"/>'
    '<path d="M14 48C22 45 42 45 50 48" stroke="#263D35" stroke-width="2.2" stroke-linecap="round"/>'
    "</svg>"
)

BOTANICAL_DIVIDER_SVG = (
    '<svg width="100%" height="24" viewBox="0 0 600 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<line x1="0" y1="12" x2="262" y2="12" stroke="#DED6C6" stroke-width="1"/>'
    '<path d="M300 3C296 9 296 15 300 21C304 15 304 9 300 3Z" fill="#8FAF96"/>'
    '<path d="M286 12C290 8 294 9 297 12C294 15 290 16 286 12Z" fill="#C9A66B"/>'
    '<path d="M314 12C310 8 306 9 303 12C306 15 310 16 314 12Z" fill="#C9A66B"/>'
    '<line x1="338" y1="12" x2="600" y2="12" stroke="#DED6C6" stroke-width="1"/>'
    "</svg>"
)


def clean_html(raw_html: str) -> str:
    """Strip leading indentation so Markdown never misparses HTML as a code block."""
    dedented = textwrap.dedent(raw_html)
    return "\n".join(line.lstrip() for line in dedented.splitlines() if line.strip())


def render_html(raw_html: str) -> None:
    """Safely render clean HTML inside Streamlit without code-block escaping."""
    st.markdown(clean_html(raw_html), unsafe_allow_html=True)


def inject_custom_css() -> None:
    """Inject YOGAALIGN theme CSS ensuring crisp light-surface contrast and no black header strip."""
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --bg-ivory: #F5EFE4;
        --sage: #8FAF96;
        --forest: #263D35;
        --gold: #C9A66B;
        --card-white: #FFFFFF;
        --text-main: #26332C;
        --text-secondary: #58665E;
        --border: #E3DDD1;
    }

    html, body, .stApp, [class*="css"] {
        font-family: 'Inter', 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-main);
    }

    .stApp {
        background-color: var(--bg-ivory) !important;
        color: var(--text-main) !important;
    }

    /* Eliminate dark/black Streamlit top header strip & overlap */
    [data-testid="stHeader"] {
        background-color: var(--bg-ivory) !important;
        border-bottom: none !important;
        height: 2.2rem !important;
    }
    [data-testid="stDecoration"] {
        display: none !important;
    }
    [data-testid="stToolbar"] {
        right: 0.75rem !important;
        top: 0.25rem !important;
    }
    [data-testid="stSidebarCollapsedControl"], section[data-testid="stSidebar"] {
        display: none !important;
    }

    .block-container {
        padding-top: 2.2rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1560px !important;
    }

    /* Larger WebRTC / Video frames & clean layout */
    iframe[title*="streamlit_webrtc"] {
        width: 100% !important;
        min-height: 490px !important;
        border-radius: 16px !important;
    }
    [data-testid="stCheckbox"] {
        margin-top: 0.35rem !important;
        margin-bottom: 0.35rem !important;
    }

    /* Explicit readable text on ivory/white surfaces (fixes dark-mode white-text leaks) */
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
    .stText, [data-testid="stText"], [data-testid="stCaptionContainer"],
    label, .stSelectbox label, .stCheckbox label {
        color: var(--text-main) !important;
    }

    [data-testid="stCaptionContainer"] p {
        color: var(--text-secondary) !important;
        font-size: 0.88rem !important;
    }

    h1, .stMarkdown h1 {
        font-size: 2.15rem !important;
        line-height: 1.18 !important;
        font-weight: 700 !important;
        color: var(--forest) !important;
        letter-spacing: -0.02em;
    }

    h2, .stMarkdown h2 {
        font-size: 1.58rem !important;
        line-height: 1.25 !important;
        font-weight: 700 !important;
        color: var(--forest) !important;
    }

    h3, h4, .stMarkdown h3, .stMarkdown h4 {
        font-size: 1.15rem !important;
        line-height: 1.3 !important;
        font-weight: 600 !important;
        color: var(--forest) !important;
    }

    /* Selectbox & input light surface clarity */
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {
        background-color: #FFFFFF !important;
        color: #26332C !important;
        border-color: #D8D1C3 !important;
        border-radius: 10px !important;
    }

    [data-testid="stMetric"] {
        background: var(--card-white);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(38, 61, 53, 0.04);
    }
    [data-testid="stMetricLabel"] p {
        color: var(--text-secondary) !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: var(--forest) !important;
        font-weight: 700 !important;
    }

    /* Single clean top header bar */
    .ya-topbar {
        background: var(--card-white);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 0.85rem 1.2rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 4px 16px rgba(38, 61, 53, 0.05);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
    }

    .ya-nav-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }

    .ya-nav-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--forest);
        letter-spacing: -0.02em;
        line-height: 1.1;
    }

    .ya-nav-sub {
        font-size: 0.84rem;
        color: var(--text-secondary);
        font-weight: 500;
        margin-top: 2px;
    }

    /* Buttons */
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding: 0.48rem 0.9rem !important;
        border: 1px solid #D8D1C3 !important;
        background-color: #FFFFFF !important;
        color: #263D35 !important;
        transition: all 0.16s ease !important;
        white-space: nowrap !important;
    }

    div.stButton > button:hover, div.stDownloadButton > button:hover {
        background-color: #EDF3EE !important;
        border-color: #8FAF96 !important;
        color: #263D35 !important;
    }

    div.stButton > button[kind="primary"] {
        background-color: #8FAF96 !important;
        border-color: #7A9E82 !important;
        color: #263D35 !important;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #7EA386 !important;
        border-color: #6B8F73 !important;
        color: #1D302A !important;
    }

    /* Cards */
    .ya-card {
        background: var(--card-white);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.2rem 1.3rem;
        box-shadow: 0 3px 12px rgba(38, 61, 53, 0.04);
        margin-bottom: 1rem;
        color: var(--text-main);
    }

    .ya-hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #FAF6EE 100%);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1.85rem 2rem;
        box-shadow: 0 6px 24px rgba(38, 61, 53, 0.06);
        margin-bottom: 1rem;
        color: var(--text-main);
    }

    .ya-hero-h1 {
        font-size: 2.1rem;
        font-weight: 700;
        color: var(--forest);
        line-height: 1.15;
        margin: 0.3rem 0 0.55rem 0;
        letter-spacing: -0.02em;
    }

    .ya-hero-tagline {
        font-size: 1.12rem;
        font-weight: 600;
        color: #4A6B56;
        margin-bottom: 0.7rem;
    }

    .ya-body {
        font-size: 0.96rem;
        line-height: 1.6;
        color: var(--text-main);
    }

    .ya-muted {
        font-size: 0.86rem;
        line-height: 1.5;
        color: var(--text-secondary);
    }

    .ya-badge {
        display: inline-block;
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        line-height: 1.2;
    }

    .badge-correct { background: #E4F3E8; color: #225E36; border: 1px solid #B7DFC2; }
    .badge-minor { background: #FDF3DF; color: #82540F; border: 1px solid #F1D399; }
    .badge-significant { background: #FCE8E8; color: #8E2828; border: 1px solid #EEBABA; }
    .badge-unable { background: #ECEFED; color: #4E5852; border: 1px solid #CED4D0; }
    .badge-target { background: #E7F1FB; color: #22568A; border: 1px solid #BDD7F2; }
    .badge-provisional { background: #F7EFE2; color: #7C531E; border: 1px solid #E8CFA8; }

    .ya-step-card {
        background: var(--card-white);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.2rem;
        min-height: 145px;
        box-shadow: 0 2px 10px rgba(38, 61, 53, 0.04);
    }

    .ya-step-num {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--gold);
        margin-bottom: 0.3rem;
    }

    .ya-joint-row {
        background: var(--card-white);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 0.8rem 0.95rem;
        margin-bottom: 0.6rem;
        color: var(--text-main);
    }

    /* Dark Forest Coach Box — explicit light ivory text inside dark container */
    .ya-coach-box {
        background: #263D35;
        color: #F5EFE4;
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.9rem;
    }
    .ya-coach-box * {
        color: #F5EFE4 !important;
    }

    /* AI Coach Chat Bubbles & Input — explicit contrast */
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E3DDD1 !important;
        border-radius: 16px !important;
        padding: 0.9rem 1.1rem !important;
        margin-bottom: 0.65rem !important;
        box-shadow: 0 2px 8px rgba(38, 61, 53, 0.04);
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] strong,
    [data-testid="stChatMessage"] h1,
    [data-testid="stChatMessage"] h2,
    [data-testid="stChatMessage"] h3,
    [data-testid="stChatMessage"] h4 {
        color: #26332C !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background-color: #DCE9DF !important;
        border-color: #B4CEBA !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) span {
        color: #263D35 !important;
    }

    /* Dark input bar with crisp white text & light grey placeholder */
    [data-testid="stChatInput"] > div {
        background-color: #263D35 !important;
        border: 1px solid #355449 !important;
        border-radius: 14px !important;
    }
    [data-testid="stChatInput"] textarea {
        color: #FFFFFF !important;
        background-color: transparent !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #C9D6CE !important;
        opacity: 1 !important;
    }
    [data-testid="stChatInput"] button {
        color: #F5EFE4 !important;
    }

    .ya-disclaimer {
        background: #FAF6ED;
        border: 1px solid #E5DCCB;
        border-radius: 12px;
        padding: 0.8rem 1.05rem;
        font-size: 0.85rem;
        color: #4D5951;
        margin-top: 1rem;
    }

    @media (max-width: 900px) {
        .ya-hero-h1 { font-size: 1.75rem; }
    }
    </style>
    """
    render_html(css)


def status_badge_html(status_label: str) -> str:
    """Return a high-contrast pill badge matching alignment status."""
    low = status_label.lower()
    if "correct" in low or "active" in low or "ready" in low:
        cls = "badge-correct"
    elif "slight" in low or "minor" in low or "visible" in low or "confidence" in low:
        cls = "badge-minor"
    elif "significant" in low or "error" in low or "disconnected" in low:
        cls = "badge-significant"
    elif "provisional" in low or "pending" in low or "waiting" in low or "paused" in low:
        cls = "badge-provisional"
    elif "target" in low or "connecting" in low or "reviewed" in low or "validated" in low:
        cls = "badge-target"
    else:
        cls = "badge-unable"
    return f'<span class="ya-badge {cls}">{status_label}</span>'
