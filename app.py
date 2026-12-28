import hashlib
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
import requests
import streamlit as st

from audio_ambience import render_lofi_and_keyboard_audio
from google_drive_service import DriveStateStore, GoogleDriveService
from medical_library import render_medical_library_page
from medical_rag import NeonMedicalRag, NeonMedicalRetriever
from rag_pipeline import MATERI_17_BAGIAN, RagOscePipeline
from token_monitor import TokenMonitor

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

def _get_secret(key: str, default: str = "") -> str:
    val = (os.getenv(key) or "").strip()
    if val:
        return val
    try:
        val = str(st.secrets.get(key, "") or "").strip()
        if val:
            return val
        neon_section = st.secrets.get("neon", {})
        if hasattr(neon_section, "get"):
            val = str(neon_section.get(key, "") or "").strip()
            if val:
                return val
    except Exception:
        pass
    return default

API_KEY = _get_secret("GEMINI_API_KEY")
raw_model = _get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite")
MODEL_NAME = raw_model.removeprefix("models/") or "gemini-3.5-flash-lite"
if "2.5" in MODEL_NAME:
    MODEL_NAME = "gemini-3.5-flash-lite"

MODEL_ACTIVE = MODEL_NAME

GROQ_API_KEY = _get_secret("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = _get_secret("GROQ_MODEL", "llama-3.3-70b-versatile")

GOOGLE_OAUTH_CLIENT_ID = _get_secret("GOOGLE_OAUTH_CLIENT_ID")
GOOGLE_OAUTH_CLIENT_SECRET = _get_secret("GOOGLE_OAUTH_CLIENT_SECRET")
GOOGLE_OAUTH_REDIRECT_URI = _get_secret("GOOGLE_OAUTH_REDIRECT_URI")
DATABASE_URL = _get_secret("DATABASE_URL")

st.set_page_config(page_title="OSCE Simulator | Clinical Learning Workspace", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")

if not API_KEY and not GROQ_API_KEY:
    st.error("GEMINI_API_KEY atau GROQ_API_KEY belum ditemukan di file `.env` atau Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=API_KEY) if API_KEY else None

drive_service = GoogleDriveService(
    client_id=GOOGLE_OAUTH_CLIENT_ID,
    client_secret=GOOGLE_OAUTH_CLIENT_SECRET,
    redirect_uri=GOOGLE_OAUTH_REDIRECT_URI,
    default_folder_name="OSCE Medical Library",
    store=DriveStateStore(fallback_path=BASE_DIR / ".state" / "drive_library_map.json"),
)

COLOR_PRESETS = {
    "Soft Academic": {
        "accent": "#7774C9",
        "hero_start": "#EEEAFE",
        "hero_end": "#E5F2FF",
        "dash_bg_light": "#F7F8FD",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#FCFCFF",
        "sb_active_light": "#F0EEFF",
        "dash_bg_dark": "#111629",
        "dash_surface_dark": "#1B2340",
        "sb_bg_dark": "#151B31",
        "sb_active_dark": "#302D58",
    },
    "Medical Teal": {
        "accent": "#159A98",
        "hero_start": "#17324D",
        "hero_end": "#24516B",
        "dash_bg_light": "#F4F7FA",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#F8FBFD",
        "sb_active_light": "#E4F4F3",
        "dash_bg_dark": "#101923",
        "dash_surface_dark": "#172431",
        "sb_bg_dark": "#111C26",
        "sb_active_dark": "#1D4145",
    },
    "Clinical Blue": {
        "accent": "#2563EB",
        "hero_start": "#1E3A5F",
        "hero_end": "#1D4ED8",
        "dash_bg_light": "#F3F6FB",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#F6F9FE",
        "sb_active_light": "#DBEAFE",
        "dash_bg_dark": "#0F172A",
        "dash_surface_dark": "#1E293B",
        "sb_bg_dark": "#0B1220",
        "sb_active_dark": "#1E3A8A",
    },
    "Emerald Care": {
        "accent": "#0D9488",
        "hero_start": "#134E4A",
        "hero_end": "#0F766E",
        "dash_bg_light": "#F2F8F6",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#F4FAF8",
        "sb_active_light": "#CCFBF1",
        "dash_bg_dark": "#0E1D1C",
        "dash_surface_dark": "#162B29",
        "sb_bg_dark": "#0B1716",
        "sb_active_dark": "#134E4A",
    },
    "Indigo Pulse": {
        "accent": "#4F46E5",
        "hero_start": "#1E1B4B",
        "hero_end": "#3730A3",
        "dash_bg_light": "#F5F5FC",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#F7F7FD",
        "sb_active_light": "#E0E7FF",
        "dash_bg_dark": "#121326",
        "dash_surface_dark": "#1B1D38",
        "sb_bg_dark": "#0E0F1F",
        "sb_active_dark": "#312E81",
    },
    "Slate Minimal": {
        "accent": "#475569",
        "hero_start": "#1E293B",
        "hero_end": "#334155",
        "dash_bg_light": "#F5F6F8",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#F8F9FA",
        "sb_active_light": "#E2E8F0",
        "dash_bg_dark": "#111317",
        "dash_surface_dark": "#191C22",
        "sb_bg_dark": "#14171C",
        "sb_active_dark": "#27303F",
    },
    "Coral Ward": {
        "accent": "#E11D48",
        "hero_start": "#4C1D24",
        "hero_end": "#9F1239",
        "dash_bg_light": "#FDF5F7",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#FFF7F9",
        "sb_active_light": "#FFE4E6",
        "dash_bg_dark": "#1E1116",
        "dash_surface_dark": "#2C1820",
        "sb_bg_dark": "#170D12",
        "sb_active_dark": "#4C1D24",
    },
    "Sakura Pink": {
        "accent": "#EC4899",
        "hero_start": "#5B1A3B",
        "hero_end": "#BE185D",
        "dash_bg_light": "#FDF4F8",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#FFF6FA",
        "sb_active_light": "#FCE7F3",
        "dash_bg_dark": "#22101A",
        "dash_surface_dark": "#321827",
        "sb_bg_dark": "#1A0C14",
        "sb_active_dark": "#5B1A3B",
    },
    "Rose Blush": {
        "accent": "#F43F5E",
        "hero_start": "#4A1525",
        "hero_end": "#DB2777",
        "dash_bg_light": "#FFF5F7",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#FFF8FA",
        "sb_active_light": "#FFE4EC",
        "dash_bg_dark": "#211017",
        "dash_surface_dark": "#301722",
        "sb_bg_dark": "#180C11",
        "sb_active_dark": "#50192E",
    },
    "Amber Clinic": {
        "accent": "#D97706",
        "hero_start": "#45270C",
        "hero_end": "#92400E",
        "dash_bg_light": "#FCF8F2",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#FEF9F3",
        "sb_active_light": "#FEF3C7",
        "dash_bg_dark": "#1D160E",
        "dash_surface_dark": "#2B2014",
        "sb_bg_dark": "#16110B",
        "sb_active_dark": "#45270C",
    },
    "Nordic Frost": {
        "accent": "#0284C7",
        "hero_start": "#0F2942",
        "hero_end": "#0369A1",
        "dash_bg_light": "#EEF4F8",
        "dash_surface_light": "#FCFDFE",
        "sb_bg_light": "#F4F8FB",
        "sb_active_light": "#E0F2FE",
        "dash_bg_dark": "#0D1821",
        "dash_surface_dark": "#152430",
        "sb_bg_dark": "#0A131A",
        "sb_active_dark": "#0C4A6E",
    },
    "Violet Calm": {
        "accent": "#7C3AED",
        "hero_start": "#2E1065",
        "hero_end": "#6D28D9",
        "dash_bg_light": "#F6F3FF",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#F9F7FF",
        "sb_active_light": "#EDE9FE",
        "dash_bg_dark": "#161026",
        "dash_surface_dark": "#22183A",
        "sb_bg_dark": "#110C1E",
        "sb_active_dark": "#3B1D7A",
    },
    "Olive Clinic": {
        "accent": "#65A30D",
        "hero_start": "#2B3A14",
        "hero_end": "#4D7C0F",
        "dash_bg_light": "#F6F8F2",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#F8FAF5",
        "sb_active_light": "#ECFCCB",
        "dash_bg_dark": "#161B10",
        "dash_surface_dark": "#212918",
        "sb_bg_dark": "#10140B",
        "sb_active_dark": "#34461B",
    },
    "Crimson Pulse": {
        "accent": "#DC2626",
        "hero_start": "#450A0A",
        "hero_end": "#B91C1C",
        "dash_bg_light": "#FEF5F5",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#FFF7F7",
        "sb_active_light": "#FEE2E2",
        "dash_bg_dark": "#1F1010",
        "dash_surface_dark": "#2F1818",
        "sb_bg_dark": "#160B0B",
        "sb_active_dark": "#7F1D1D",
    },
    "Cyan Horizon": {
        "accent": "#0891B2",
        "hero_start": "#083344",
        "hero_end": "#0E7490",
        "dash_bg_light": "#F2FAFC",
        "dash_surface_light": "#FFFFFF",
        "sb_bg_light": "#F5FBFD",
        "sb_active_light": "#CFFAFE",
        "dash_bg_dark": "#0C1C22",
        "dash_surface_dark": "#132932",
        "sb_bg_dark": "#09151A",
        "sb_active_dark": "#164E63",
    },
}

DEFAULT_UI = {
    "ui_theme": "Light",
    "color_preset": "Soft Academic",
    "radius_px": 16,
}

for key, val in [
    ("menu_aktif", "Dashboard"),
    ("tema_osce", ""),
    ("brief_tema", ""),
    ("brief_data", None),
    ("brief_cache", {}),
    ("materi_17_cache", {}),
    ("diskusi_history", []),
    ("non_medis_cache", {}),
    ("non_medis_info", None),
    ("skenario_aktif", None),
    ("chat_history", []),
    ("reminder_logs", []),
    ("last_reminder", None),
    ("fallback_aktif", False),
    ("evaluasi_terakhir", ""),
    ("gdrive_access_token", ""),
    ("gdrive_refresh_token", ""),
    ("gdrive_folder_id", ""),
    ("gdrive_folder_name", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = val

if "token_monitor" not in st.session_state:
    st.session_state["token_monitor"] = TokenMonitor()

monitor: TokenMonitor = st.session_state["token_monitor"]

for key, val in DEFAULT_UI.items():
    if key not in st.session_state:
        st.session_state[key] = val

if st.session_state.get("_ui_design_version") != "atmospheric-workspace-v2":
    st.session_state.ui_theme = "Light"
    st.session_state.color_preset = "Violet Calm"
    st.session_state.radius_px = 13
    st.session_state["_ui_design_version"] = "atmospheric-workspace-v2"

def _reset_ui() -> None:
    for k, v in DEFAULT_UI.items():
        st.session_state[k] = v

def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    bersih = (hex_color or "#159A98").lstrip("#")
    if len(bersih) != 6:
        bersih = "159A98"
    r, g, b = int(bersih[0:2], 16), int(bersih[2:4], 16), int(bersih[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

def _hex_rgb(hex_color: str) -> tuple[int, int, int]:
    raw = (hex_color or "#000000").lstrip("#")
    if len(raw) != 6:
        raw = "000000"
    return tuple(int(raw[i:i + 2], 16) for i in (0, 2, 4))

def _relative_luminance(hex_color: str) -> float:
    channels = []
    for value in _hex_rgb(hex_color):
        c = value / 255
        channels.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

def _contrast_ratio(color_a: str, color_b: str) -> float:
    l1, l2 = sorted((_relative_luminance(color_a), _relative_luminance(color_b)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)

def _best_text_color(background: str) -> str:
    """Pilih teks hitam/putih dengan rasio kontras terbaik terhadap satu warna."""
    white, dark = "#FFFFFF", "#000000"
    return white if _contrast_ratio(white, background) >= _contrast_ratio(dark, background) else dark

def _best_gradient_text(start: str, end: str) -> str:
    """Pilih warna teks yang paling terbaca pada kedua ujung gradasi."""
    candidates = ("#FFFFFF", "#202B45")
    return max(candidates, key=lambda fg: min(_contrast_ratio(fg, start), _contrast_ratio(fg, end)))

def _contrast_safe_accent(accent: str, surface: str, minimum: float = 4.5) -> str:
    """Gelapkan/terangkan aksen hanya untuk teks agar terbaca pada permukaan."""
    if _contrast_ratio(accent, surface) >= minimum:
        return accent
    target = (0, 0, 0) if _relative_luminance(surface) > 0.5 else (255, 255, 255)
    base = _hex_rgb(accent)
    for step in range(1, 101):
        amount = step / 100
        mixed = tuple(round(base[i] * (1 - amount) + target[i] * amount) for i in range(3))
        candidate = "#" + "".join(f"{part:02X}" for part in mixed)
        if _contrast_ratio(candidate, surface) >= minimum:
            return candidate
    return "#000000" if _relative_luminance(surface) > 0.5 else "#FFFFFF"

def _build_theme_css() -> str:
    is_dark = st.session_state.ui_theme == "Dark"
    preset_name = st.session_state.color_preset if st.session_state.color_preset in COLOR_PRESETS else "Soft Academic"
    cfg = COLOR_PRESETS[preset_name]

    accent = cfg["accent"]
    hero_start = cfg["hero_start"]
    hero_end = cfg["hero_end"]
    dash_bg = cfg["dash_bg_dark"] if is_dark else cfg["dash_bg_light"]
    dash_surface = cfg["dash_surface_dark"] if is_dark else cfg["dash_surface_light"]
    sb_bg = cfg["sb_bg_dark"] if is_dark else cfg["sb_bg_light"]
    sb_active_bg = cfg["sb_active_dark"] if is_dark else cfg["sb_active_light"]

    text = "#E7ECF5" if is_dark else "#263247"
    heading = "#F7F8FC" if is_dark else "#1F293B"
    muted = "#B0BACB" if is_dark else "#566276"
    sb_text = "#E7ECF5" if is_dark else "#2D394D"
    alert_bg = "#252D3B" if is_dark else "#FFF7E6"
    alert_text = "#F6EBD0" if is_dark else "#634500"
    alert_border = "#78633B" if is_dark else "#E6C875"
    input_bg = "#202A3A" if is_dark else "#FFFFFF"
    placeholder = "#B0BACB" if is_dark else "#667287"
    line = _hex_to_rgba(accent, 0.34 if is_dark else 0.20)
    sb_border = _hex_to_rgba(accent, 0.34 if is_dark else 0.19)
    accent_soft = _hex_to_rgba(accent, 0.22 if is_dark else 0.10)
    chip_bg = _hex_to_rgba(accent, 0.24 if is_dark else 0.11)
    user_msg_bg = _hex_to_rgba(accent, 0.20 if is_dark else 0.08)
    shadow = "0 12px 30px rgba(0,0,0,.24)" if is_dark else "0 10px 28px rgba(39,52,78,.08)"
    header_bg = _hex_to_rgba(dash_bg, 0.96)
    radius_px = int(st.session_state.radius_px)

    hero_fg = _best_gradient_text(hero_start, hero_end)
    hero_muted = _hex_to_rgba(hero_fg, 0.84)
    brand_fg = hero_fg
    button_fg = _best_text_color(accent)
    accent_text = _contrast_safe_accent(accent, dash_surface, 4.5)
    hero_shadow = shadow if _relative_luminance(hero_start) < 0.35 else "0 14px 32px rgba(39,52,78,.10)"
    brand_shadow = shadow if _relative_luminance(hero_start) < 0.35 else "0 8px 20px rgba(39,52,78,.10)"

    font_heading = '"Plus Jakarta Sans", "Inter", "Segoe UI", system-ui, -apple-system, sans-serif'
    font_body = '"Inter", "Segoe UI", system-ui, -apple-system, sans-serif'

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root {{
  --page:{dash_bg}; --surface:{dash_surface}; --text:{text}; --muted:{muted};
  --line:{line}; --heading:{heading}; --accent:{accent}; --accent-text:{accent_text}; --accent-soft:{accent_soft};
  --chip-bg:{chip_bg}; --user-msg:{user_msg_bg}; --sb-bg:{sb_bg};
  --sb-text:{sb_text}; --sb-border:{sb_border}; --sb-active:{sb_active_bg};
  --hero-start:{hero_start}; --hero-end:{hero_end}; --hero-fg:{hero_fg}; --hero-muted:{hero_muted};
  --brand-fg:{brand_fg}; --button-fg:{button_fg};
  --alert-bg:{alert_bg}; --alert-text:{alert_text}; --alert-border:{alert_border};
  --input-bg:{input_bg}; --placeholder:{placeholder};
  --radius:{radius_px}px; --shadow:{shadow}; --hero-shadow:{hero_shadow}; --brand-shadow:{brand_shadow};
  --font-heading:{font_heading}; --font-body:{font_body};
}}

html, body, [class*="css"] {{ font-family:var(--font-body); color-scheme:{'dark' if is_dark else 'light'}; }}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  background:
    radial-gradient(circle at 92% 0%, var(--accent-soft), transparent 31%),
    radial-gradient(circle at 0% 65%, rgba(178,205,244,.10), transparent 28%),
    var(--page);
  color:var(--text); font-family:var(--font-body); font-size:15px; line-height:1.65;
  font-weight:400; -webkit-font-smoothing:antialiased;
}}
.stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea,
.stApp table, .stApp th, .stApp td, .stMarkdown {{ font-family:var(--font-body); }}
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li, .stApp [data-testid="stMarkdownContainer"] span,
.stApp [data-testid="stText"], .stApp .stMarkdown, .stApp .stText,
.stApp [data-testid="stWidgetLabel"] p {{ color:var(--text); }}
.stApp a {{ color:var(--accent-text); text-decoration-thickness:1px; text-underline-offset:2px; }}
.stApp a:hover {{ color:var(--heading); }}
.stApp strong, .stApp b {{ color:var(--heading); font-weight:750; }}
.stApp small {{ color:var(--muted); }}
[data-testid="stHeader"] {{ background:{header_bg}; backdrop-filter:blur(12px); }}
[data-testid="stToolbar"] {{ right:1.2rem; }}

/* Expanded academic workspace sidebar */
[data-testid="stSidebar"] {{
  min-width:300px !important; max-width:300px !important;
  background:var(--sb-bg) !important; border-right:1px solid var(--sb-border) !important;
}}
[data-testid="stSidebar"] > div:first-child {{ padding:1.15rem .95rem 1.8rem; }}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * {{ color:var(--sb-text); }}
[data-testid="stSidebar"] hr {{ border-color:var(--sb-border) !important; margin:.9rem 0; }}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{ color:var(--muted) !important; font-size:12px; font-weight:600; }}
[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] [data-baseweb="select"] > div {{
  background:var(--input-bg) !important; color:var(--sb-text) !important;
  border:1px solid var(--sb-border) !important; border-radius:12px !important;
}}
[data-testid="stSidebar"] [data-testid="stExpander"] {{
  background:var(--surface) !important; border:1px solid var(--sb-border) !important;
  border-radius:14px !important; box-shadow:none; overflow:visible;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary:hover,
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
  background:var(--surface) !important; color:var(--text) !important;
}}
[data-testid="stExpander"] summary *,
[data-testid="stExpander"] summary svg,
[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary * {{
  color:var(--sb-text) !important; fill:var(--sb-text) !important;
}}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {{
  background:var(--surface) !important; border-radius:13px 13px 0 0;
}}
[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {{ padding:.7rem .8rem .9rem !important; }}
[data-testid="stSidebar"] [data-baseweb="radio"] > div {{ gap:7px; }}
[data-testid="stSidebar"] [data-baseweb="radio"] label {{
  border:1px solid transparent; border-radius:12px; padding:10px 12px !important;
  transition:all .16s ease; background:transparent; min-height:42px;
}}
[data-testid="stSidebar"] [data-baseweb="radio"] label:hover {{
  border-color:var(--sb-border); background:var(--accent-soft); transform:translateX(2px);
}}
[data-testid="stSidebar"] [data-baseweb="radio"] label:has(input:checked) {{
  background:var(--sb-active) !important; border-color:var(--sb-border) !important;
  box-shadow:inset 3px 0 0 var(--accent); font-weight:700;
}}
.sb-brand-card {{
  background:linear-gradient(135deg,var(--hero-start) 0%,var(--hero-end) 100%);
  border:1px solid var(--sb-border); border-radius:18px; padding:16px;
  color:var(--brand-fg) !important; box-shadow:var(--brand-shadow); margin-bottom:18px;
}}
.sb-brand-row {{ display:flex; align-items:center; gap:12px; }}
.sb-brand-icon {{
  width:44px; height:44px; border-radius:14px; flex-shrink:0;
  background:rgba(255,255,255,.58); border:1px solid rgba(255,255,255,.70);
  display:flex; align-items:center; justify-content:center; font-size:22px;
}}
.sb-brand-title {{ font-family:var(--font-heading); font-size:16px; font-weight:800; color:var(--brand-fg) !important; line-height:1.2; letter-spacing:-.02em; }}
.sb-brand-sub {{ font-size:11.5px; font-weight:500; color:var(--brand-fg) !important; opacity:.78; margin-top:3px; }}
.sb-pills {{ display:flex; gap:6px; flex-wrap:wrap; margin-top:12px; }}
.sb-pill {{ font-size:10px; font-weight:700; letter-spacing:.04em; padding:4px 9px; border-radius:999px; background:rgba(255,255,255,.48); color:var(--brand-fg) !important; }}
.sb-section-label {{
  font-family:var(--font-heading); font-size:10.5px; font-weight:800;
  letter-spacing:.10em; text-transform:uppercase; color:var(--muted) !important; margin:5px 0 8px;
}}
.sb-active-box {{
  background:var(--sb-active); border:1px solid var(--sb-border); border-left:3px solid var(--accent);
  border-radius:12px; padding:10px 12px; margin:8px 0 10px; font-size:13px; line-height:1.5; color:var(--sb-text) !important;
}}
.sb-swatches {{ display:flex; gap:7px; align-items:center; margin:8px 0 10px; }}
.sb-swatch {{ width:26px; height:26px; border-radius:9px; border:1px solid var(--sb-border); display:inline-flex; align-items:center; justify-content:center; }}

/* Main workspace */
.block-container {{ max-width:1480px; padding-top:1.5rem; padding-bottom:3.5rem; }}
h1,h2,h3,h4 {{ color:var(--heading) !important; letter-spacing:-.025em; font-family:var(--font-heading); font-weight:750; }}
h1 {{ font-size:2rem !important; }}
h2 {{ font-size:1.45rem !important; }}
h3 {{ font-size:1.15rem !important; }}
p,li,label,.stMarkdown {{ color:var(--text); font-weight:400; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {{ color:var(--heading) !important; }}
.stApp [data-testid="stCaptionContainer"], .stApp .stCaption {{ color:var(--muted) !important; }}
[data-testid="stCaptionContainer"] {{ color:var(--muted); font-size:12.5px; }}
hr {{ border-color:var(--line) !important; }}

/* Page hero */
.osce-hero {{
  background:linear-gradient(115deg,var(--hero-start) 0%,var(--hero-end) 100%);
  padding:25px 29px; border-radius:22px; color:var(--hero-fg); margin:0 0 22px;
  box-shadow:var(--hero-shadow); border:1px solid var(--line); position:relative; overflow:hidden;
}}
.osce-hero:after {{
  content:""; position:absolute; width:210px; height:210px; border-radius:50%;
  right:-68px; top:-95px; background:rgba(255,255,255,.22); pointer-events:none;
}}
.stApp .osce-hero h1 {{ font-family:var(--font-heading); color:var(--hero-fg) !important; font-size:27px !important; margin:4px 0 5px; font-weight:800; }}
.stApp .osce-hero p {{ font-family:var(--font-body); color:var(--hero-muted) !important; margin:0; font-size:14px; max-width:78ch; }}
.stApp .osce-hero .osce-eyebrow {{ font-family:var(--font-heading); text-transform:uppercase; letter-spacing:.13em; font-size:10px; font-weight:800; color:var(--hero-muted) !important; }}

/* Reusable content surfaces */
.osce-panel {{
  background:var(--surface); border:1px solid var(--line); border-radius:18px;
  padding:20px 22px; box-shadow:var(--shadow); margin-bottom:16px;
}}
.osce-kicker {{ font-family:var(--font-heading); color:var(--muted) !important; font-size:10.5px; font-weight:800; text-transform:uppercase; letter-spacing:.10em; margin-bottom:8px; }}
.osce-chip {{
  display:inline-flex; align-items:center; padding:5px 11px; border-radius:999px;
  background:var(--chip-bg); color:var(--accent-text) !important; font-size:11.5px; font-weight:700;
  margin:2px 6px 6px 0; border:1px solid var(--line);
}}
.osce-tip-card {{
  background:var(--surface); border:1px solid var(--line); border-left:4px solid var(--accent);
  border-radius:16px; padding:16px 18px; box-shadow:var(--shadow); margin-bottom:12px;
  display:flex; gap:14px; align-items:flex-start; line-height:1.7;
}}
.osce-tip-num {{
  font-family:var(--font-heading); background:var(--chip-bg); color:var(--accent-text) !important;
  font-weight:800; font-size:12px; padding:7px 10px; border-radius:11px; flex-shrink:0;
  font-variant-numeric:tabular-nums;
}}
.osce-case-card {{
  background:linear-gradient(135deg,var(--surface),var(--accent-soft)); border:1px solid var(--line);
  border-left:4px solid var(--accent); border-radius:18px; padding:19px 22px;
  box-shadow:var(--shadow); margin:12px 0 18px; line-height:1.7;
}}
.quick-card {{
  background:var(--surface); border:1px solid var(--line); border-radius:16px;
  padding:16px 17px 12px; min-height:134px; box-shadow:var(--shadow); margin-bottom:8px;
}}
.quick-card-icon {{
  width:36px; height:36px; display:flex; align-items:center; justify-content:center;
  border-radius:11px; background:var(--accent-soft); color:var(--accent-text); font-size:18px; margin-bottom:10px;
}}
.quick-card-title {{ font-family:var(--font-heading); color:var(--heading); font-size:13px; font-weight:800; margin-bottom:3px; }}
.quick-card-copy {{ color:var(--muted); font-size:11.5px; line-height:1.5; }}

/* Metrics and controls */
[data-testid="stMetric"] {{
  background:var(--surface); border:1px solid var(--line); border-radius:16px;
  padding:15px 17px; box-shadow:var(--shadow);
}}
[data-testid="stMetricLabel"] {{ font-family:var(--font-heading); color:var(--muted) !important; font-size:10.5px; font-weight:800; text-transform:uppercase; letter-spacing:.06em; }}
[data-testid="stMetricValue"] {{ font-family:var(--font-heading); color:var(--heading) !important; font-weight:800; font-variant-numeric:tabular-nums; }}
.stButton > button, .stFormSubmitButton > button, [data-testid="stLinkButton"] a {{
  border-radius:12px; border:1px solid var(--line); font-weight:650; min-height:2.65rem;
  background:var(--surface); color:var(--text); transition:all .16s ease; box-shadow:none;
}}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
  background:var(--accent); border-color:var(--accent);
  color:var(--button-fg); font-weight:750; box-shadow:0 6px 15px var(--accent-soft);
}}
.stButton > button:hover, [data-testid="stLinkButton"] a:hover {{ border-color:var(--accent); color:var(--accent-text); transform:translateY(-1px); }}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{ color:var(--button-fg); filter:brightness(1.08); }}
.stTextInput input, .stTextArea textarea, .stNumberInput input, .stDateInput input,
[data-baseweb="select"] > div {{ border-radius:12px !important; background:var(--surface) !important; color:var(--text) !important; border-color:var(--line) !important; }}
.stTextInput input:focus, .stTextArea textarea:focus {{ box-shadow:0 0 0 2px var(--accent-soft) !important; border-color:var(--accent) !important; }}
[data-testid="stForm"] {{ background:var(--surface); border:1px solid var(--line); border-radius:18px; padding:18px; box-shadow:var(--shadow); }}

/* High-contrast controls for both Streamlit and BaseWeb widgets */
.stApp input, .stApp textarea, .stApp select,
.stApp [data-baseweb="input"] input, .stApp [data-baseweb="textarea"] textarea,
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="select"] span,
.stApp [data-testid="stNumberInput"] input, .stApp [data-testid="stDateInput"] input {{
  background-color:var(--input-bg) !important; color:var(--text) !important;
  -webkit-text-fill-color:var(--text) !important; border-color:var(--line) !important;
}}
.stApp input::placeholder, .stApp textarea::placeholder,
.stApp [data-baseweb="input"] input::placeholder,
.stApp [data-baseweb="textarea"] textarea::placeholder {{
  color:var(--placeholder) !important; -webkit-text-fill-color:var(--placeholder) !important; opacity:1 !important;
}}
.stApp [data-testid="stCheckbox"] label, .stApp [data-testid="stRadio"] label,
.stApp [data-testid="stToggle"] label, .stApp [data-testid="stWidgetLabel"] p {{ color:var(--text) !important; }}
.stApp [data-baseweb="popover"], .stApp [role="listbox"],
.stApp [data-baseweb="menu"] {{ background:var(--surface) !important; color:var(--text) !important; }}
.stApp [role="option"], .stApp [role="listbox"] *, .stApp [data-baseweb="menu"] * {{ color:var(--text) !important; }}
.stApp [role="option"]:hover {{ background:var(--accent-soft) !important; }}
.stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] summary * {{ color:var(--text) !important; }}
.stApp [data-testid="stAlert"] {{
  background:var(--alert-bg) !important; border:1px solid var(--alert-border) !important;
  color:var(--alert-text) !important; border-radius:14px !important;
}}
.stApp [data-testid="stAlert"] *, .stApp [data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,
.stApp [data-testid="stAlert"] p, .stApp [data-testid="stAlert"] span,
.stApp [data-testid="stAlert"] strong, .stApp [data-testid="stAlert"] em {{
  color:var(--alert-text) !important; -webkit-text-fill-color:var(--alert-text) !important;
}}
.stApp [data-testid="stAlert"] svg {{ color:var(--alert-text) !important; }}
.stApp [data-testid="stChatMessage"] *, .stApp [data-testid="stChatInput"] * {{ color:var(--text); }}
.stApp [data-testid="stFileUploader"] *, .stApp [data-testid="stDataFrame"] {{ color:var(--text); }}
.stApp [data-testid="stTable"] th, .stApp [data-testid="stTable"] td {{ color:var(--text) !important; }}
.stApp code {{ color:{'#F1D6A7' if is_dark else '#37415B'}; }}
.stApp pre {{ background:{'#151C2D' if is_dark else '#EEF1F8'} !important; border:1px solid var(--line); border-radius:12px; }}
.stApp pre code {{ color:{'#E4E9F4' if is_dark else '#26324C'} !important; }}

/* Tabs, expanders, chat and feedback */
.stTabs [data-baseweb="tab-list"] {{ gap:7px; border-bottom:1px solid var(--line); margin-bottom:13px; }}
.stTabs [data-baseweb="tab"] {{ border-radius:11px 11px 0 0; padding:10px 15px; color:var(--muted); background:transparent; font-weight:650; }}
.stTabs [aria-selected="true"] {{ color:var(--accent-text) !important; background:var(--accent-soft) !important; font-weight:800; }}
[data-testid="stExpander"] {{ border:1px solid var(--line); border-radius:14px; background:var(--surface); box-shadow:none; }}
[data-testid="stChatMessage"] {{
  border:1px solid var(--line); border-radius:16px; padding:14px 16px;
  margin-bottom:9px; box-shadow:var(--shadow); font-size:14.5px; line-height:1.7;
}}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{ background:var(--user-msg); border-left:3px solid var(--accent); }}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {{ background:var(--surface); }}
[data-testid="stChatInput"] {{ border-color:var(--line); border-radius:14px; background:var(--surface); }}
[data-testid="stAlert"] {{ border-radius:14px; border:1px solid var(--line); }}
[data-testid="stFileUploader"] section {{ background:var(--surface); border:1px dashed var(--sb-border); border-radius:14px; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:14px; overflow:hidden; }}
.stProgress > div > div > div {{ background:var(--accent) !important; }}

@media (max-width: 900px) {{
  .block-container {{ padding:1rem 1rem 2.5rem; }}
  .osce-hero {{ padding:20px 21px; }}
  .osce-hero h1 {{ font-size:23px !important; }}
  .osce-panel {{ padding:16px; }}
}}
@media (max-width: 640px) {{
  [data-testid="stSidebar"] {{ min-width:0 !important; max-width:100% !important; }}
  .block-container {{ padding:.85rem .8rem 2rem; }}
  .osce-hero {{ border-radius:16px; padding:18px; }}
  .osce-hero h1 {{ font-size:21px !important; }}
  .quick-card {{ min-height:120px; }}
}}
/* Hero text must always use the contrast-safe foreground for the active preset. */
.osce-hero h1, .osce-hero h2, .osce-hero h3, .osce-hero strong {{
  color:var(--hero-fg) !important; -webkit-text-fill-color:var(--hero-fg) !important;
}}
.osce-hero p, .osce-hero span, .osce-hero .osce-eyebrow {{
  color:var(--hero-muted) !important; -webkit-text-fill-color:var(--hero-muted) !important;
}}
</style>
"""

st.markdown(_build_theme_css(), unsafe_allow_html=True)

# Atmospheric workspace layer: theme-aware surfaces, readable light mode, and restrained motion.
st.markdown("""
<style>
:root { --opera-sidebar-panel:var(--surface); --opera-sidebar-hover:var(--accent-soft); --opera-lavender:var(--accent); }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { color:var(--text); }
.block-container { max-width:1480px; padding:1.45rem 2.1rem 3.2rem; }
html, body, [class*="css"] { font-family:Inter,"Segoe UI",sans-serif !important; }
h1,h2,h3,h4 { color:var(--heading) !important; font-family:Inter,"Segoe UI",sans-serif !important; letter-spacing:-.035em; }
h1 { font-size:1.85rem !important; font-weight:780; } h2 { font-size:1.32rem !important; font-weight:720; } h3 { font-size:1.06rem !important; font-weight:720; }
/* Sidebar follows the selected theme instead of remaining dark in Light mode. */
[data-testid="stSidebar"] { min-width:270px !important; max-width:270px !important; background:var(--sb-bg) !important; border-right:1px solid var(--sb-border) !important; transition:background .3s ease,color .3s ease; }
[data-testid="stSidebar"] > div:first-child { padding:1rem .9rem 1.6rem; }
[data-testid="stSidebar"] p,[data-testid="stSidebar"] span,[data-testid="stSidebar"] label,[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * { color:var(--sb-text); }
[data-testid="stSidebar"] hr { border-color:var(--sb-border) !important; margin:.9rem 0; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,.sb-section-label { color:var(--muted) !important; font-size:10px !important; font-weight:780; letter-spacing:.12em; text-transform:uppercase; }
.sb-brand-card { background:var(--surface) !important; border:1px solid var(--sb-border) !important; border-radius:13px !important; padding:14px !important; box-shadow:var(--shadow) !important; margin-bottom:17px; }
.sb-brand-icon { background:var(--accent-soft) !important; border:1px solid var(--sb-border) !important; border-radius:10px !important; }
.sb-brand-title { color:var(--heading) !important; font-size:15px !important; font-weight:780 !important; }
.sb-brand-sub { color:var(--muted) !important; }
.sb-pill { background:var(--accent-soft) !important; color:var(--accent-text) !important; border:1px solid var(--sb-border); font-size:9px !important; }
[data-testid="stSidebar"] [data-baseweb="radio"] > div { gap:5px; }
[data-testid="stSidebar"] [data-baseweb="radio"] label { min-height:39px; padding:8px 10px !important; border:1px solid transparent !important; border-radius:9px !important; background:transparent !important; transition:background .2s ease,transform .2s ease,border-color .2s ease; }
[data-testid="stSidebar"] [data-baseweb="radio"] label:hover { background:var(--opera-sidebar-hover) !important; transform:translateX(2px); }
[data-testid="stSidebar"] [data-baseweb="radio"] label:has(input:checked) { background:var(--sb-active) !important; border-color:var(--sb-border) !important; box-shadow:inset 3px 0 var(--accent) !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background:var(--surface) !important; border:1px solid var(--sb-border) !important; border-radius:10px !important; box-shadow:none !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary,[data-testid="stSidebar"] [data-testid="stExpander"] summary * { color:var(--sb-text) !important; }
[data-testid="stSidebar"] input,[data-testid="stSidebar"] [data-baseweb="select"] > div { background:var(--input-bg) !important; color:var(--sb-text) !important; border-color:var(--sb-border) !important; border-radius:9px !important; }
[data-testid="stSidebar"] [data-testid="stAlert"] * { color:var(--alert-text) !important; }
/* Workspace navigation uses compact buttons instead of Streamlit radio dots. */
[data-testid="stSidebar"] .stButton > button {
  width:100%; justify-content:flex-start !important; text-align:left !important;
  padding:9px 12px !important; min-height:40px; border-radius:9px !important;
  background:transparent !important; color:var(--sb-text) !important;
  border:1px solid transparent !important; box-shadow:none !important;
  font-size:13px; font-weight:600;
  transition:background .18s ease,border-color .18s ease,transform .18s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
  background:var(--sb-active) !important; border-color:var(--sb-border) !important;
  transform:translateX(2px);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background:var(--sb-active) !important; color:var(--sb-text) !important;
  border-color:var(--sb-border) !important;
  box-shadow:inset 3px 0 var(--accent) !important; font-weight:750;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] p {
  color:var(--sb-text) !important;
}

/* Hero retains its own image, while every page gets the active topic atmosphere behind it. */
.osce-hero { position:relative; isolation:isolate; min-height:210px; display:flex; align-items:flex-end; background:transparent !important; border:1px solid var(--line) !important; border-radius:17px !important; box-shadow:var(--shadow) !important; padding:27px 30px !important; margin:0 0 23px !important; overflow:hidden !important; animation:hero-enter .65s cubic-bezier(.2,.7,.2,1) both; }
.osce-hero:after { content:"" !important; display:block !important; position:absolute; z-index:-1; inset:0; background:linear-gradient(90deg,rgba(9,8,22,.80),rgba(12,10,27,.50) 58%,rgba(12,10,27,.18)); pointer-events:none; }
.osce-hero h1 { color:#fff !important; -webkit-text-fill-color:#fff !important; font-size:29px !important; font-weight:780 !important; margin:5px 0 4px !important; }
.osce-hero p { color:rgba(255,255,255,.88) !important; -webkit-text-fill-color:rgba(255,255,255,.88) !important; font-size:13px !important; }
.osce-hero .osce-eyebrow { color:#DCCBFF !important; -webkit-text-fill-color:#DCCBFF !important; font-size:9px !important; font-weight:800; letter-spacing:.15em; }
.osce-panel,.quick-card,.osce-case-card,.osce-tip-card,[data-testid="stMetric"],[data-testid="stForm"] { background:var(--surface) !important; color:var(--text) !important; border:1px solid var(--line) !important; border-radius:13px !important; box-shadow:var(--shadow) !important; transition:transform .22s ease,box-shadow .22s ease,border-color .22s ease; }
.osce-panel { padding:18px 20px !important; }
.quick-card { min-height:126px; padding:15px 16px !important; }
.quick-card:hover,.osce-case-card:hover,.osce-tip-card:hover { border-color:var(--accent) !important; transform:translateY(-3px); box-shadow:0 14px 28px rgba(20,20,40,.12) !important; }
.quick-card-icon { width:34px; height:34px; border-radius:9px !important; background:var(--accent-soft) !important; }
.quick-card-title { color:var(--heading) !important; font-size:13px; font-weight:750; }
.quick-card-copy { color:var(--muted) !important; }
.osce-case-card { background:var(--surface) !important; border-left:3px solid var(--accent) !important; padding:16px 18px !important; }
.osce-tip-card { border-left:3px solid var(--accent) !important; padding:13px 16px !important; margin-bottom:9px !important; }
.osce-chip { background:var(--accent-soft) !important; color:var(--accent-text) !important; border:0 !important; border-radius:6px !important; }
[data-testid="stMetric"] { padding:14px 16px !important; border-radius:12px !important; }
[data-testid="stMetricLabel"] { color:var(--muted) !important; font-size:10px !important; font-weight:750; }
[data-testid="stMetricValue"] { color:var(--heading) !important; font-size:25px !important; font-weight:780; }
.stButton > button,.stFormSubmitButton > button,[data-testid="stLinkButton"] a { border-radius:9px !important; min-height:2.45rem; font-weight:680; box-shadow:none !important; transition:transform .18s ease,box-shadow .18s ease,background .18s ease; }
.stButton > button:hover,.stFormSubmitButton > button:hover { border-color:var(--accent) !important; transform:translateY(-1px); box-shadow:0 7px 16px rgba(30,30,60,.10) !important; }
.stButton > button[kind="primary"],.stFormSubmitButton > button[kind="primary"] { background:var(--accent) !important; color:var(--button-fg) !important; border-color:var(--accent) !important; }
.stTabs [data-baseweb="tab-list"] { background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:4px; gap:4px; }
.stTabs [data-baseweb="tab"] { border-radius:7px !important; padding:9px 13px !important; color:var(--muted) !important; background:transparent !important; font-size:12px; font-weight:680; transition:background .2s ease,color .2s ease; }
.stTabs [aria-selected="true"] { background:var(--accent-soft) !important; color:var(--accent-text) !important; }
.stTextInput input,.stTextArea textarea,.stNumberInput input,.stDateInput input,[data-baseweb="select"] > div { background:var(--input-bg) !important; color:var(--text) !important; border:1px solid var(--line) !important; border-radius:9px !important; }
.stTextInput input:focus,.stTextArea textarea:focus { border-color:var(--accent) !important; box-shadow:0 0 0 3px var(--accent-soft) !important; }
.stApp input::placeholder,.stApp textarea::placeholder { color:var(--placeholder) !important; opacity:1 !important; }
[data-testid="stExpander"] { background:var(--surface) !important; border:1px solid var(--line) !important; border-radius:10px !important; box-shadow:var(--shadow) !important; }
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary * { color:var(--text) !important; }
[data-testid="stAlert"] { border-radius:10px !important; }
[data-testid="stChatMessage"] { background:var(--surface) !important; color:var(--text) !important; border:1px solid var(--line) !important; border-radius:11px !important; box-shadow:var(--shadow) !important; padding:13px 15px !important; }
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { background:var(--accent-soft) !important; border-left:3px solid var(--accent) !important; }
[data-testid="stChatInput"] { background:var(--surface) !important; border:1px solid var(--line) !important; border-radius:10px !important; }
[data-testid="stDataFrame"],[data-testid="stFileUploader"] section { border:1px solid var(--line) !important; border-radius:10px !important; }
[data-testid="stFileUploader"] section { background:var(--surface) !important; }
/* Gentle page entrance and ambient motion; respects reduced-motion settings. */
[data-testid="stMainBlockContainer"] { animation:workspace-enter .55s ease-out both; }
@keyframes workspace-enter { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } }
@keyframes hero-enter { from { opacity:0; transform:translateY(10px) scale(.995); } to { opacity:1; transform:translateY(0) scale(1); } }
@media (prefers-reduced-motion:reduce) { *,*::before,*::after { animation:none !important; transition:none !important; scroll-behavior:auto !important; } }
@media(max-width:900px) { .block-container { padding:1rem 1rem 2.5rem; } }
@media(max-width:640px) { .block-container { padding:.8rem .75rem 2rem; } .osce-hero { min-height:180px; padding:20px !important; } .osce-hero h1 { font-size:23px !important; } }
</style>
""", unsafe_allow_html=True)

def _trim_riwayat(riwayat: list[dict], max_pesan: int = 12, max_karakter: int = 4000) -> list[dict]:
    potong = list(riwayat[-max_pesan:])
    total = sum(len(item.get("content", "")) for item in potong)
    while len(potong) > 2 and total > max_karakter:
        dibuang = potong.pop(0)
        total -= len(dibuang.get("content", ""))
    return potong

def panggil_llm(
    system_instruction: str,
    messages: list[dict],
    temperature: float = 0.7,
    json_mode: bool = False,
    purpose: str = "general",
) -> str:
    """Gemini sebagai provider utama (dengan TokenMonitor); otomatis fallback ke Groq jika limit/error."""
    gemini_error = None
    if client:
        try:
            contents = [
                types.Content(
                    role="user" if item.get("role") == "user" else "model",
                    parts=[types.Part.from_text(text=item.get("content", ""))],
                )
                for item in messages
            ]
            config = {"system_instruction": system_instruction, "temperature": temperature}
            if json_mode:
                config["response_mime_type"] = "application/json"
            response = client.models.generate_content(
                model=MODEL_ACTIVE,
                contents=contents,
                config=types.GenerateContentConfig(**config),
            )
            monitor.record_gemini_response(
                model=MODEL_ACTIVE,
                purpose=purpose or ("json" if json_mode else "text"),
                response=response,
            )
            st.session_state["fallback_aktif"] = False
            return response.text or ""
        except Exception as exc:
            gemini_error = exc

    if GROQ_API_KEY:
        groq_messages = [{"role": "system", "content": system_instruction}] + [
            {"role": "user" if item.get("role") == "user" else "assistant", "content": item.get("content", "")}
            for item in messages
        ]
        payload = {"model": GROQ_MODEL, "messages": groq_messages, "temperature": temperature}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            response = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                json=payload,
                timeout=45,
            )
            response.raise_for_status()
            monitor.record_fallback_call(
                provider="groq",
                model=GROQ_MODEL,
                purpose=purpose or ("json" if json_mode else "text"),
            )
            st.session_state["fallback_aktif"] = True
            return response.json()["choices"][0]["message"]["content"]
        except Exception as exc:
            raise RuntimeError(f"Gemini dan Groq gagal. Gemini: {gemini_error}; Groq: {exc}") from exc

    if gemini_error:
        raise gemini_error
    raise RuntimeError("Tambahkan GEMINI_API_KEY atau GROQ_API_KEY pada file .env atau Streamlit Secrets.")

medical_rag_db = NeonMedicalRag(DATABASE_URL)
medical_rag_retriever = NeonMedicalRetriever(medical_rag_db) if DATABASE_URL else None

rag_pipeline = RagOscePipeline(
    llm_caller=panggil_llm,
    retriever=medical_rag_retriever,
    dataset_id="medical_library",
    top_k=4,
    similarity_threshold=0.0,
)

def _parse_json_aman(teks: str, fallback: dict) -> dict:
    bersih = (teks or "").strip()
    if bersih.startswith("```"):
        lines = bersih.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        bersih = "\n".join(lines).strip()
    try:
        return json.loads(bersih)
    except Exception:
        awal = bersih.find("{")
        akhir = bersih.rfind("}")
        if awal != -1 and akhir != -1 and akhir > awal:
            try:
                return json.loads(bersih[awal : akhir + 1])
            except Exception:
                pass
        return fallback

def cek_relevansi_medis(tema: str) -> dict:
    tema_bersih = (tema or "").strip()
    if not tema_bersih:
        return {"is_medis": True, "alasan": "", "saran": ""}

    cache_key = tema_bersih.lower()
    if cache_key in st.session_state.non_medis_cache:
        return st.session_state.non_medis_cache[cache_key]

    fallback_medis_keywords = [
        "demam", "nyeri", "dada", "asma", "hipertensi", "diabetes", "batuk", "sesak", "diare",
        "muntah", "infeksi", "stroke", "jantung", "ginjal", "hati", "kehamilan", "anak", "bayi",
        "luka", "fraktur", "trauma", "alergi", "anemia", "osce", "medis", "klinis", "dokter",
        "pasien", "obat", "terapi", "diagnosis", "anamnesis", "pemfis", "kolesterol", "asam urat",
    ]
    keyword_hit = any(k in cache_key for k in fallback_medis_keywords)
    fallback = {
        "is_medis": keyword_hit,
        "alasan": "" if keyword_hit else "Tema terdeteksi berada di luar ranah medis/klinis OSCE.",
        "saran": "" if keyword_hit else "Coba ganti ke kasus klinis seperti Nyeri Dada Akut, Asma Eksaserbasi, atau Hipertensi.",
    }

    try:
        raw = panggil_llm(
            system_instruction="Klasifikasikan apakah topik termasuk ranah medis/kesehatan/OSCE. Keluarkan JSON valid.",
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Topik: '{tema_bersih}'. Keluarkan JSON: "
                        '{"is_medis":true/false,"alasan":"alasan singkat","saran":"saran tema medis"}'
                    ),
                }
            ],
            temperature=0.1,
            json_mode=True,
            purpose="cek_relevansi",
        )
        data = _parse_json_aman(raw, fallback)
        hasil = {
            "is_medis": bool(data.get("is_medis", keyword_hit)),
            "alasan": (data.get("alasan") or "").strip(),
            "saran": (data.get("saran") or fallback["saran"]).strip(),
        }
    except Exception:
        hasil = fallback

    st.session_state.non_medis_cache[cache_key] = hasil
    return hasil

def buat_brief_tema(tema: str) -> dict:
    tema_bersih = (tema or "").strip()
    fallback = {
        "kompetensi": {
            "level_skdi": "SKDI 4A / 3B - Dokter Umum (sesuaikan dengan kasus spesifik)",
            "tindakan_wajib": [
                f"Anamnesis terarah (keluhan utama, RPS, RPD/RPK, obat, alergi, dan red flags) pada {tema_bersih}.",
                "Pemeriksaan fisik yang relevan dan aman (termasuk informed consent dan cuci tangan).",
                "Menegakkan diagnosis kerja serta minimal 2 diagnosis banding yang rasional.",
                "Menyusun rencana pemeriksaan penunjang yang tepat guna (bila diperlukan).",
                "Memberikan tatalaksana awal/definitif sesuai kompetensi dokter umum (farmakologi & non-farmakologi).",
                "Komunikasi, edukasi pasien, serta instruksi tindak lanjut/rujukan sampai tuntas.",
            ],
            "pasca_tindakan": [
                "Evaluasi ulang kondisi dan tanda vital pasien setelah intervensi awal.",
                "Edukasi tanda bahaya (red flags) yang mengharuskan pasien segera kembali/ke IGD.",
                "Pastikan pasien memahami aturan minum obat, efek samping, dan jadwal kontrol.",
                "Dokumentasikan hasil pemeriksaan, diagnosis, tindakan, dan rencana rujukan secara lengkap.",
            ],
        },
        "materi": {
            "definisi": f"Gambaran singkat mengenai {tema_bersih} sebagai salah satu kasus klinis pada layanan primer.",
            "etiologi_faktor_risiko": "Penyebab tersering dan faktor risiko utama yang memicu atau memperberat kondisi ini.",
            "patofisiologi": "Mekanisme dasar terjadinya keluhan utama dan tanda klinis yang ditemukan pada pasien.",
            "manifestasi_klinis": "Gejala khas yang sering dikeluhkan beserta temuan penting pada pemeriksaan fisik.",
            "diagnosis_dan_banding": "Kriteria penegakan diagnosis kerja serta 2-3 diagnosis banding terdekat yang harus disingkirkan.",
            "pemeriksaan_penunjang": "Pemeriksaan penunjang lini pertama yang relevan untuk mengonfirmasi diagnosis.",
            "tatalaksana": "Penatalaksanaan non-farmakologi dan farmakologi lini pertama sesuai kompetensi dokter umum, termasuk kriteria rujukan.",
            "red_flags": "Tanda bahaya klinis yang menandakan kegawatdaruratan atau indikasi rujukan segera.",
        },
        "tips": [
            {
                "judul": "Highlight Poin Wajib",
                "isi": f"Fokuskan anamnesis {tema_bersih} pada onset, progresivitas, pemicu, dan red flags sebelum melompat ke terapi.",
            },
            {
                "judul": "Strategi Manajemen Waktu",
                "isi": "Alokasikan waktu seimbang: ±40% anamnesis, ±20% pemfis terarah, ±20% diagnosis & tatalaksana, ±20% edukasi & penutup.",
            },
            {
                "judul": "Trik Komunikasi & Nilai Tambah",
                "isi": "Selalu minta izin sebelum pemeriksaan fisik, rangkum keluhan pasien dengan bahasa awam, dan pastikan tidak ada riwayat alergi obat sebelum meresepkan.",
            },
        ],
    }

    prompt = f"""
Kamu adalah pembimbing dan penguji OSCE dokter umum. Susun ringkasan belajar lengkap untuk tema/kasus OSCE: '{tema_bersih}'.

Keluarkan HANYA JSON valid (tanpa markdown fence) dengan struktur persis berikut:
{{
  "kompetensi": {{
    "level_skdi": "mis. SKDI 4A / 3B - Dokter Umum",
    "tindakan_wajib": [
      "Tindakan konkret 1 yang harus dilakukan dari awal sampai tuntas",
      "Tindakan konkret 2",
      "Tindakan konkret 3",
      "Tindakan konkret 4",
      "Tindakan konkret 5"
    ],
    "pasca_tindakan": [
      "Langkah pasca tindakan/tindak lanjut 1 sampai tuntas",
      "Langkah pasca tindakan 2",
      "Langkah pasca tindakan 3"
    ]
  }},
  "materi": {{
    "definisi": "Definisi klinis yang jelas dan akurat",
    "etiologi_faktor_risiko": "Etiologi tersering dan faktor risiko utama",
    "patofisiologi": "Patofisiologi ringkas yang mudah dipahami",
    "manifestasi_klinis": "Gejala utama dan temuan pemeriksaan fisik kunci",
    "diagnosis_dan_banding": "Cara menegakkan diagnosis kerja + diagnosis banding utama",
    "pemeriksaan_penunjang": "Pemeriksaan penunjang relevan & hasil yang diharapkan",
    "tatalaksana": "Tatalaksana farmakologi (nama obat/kelas, dosis umum bila relevan) dan non-farmakologi + indikasi rujukan",
    "red_flags": "Tanda bahaya yang wajib dikenali dan dirujuk segera"
  }},
  "tips": [
    {{
      "judul": "Highlight Poin Krusial",
      "isi": "Apa yang paling sering dinilai / jebakan umum pada kasus ini"
    }},
    {{
      "judul": "Strategi Anamnesis & Pemfis",
      "isi": "Urutan pertanyaan/pemeriksaan agar tidak ada yang terlewat dan hemat waktu"
    }},
    {{
      "judul": "Strategi Tatalaksana & Edukasi",
      "isi": "Cara merangkum terapi dan edukasi ke pasien dengan meyakinkan"
    }},
    {{
      "judul": "Checklist Penutup Station",
      "isi": "Kalimat/tindakan penutup untuk mengamankan poin akhir (evaluasi ulang, kontrol, red flags)"
    }}
  ]
}}
""".strip()

    try:
        raw = panggil_llm(
            system_instruction="Kamu pembimbing OSCE dokter umum yang detail, akurat, dan terstruktur. Keluarkan JSON valid tanpa markdown.",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.35,
            json_mode=True,
            purpose="brief_tema",
        )
        data = _parse_json_aman(raw, fallback)
        if not isinstance(data.get("kompetensi"), dict):
            data["kompetensi"] = fallback["kompetensi"]
        if not isinstance(data.get("materi"), dict):
            data["materi"] = fallback["materi"]
        if not isinstance(data.get("tips"), list) or not data["tips"]:
            data["tips"] = fallback["tips"]
        return data
    except Exception:
        return fallback

def _sinkronkan_tema(tema_bersih: str) -> None:
    if not tema_bersih:
        st.session_state.brief_data = None
        st.session_state.brief_tema = ""
        st.session_state.non_medis_info = None
        return

    relevansi = cek_relevansi_medis(tema_bersih)
    st.session_state.non_medis_info = None if relevansi["is_medis"] else relevansi

    if tema_bersih in st.session_state.brief_cache:
        st.session_state.brief_data = st.session_state.brief_cache[tema_bersih]
        st.session_state.brief_tema = tema_bersih
        return
    if tema_bersih != st.session_state.brief_tema:
        with st.spinner("Menyusun kompetensi & materi singkat..."):
            data = buat_brief_tema(tema_bersih)
            st.session_state.brief_cache[tema_bersih] = data
            st.session_state.brief_data = data
            st.session_state.brief_tema = tema_bersih

def generate_skenario_random(materi_referensi: str, fokus_blok: str, seed_nonce: int) -> dict:
    gaya_komunikasi = random.choice([
        "agak cemas dan banyak bercerita melantur sedikit sebelum ke inti",
        "singkat, sopan, tapi baru ingat detail penting kalau ditanya ulang",
        "kritis/hati-hati karena khawatir dengan gejala yang dirasakan",
        "tenang namun kurang paham istilah medis sehingga perlu bahasa awam",
    ])
    latar_sosial = random.choice([
        "pekerja kantoran / shift",
        "mahasiswa / perantau",
        "ibu rumah tangga",
        "pedagang / pekerja lapangan",
        "pensiunan / lansia aktif",
    ])

    prompt_gen = f"""
Buatkan SATU skenario ujian OSCE acak untuk kompetensi DOKTER UMUM (layanan primer) berdasarkan tema/materi berikut.
Variasi acak sesi: nonce={seed_nonce}, nuansa_pasien="{gaya_komunikasi}", latar_pekerjaan="{latar_sosial}".

TEMA / MATERI ({fokus_blok}):
{materi_referensi}

Keluarkan HANYA JSON valid (tanpa markdown fence) dengan struktur:
{{
  "judul_station": "string",
  "tingkat_kompetensi": "string (mis. SKDI 4A / 3B - Dokter Umum)",
  "skenario_publik": "1-2 kalimat pembuka untuk dokter (tanpa membocorkan diagnosis)",
  "profil_pasien": {{
    "nama": "string",
    "usia": 0,
    "jenis_kelamin": "Laki-laki/Perempuan",
    "pekerjaan": "string",
    "gaya_bicara": "string"
  }},
  "rahasia_klinis": {{
    "keluhan_utama": "string",
    "rps": "string",
    "rpd_rpk_obat_alergi": "string",
    "faktor_risiko_sosial": "string",
    "temuan_pemfis_terarah": "string",
    "diagnosis_kerja": "string",
    "diagnosis_banding": ["string"],
    "red_flags": ["string"],
    "tatalaksana_dokter_umum": "string",
    "edukasi_inti": "string"
  }},
  "target_alur_anamnesis": ["keluhan utama", "onset/durasi/karakteristik", "faktor pencetus/pemberat/peredaan", "riwayat penyakit/obat/alergi", "red flags"]
}}
""".strip()

    raw = panggil_llm(
        system_instruction=(
            "Kamu adalah penyusun soal OSCE dokter umum. Hasilkan skenario realistis, variatif, "
            "dan konsisten dengan tema/materi. Output wajib JSON valid."
        ),
        messages=[{"role": "user", "content": prompt_gen}],
        temperature=0.85,
        json_mode=True,
        purpose="generate_skenario",
    )
    fallback = {
        "judul_station": f"Station Umum - {fokus_blok}",
        "tingkat_kompetensi": "SKDI 4A - Dokter Umum",
        "skenario_publik": "Pasien datang ke praktik dokter umum dengan keluhan yang perlu digali secara sistematis.",
        "profil_pasien": {
            "nama": "Pasien",
            "usia": 32,
            "jenis_kelamin": "Laki-laki",
            "pekerjaan": latar_sosial,
            "gaya_bicara": gaya_komunikasi,
        },
        "rahasia_klinis": {},
        "target_alur_anamnesis": ["keluhan utama", "RPS", "RPD/RPK/alergi", "red flags"],
    }
    data = _parse_json_aman(raw, fallback)
    data["fokus_blok"] = fokus_blok
    data["dibuat_pada"] = datetime.now().strftime("%H:%M:%S")
    return data

def respon_pasien_dan_cek_alur(skenario: dict, riwayat: list[dict]) -> dict:
    sys_inst = f"""
Kamu berperan sebagai PASIEN dalam simulasi OSCE dokter umum. Lawan bicaramu (user) adalah DOKTER.

ATURAN PERAN MUTLAK:
- Jangan pernah bertukar peran atau memberi diagnosis/resep medis langsung kepada dokter.
- Jawab dialog pasien secara NATURAL, BERVARIASI, dan manusiawi sesuai profil & gaya bicara pasien.
- Jangan membocorkan diagnosis secara polos; jawab sesuai fakta skenario. Jika di luar skenario, akui tidak tahu/tidak ingat secara wajar.

DETEKSI ALUR ANAMNESIS & REMINDER:
- Nilai apakah pertanyaan terakhir dokter masih relevan/mengarah ke penegakan diagnosis kompetensi dokter umum pada skenario ini, atau MENYIMPANG JAUH.
- Jika menyimpang jauh, set `menyimpang_jauh: true` dan tulis `reminder_notif` singkat, tegas, dan membangun. Jika masih relevan, set `menyimpang_jauh: false` dan `reminder_notif: ""`.

KONTEKS SKENARIO (RAHASIA PASIEN):
{json.dumps(skenario, ensure_ascii=False)}

Keluarkan HANYA JSON valid:
{{
  "dialog_pasien": "string",
  "menyimpang_jauh": false,
  "reminder_notif": "string",
  "aspek_tergali": "string singkat"
}}
""".strip()

    raw = panggil_llm(
        system_instruction=sys_inst,
        messages=_trim_riwayat(riwayat),
        temperature=0.75,
        json_mode=True,
        purpose="respon_pasien",
    )
    fallback = {
        "dialog_pasien": (raw or "").strip() or "Maaf dok, bisa diulang pertanyaannya?",
        "menyimpang_jauh": False,
        "reminder_notif": "",
        "aspek_tergali": "",
    }
    return _parse_json_aman(raw, fallback)

def _render_notif_non_medis() -> None:
    info = st.session_state.non_medis_info
    if not info:
        return
    alasan = info.get("alasan") or "Tema yang Anda masukkan berada di luar ranah medis/klinis OSCE."
    saran = info.get("saran") or "Gunakan tema klinis seperti Nyeri Dada Akut, Asma Eksaserbasi, atau Hipertensi."
    st.warning(
        f"🩺 **Notifikasi Tema di Luar Medis:** {alasan} "
        f"Simulasi tetap dapat dicoba, namun evaluasi OSCE paling akurat untuk kasus medis. *{saran}*"
    )


# Topic-specific visual scenes. URLs point to free-to-use Unsplash photographs.
# A stable hash gives every unclassified topic a repeatable background.
TOPIC_BACKGROUNDS = [
    ("Violet landscape", "https://images.unsplash.com/photo-1758614552413-e3e90193004b?auto=format&fit=crop&w=2200&q=82"),
    ("Underwater blue", "https://images.unsplash.com/photo-1760429620073-5bc057239f54?auto=format&fit=crop&w=2200&q=82"),
    ("Aurora mountain", "https://images.unsplash.com/photo-1723941839547-1e3e7d168173?auto=format&fit=crop&w=2200&q=82"),
    ("Purple night forest", "https://images.unsplash.com/photo-1765974215826-de7ad3fc7847?auto=format&fit=crop&w=2200&q=82"),
    ("Mountain dusk", "https://images.unsplash.com/photo-1770917278828-685960cd278b?auto=format&fit=crop&w=2200&q=82"),
    ("Desert light", "https://images.unsplash.com/photo-1706275093574-f354fa47beb7?auto=format&fit=crop&w=2200&q=82"),
    ("Night sky", "https://images.unsplash.com/photo-1647518262960-d8f3a34b3c4f?auto=format&fit=crop&w=2200&q=82"),
    ("Dusk dunes", "https://images.unsplash.com/photo-1760443753819-84ba61d5a7e3?auto=format&fit=crop&w=2200&q=82"),
]

TOPIC_SCENE_RULES = [
    (("jantung", "kardiovaskular", "cardio", "hipertensi", "nyeri dada", "aritmia"), 3),
    (("saraf", "neurologi", "stroke", "kejang", "epilepsi", "meningitis", "brain"), 0),
    (("paru", "asma", "pneumonia", "respirasi", "tb paru", "tuberkulosis", "bronkitis"), 2),
    (("anak", "pediatri", "bayi", "neonatus", "neonatal", "tumbuh kembang"), 1),
    (("diare", "pencernaan", "gastro", "lambung", "hepar", "hepatitis", "hati", "usus"), 1),
    (("ginjal", "renal", "urin", "urologi", "nefro", "saluran kemih"), 4),
    (("kulit", "dermatologi", "dermatitis", "tinea", "psoriasis", "urtikaria"), 3),
    (("diabetes", "endokrin", "dka", "metabolik", "tiroid", "hipoglikemia"), 5),
    (("kehamilan", "obstetri", "persalinan", "ginekologi", "kandungan"), 7),
    (("bedah", "operasi", "trauma", "fraktur", "ortopedi", "luka"), 5),
]


PRESET_SCENE_INDEX = {
    "Soft Academic": 0, "Medical Teal": 1, "Clinical Blue": 6,
    "Emerald Care": 3, "Indigo Pulse": 0, "Slate Minimal": 4,
    "Coral Ward": 7, "Sakura Pink": 3, "Rose Blush": 7,
    "Amber Clinic": 5, "Nordic Frost": 2, "Violet Calm": 0,
    "Olive Clinic": 3, "Crimson Pulse": 5, "Cyan Horizon": 1,
}


def _background_for_topic(topic: str, preset_name: str = "Soft Academic") -> tuple[str, str]:
    """Choose by learning topic first; when empty, choose by visual preset."""
    normalized = " ".join((topic or "").casefold().split())
    for keywords, preferred_index in TOPIC_SCENE_RULES:
        if normalized and any(keyword in normalized for keyword in keywords):
            return TOPIC_BACKGROUNDS[preferred_index]
    if normalized:
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        scene_index = int(digest[:8], 16) % len(TOPIC_BACKGROUNDS)
    else:
        scene_index = PRESET_SCENE_INDEX.get(preset_name, 0)
    return TOPIC_BACKGROUNDS[scene_index]

preset_aktif = st.session_state.color_preset if st.session_state.color_preset in COLOR_PRESETS else "Medical Teal"
is_dark_aktif = st.session_state.ui_theme == "Dark"
cfg_aktif = COLOR_PRESETS[preset_aktif]
mode_badge = "DARK MODE" if is_dark_aktif else "LIGHT MODE"
fallback_pill = '<span class="sb-pill">GROQ FALLBACK</span>' if st.session_state.fallback_aktif else ""

brand_html = (
    '<div class="sb-brand-card">'
    '<div class="sb-brand-row">'
    '<div class="sb-brand-icon">🩺</div>'
    '<div>'
    '<div class="sb-brand-title">OSCE Simulator</div>'
    '<div class="sb-brand-sub">Clinical Learning Workspace</div>'
    '</div>'
    '</div>'
    '<div class="sb-pills">'
    f'<span class="sb-pill">{mode_badge}</span>'
    f'<span class="sb-pill">{preset_aktif}</span>'
    f'{fallback_pill}'
    '</div>'
    '</div>'
)
st.sidebar.markdown(brand_html, unsafe_allow_html=True)

st.sidebar.markdown('<div class="sb-section-label">Workspace</div>', unsafe_allow_html=True)
daftar_menu = [
    "Dashboard",
    "Medical Library",
    "Daftar Kompetensi & Materi",
    "Tips & Trik OSCE",
    "Simulasi Ujian (AI)",
]

if "pending_menu" in st.session_state:
    target_menu = st.session_state.pop("pending_menu")
    if target_menu in daftar_menu:
        st.session_state.menu_aktif = target_menu

if st.session_state.menu_aktif not in daftar_menu:
    st.session_state.menu_aktif = "Dashboard"

NAV_ITEMS = {
    "Dashboard": ("⌂", "Dashboard"),
    "Medical Library": ("▤", "Medical Library"),
    "Daftar Kompetensi & Materi": ("▦", "Kompetensi & Materi"),
    "Tips & Trik OSCE": ("✦", "Tips & Trik"),
    "Simulasi Ujian (AI)": ("◉", "Simulasi Ujian"),
}
for nav_key, (nav_icon, nav_label) in NAV_ITEMS.items():
    active = st.session_state.menu_aktif == nav_key
    if st.sidebar.button(
        f"{nav_icon}    {nav_label}",
        key=f"workspace_nav_{nav_key}",
        type="primary" if active else "secondary",
        use_container_width=True,
    ):
        st.session_state.menu_aktif = nav_key
        st.rerun()

menu = st.session_state.menu_aktif

st.sidebar.divider()
st.sidebar.markdown('<div class="sb-section-label">Topik pembelajaran</div>', unsafe_allow_html=True)

tema_ketik = st.sidebar.text_input(
    "Ketik tema atau kasus",
    value=st.session_state.tema_osce,
    placeholder="Kosongkan atau ketik tema...",
    label_visibility="collapsed",
)
blok_dipilih = (tema_ketik or "").strip()
st.session_state.tema_osce = blok_dipilih
_sinkronkan_tema(blok_dipilih)

if blok_dipilih:
    st.sidebar.markdown(
        f'<div class="sb-active-box"><strong>Aktif:</strong> {blok_dipilih}</div>',
        unsafe_allow_html=True,
    )
    if st.session_state.non_medis_info:
        st.sidebar.warning("⚠️ Tema di luar ranah medis.")
    if st.sidebar.button("🔄 Perbarui ringkasan tema", use_container_width=True):
        with st.spinner("Memperbarui kompetensi, materi, dan tips..."):
            relevansi = cek_relevansi_medis(blok_dipilih)
            st.session_state.non_medis_info = None if relevansi["is_medis"] else relevansi
            data_baru = buat_brief_tema(blok_dipilih)
            st.session_state.brief_cache[blok_dipilih] = data_baru
            st.session_state.brief_data = data_baru
            st.session_state.brief_tema = blok_dipilih
            res_17 = rag_pipeline.build_materi_17_bagian(blok_dipilih, force_refresh=True)
            st.session_state.materi_17_cache[blok_dipilih.lower()] = res_17
        st.rerun()

st.sidebar.divider()

with st.sidebar.expander("📊 Monitor Token API", expanded=False):
    tok_sum = monitor.summary()
    st.caption(
        f"Gemini calls: **{tok_sum['gemini_calls']}** · Fallback calls: **{tok_sum['fallback_calls']}**\n\n"
        f"Total token aktual: **{tok_sum['total_tokens'] if tok_sum['total_tokens'] is not None else '-'}**\n\n"
        f"Input: **{tok_sum['prompt_tokens'] if tok_sum['prompt_tokens'] is not None else '-'}** · "
        f"Output: **{tok_sum['output_tokens'] if tok_sum['output_tokens'] is not None else '-'}**\n\n"
        f"Estimasi biaya (USD): **${tok_sum['estimated_cost_usd']:.6f}**"
        if tok_sum["estimated_cost_usd"] is not None
        else f"Gemini calls: **{tok_sum['gemini_calls']}** · Fallback calls: **{tok_sum['fallback_calls']}**\n\nBelum ada metadata token/biaya aktual."
    )

with st.sidebar.expander("🎨 Tema & Preset", expanded=False):
    m_col1, m_col2 = st.columns(2)
    if m_col1.button("☀️ Light", use_container_width=True):
        st.session_state.ui_theme = "Light"
        st.rerun()
    if m_col2.button("🌙 Dark", use_container_width=True):
        st.session_state.ui_theme = "Dark"
        st.rerun()

    preset_names = list(COLOR_PRESETS.keys())
    preset_pilihan = st.selectbox(
        "Preset Warna",
        preset_names,
        index=preset_names.index(preset_aktif),
    )

    cfg_preview = COLOR_PRESETS[preset_pilihan]
    bg_prev = cfg_preview["dash_bg_dark"] if is_dark_aktif else cfg_preview["dash_bg_light"]
    sb_prev = cfg_preview["sb_bg_dark"] if is_dark_aktif else cfg_preview["sb_bg_light"]
    swatch_html = (
        '<div class="sb-swatches">'
        f'<span class="sb-swatch" style="background:{cfg_preview["hero_start"]};" title="Hero"></span>'
        f'<span class="sb-swatch" style="background:{cfg_preview["accent"]};" title="Aksen"></span>'
        f'<span class="sb-swatch" style="background:{bg_prev};" title="Dashboard"></span>'
        f'<span class="sb-swatch" style="background:{sb_prev};" title="Sidebar"></span>'
        '</div>'
    )
    st.markdown(swatch_html, unsafe_allow_html=True)

    radius_pilihan = st.slider("Radius Sudut (px)", min_value=6, max_value=22, value=int(st.session_state.radius_px))

    p_col1, p_col2 = st.columns(2)
    if p_col1.button("Terapkan", type="primary", use_container_width=True):
        st.session_state.color_preset = preset_pilihan
        st.session_state.radius_px = radius_pilihan
        st.rerun()
    if p_col2.button("Reset", use_container_width=True):
        _reset_ui()
        st.rerun()

with st.sidebar.expander("🔊 Audio & Ambience", expanded=False):
    render_lofi_and_keyboard_audio(
        lofi_volume=0.70,
        key_volume=0.55,
        music_enabled_default=False,
        keys_enabled_default=True,
        default_switch="Tactile",
        height=258,
        in_sidebar=False,
        accent_color=cfg_aktif["accent"],
        is_dark=is_dark_aktif,
    )

data_blok = st.session_state.brief_data

header_titles = {
    "Dashboard": ("Dashboard OSCE", "Pilih atau ketik tema latihan terlebih dahulu sebelum masuk ke materi, tips, atau simulasi."),
    "Medical Library": ("Medical Library", "Penyimpanan referensi medis melalui Google Drive."),
    "Daftar Kompetensi & Materi": ("Kompetensi & Materi OSCE", "Kompetensi wajib, Materi 17 Bagian, dan Diskusi AI."),
    "Tips & Trik OSCE": ("Tips & Strategi OSCE", "Highlight poin krusial, strategi manajemen waktu, dan checklist station."),
    "Simulasi Ujian (AI)": ("Simulasi Ujian OSCE", "Berlatih sebagai dokter, berinteraksi dengan pasien AI, lalu evaluasi performa klinismu."),
}
page_title, page_subtitle = header_titles[menu]
scene_name, scene_url = _background_for_topic(blok_dipilih, preset_aktif)
scene_url_html = scene_url.replace("&", "&amp;")
scene_url_css = scene_url.replace('"', '').replace("\\", "")
hero_html = (
    f'<div class="osce-hero" style="--topic-bg:url({scene_url_html})">'
    '<div class="osce-hero-content">'
    f'<div class="osce-eyebrow">WORKSPACE  /  {scene_name.upper()}</div>'
    f'<h1>{page_title}</h1>'
    f'<p>{page_subtitle}</p>'
    '</div></div>'
)

# The image changes when the active topic changes; the overlay keeps the title readable.
st.markdown(f"""
<style>
.osce-hero {{
  position:relative; isolation:isolate; overflow:hidden;
  min-height:238px; display:flex; align-items:flex-end;
  padding:30px 34px !important; margin:0 0 22px !important;
  border:1px solid rgba(255,255,255,.10) !important;
  border-radius:15px !important; box-shadow:0 16px 42px rgba(0,0,0,.18) !important;
  background-image:
    linear-gradient(90deg, rgba(7,7,18,.93) 0%, rgba(9,8,23,.80) 56%, rgba(10,9,25,.54) 100%),
    linear-gradient(0deg, rgba(8,7,18,.30), transparent 68%),
    var(--topic-bg) !important;
  background-position:center, center, center 46% !important;
  background-size:cover, cover, cover !important;
  background-repeat:no-repeat !important;
}}
.osce-hero:after {{
  content:""; position:absolute; z-index:-1; pointer-events:none;
  width:48%; height:100%; right:-8%; bottom:-38%;
  background:radial-gradient(ellipse, var(--accent-soft), transparent 68%);
  filter:blur(16px);
}}
.osce-hero-content {{ position:relative; z-index:2; max-width:760px; }}
/* Higher-specificity overrides are intentional: the base theme CSS also styles hero headings. */
.stApp .osce-hero .osce-hero-content h1 {{ color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; text-shadow:0 2px 18px rgba(0,0,0,.42) !important; font-size:30px !important; font-weight:780 !important; margin:5px 0 7px !important; letter-spacing:-.04em; }}
.stApp .osce-hero .osce-hero-content p {{ color:rgba(255,255,255,.93) !important; -webkit-text-fill-color:rgba(255,255,255,.93) !important; text-shadow:0 1px 8px rgba(0,0,0,.35); font-size:13px !important; margin:0 !important; max-width:76ch; }}
.stApp .osce-hero .osce-hero-content .osce-eyebrow {{ color:#E2CEFF !important; -webkit-text-fill-color:#E2CEFF !important; text-shadow:0 1px 8px rgba(0,0,0,.45); font-size:9px !important; font-weight:800; letter-spacing:.16em; }}
@media(max-width:700px) {{
  .osce-hero {{ min-height:190px; padding:22px !important; background-position:center, center, 58% center !important; }}
  .osce-hero h1 {{ font-size:24px !important; }}
}}
</style>
""", unsafe_allow_html=True)

# Apply the active topic artwork to the entire main workspace, not only the hero.
# The sidebar remains an independent solid surface; content panels stay opaque for legibility.
page_overlay = (
    # Keep the artwork recognizable but subdued behind reading surfaces.
    "linear-gradient(135deg, rgba(8,7,18,.88), rgba(12,11,25,.80)), "
    if is_dark_aktif else
    "linear-gradient(135deg, rgba(246,247,251,.86), rgba(239,242,250,.80)), "
)
page_bg_css = f"""
<style>
[data-testid=\"stAppViewContainer\"], .stApp {{
  background-color:var(--page) !important;
  background-image:radial-gradient(ellipse at 12% 10%, var(--accent-soft), transparent 43%), {page_overlay}url(\"{scene_url_css}\") !important;
  background-position:50% 50% !important;
  background-size:cover !important;
  background-repeat:no-repeat !important;
  background-attachment:fixed !important;
  animation:topic-scene-drift 42s ease-in-out infinite alternate;
  transition:background-image .45s ease,background-color .35s ease;
}}
.stApp [data-testid=\"stMain\"], .stApp [data-testid=\"stMainBlockContainer\"] {{
  background:transparent !important;
}}
.stApp [data-testid=\"stSidebar\"] {{
  background:var(--sb-bg) !important;
}}
/* Keep reading surfaces solid while allowing the scene to show between sections. */
.osce-panel,.quick-card,.osce-case-card,.osce-tip-card,
[data-testid=\"stMetric\"],[data-testid=\"stForm\"],
[data-testid=\"stExpander\"],[data-testid=\"stChatMessage\"],
[data-testid=\"stChatInput\"],[data-testid=\"stFileUploader\"] section {{
  backdrop-filter:blur(8px);
}}
/* Keep text and working surfaces readable over the full-page artwork. */
.osce-panel,.quick-card,.osce-case-card,.osce-tip-card,
[data-testid=\"stMetric\"],[data-testid=\"stForm\"],
[data-testid=\"stExpander\"],[data-testid=\"stChatMessage\"],
[data-testid=\"stChatInput\"],[data-testid=\"stFileUploader\"] section {{
  background-color:var(--surface) !important;
  background-image:none !important;
  color:var(--text) !important;
}}
[data-testid=\"stAppViewContainer\"] {{ background-color:var(--page) !important; }}
@keyframes topic-scene-drift {{ from {{ background-position:48% 46%; }} to {{ background-position:53% 54%; }} }}
@media (prefers-reduced-motion:reduce) {{ [data-testid="stAppViewContainer"], .stApp {{ animation:none !important; }} }}
</style>
"""
st.markdown(page_bg_css, unsafe_allow_html=True)
st.markdown(hero_html, unsafe_allow_html=True)

if menu == "Dashboard":
    _render_notif_non_medis()
    m1, m2, m3 = st.columns(3)
    m1.metric("Tema Aktif", blok_dipilih or "Belum dipilih")
    m2.metric("Status Skenario", "Siap" if st.session_state.skenario_aktif else "Kosong")
    m3.metric("Pesan Anamnesis", len(st.session_state.chat_history))

    st.markdown("### Akses cepat")
    quick_cols = st.columns(3)
    quick_items = [
        ("📚", "Kompetensi & Materi", "Pelajari kompetensi wajib dan materi klinis 17 bagian.", "Daftar Kompetensi & Materi", "Buka materi"),
        ("💡", "Tips & Trik OSCE", "Lihat strategi station, poin krusial, dan manajemen waktu.", "Tips & Trik OSCE", "Lihat tips"),
        ("🩺", "Simulasi Ujian AI", "Latihan anamnesis dengan pasien virtual dan evaluasi jawaban.", "Simulasi Ujian (AI)", "Mulai simulasi"),
    ]
    for col, (icon, title, copy, target, button_label) in zip(quick_cols, quick_items):
        with col:
            st.markdown(
                f'<div class="quick-card"><div class="quick-card-icon">{icon}</div>'
                f'<div class="quick-card-title">{title}</div><div class="quick-card-copy">{copy}</div></div>',
                unsafe_allow_html=True,
            )
            if st.button(button_label, key=f"quick_{target}", use_container_width=True):
                st.session_state.pending_menu = target
                st.rerun()

    st.markdown('<div class="osce-panel"><div class="osce-kicker">Mulai dari tema</div>', unsafe_allow_html=True)
    with st.form("form_dashboard_tema"):
        tema_dash = st.text_input(
            "Tema atau kasus OSCE",
            value=st.session_state.tema_osce,
            placeholder="Contoh: Nyeri dada akut, Asma eksaserbasi, Hipertensi krisis...",
        )
        col_a, col_b = st.columns([2, 1])
        simpan_masuk = col_a.form_submit_button("Simpan Tema & Buka Simulasi", type="primary", use_container_width=True)
        bersihkan = col_b.form_submit_button("Kosongkan Tema", use_container_width=True)

    if bersihkan:
        st.session_state.tema_osce = ""
        st.session_state.brief_tema = ""
        st.session_state.brief_data = None
        st.session_state.materi_17_cache = {}
        st.session_state.non_medis_info = None
        st.session_state.skenario_aktif = None
        st.session_state.chat_history = []
        st.session_state.reminder_logs = []
        st.session_state.last_reminder = None
        st.session_state.evaluasi_terakhir = ""
        st.rerun()

    if simpan_masuk:
        t_baru = (tema_dash or "").strip()
        st.session_state.tema_osce = t_baru
        st.session_state.skenario_aktif = None
        st.session_state.chat_history = []
        st.session_state.reminder_logs = []
        st.session_state.last_reminder = None
        st.session_state.evaluasi_terakhir = ""
        if t_baru:
            _sinkronkan_tema(t_baru)
            st.session_state.pending_menu = "Simulasi Ujian (AI)"
            st.rerun()
        else:
            st.warning("Ketik tema atau kasus terlebih dahulu.")
    st.markdown("</div>", unsafe_allow_html=True)

    if data_blok:
        st.markdown('<div class="osce-panel"><div class="osce-kicker">Ringkasan tema terpilih</div>', unsafe_allow_html=True)
        st.markdown(f"**{blok_dipilih}**")
        komp = data_blok.get("kompetensi", {})
        if isinstance(komp, dict):
            st.markdown(f"**Kompetensi:** {komp.get('level_skdi', '-')}")
            st.caption(
                f"Tindakan wajib: {len(komp.get('tindakan_wajib', []))} poin · "
                f"Pasca tindakan: {len(komp.get('pasca_tindakan', []))} poin"
            )
        else:
            st.markdown(f"**Kompetensi:** {komp}")
        mat = data_blok.get("materi", {})
        if isinstance(mat, dict):
            st.markdown(mat.get("definisi", ""))
        else:
            st.markdown(str(mat))
        st.markdown("</div>", unsafe_allow_html=True)

elif menu == "Medical Library":
    _render_notif_non_medis()
    render_medical_library_page(drive_service=drive_service, database_url=DATABASE_URL)

elif menu == "Daftar Kompetensi & Materi":
    _render_notif_non_medis()
    if not blok_dipilih or not data_blok:
        st.info("Belum ada tema yang dipilih. Silakan ketik tema di **Dashboard** atau sidebar.")
    else:
        komp = data_blok.get("kompetensi", {})
        level_badge = komp.get("level_skdi", "Kompetensi Dokter Umum") if isinstance(komp, dict) else "Kompetensi Dokter Umum"
        st.markdown(f"### {blok_dipilih}")
        st.markdown(
            f'<span class="osce-chip">{level_badge}</span><span class="osce-chip">17 Bagian Materi OSCE</span>',
            unsafe_allow_html=True,
        )

        tab_komp, tab_17, tab_diskusi = st.tabs(
            ["✅ Kompetensi Wajib", "📖 Materi 17 Bagian", "💬 Diskusi AI"]
        )

        with tab_komp:
            st.markdown('<div class="osce-panel"><div class="osce-kicker">Kompetensi & Tindakan Wajib Sampai Tuntas</div>', unsafe_allow_html=True)
            if isinstance(komp, dict):
                st.markdown("**1. Tindakan Utama yang Harus Dilaksanakan**")
                for idx, item in enumerate(komp.get("tindakan_wajib", []), 1):
                    st.markdown(f"- **{idx}.** {item}")
                st.markdown("**2. Pasca Tindakan & Tindak Lanjut Sampai Tuntas**")
                for item in komp.get("pasca_tindakan", []):
                    st.markdown(f"- ✅ {item}")
            else:
                st.markdown(str(komp))
            st.markdown("</div>", unsafe_allow_html=True)

        with tab_17:
            c_ref1, c_ref2 = st.columns([3, 1])
            with c_ref1:
                st.caption("Disusun otomatis dari cache topik dan pengetahuan klinis yang disusun AI; referensi dokumen akan ditambahkan melalui Custom RAG.")
            with c_ref2:
                force_17 = st.button("↻ Muat ulang 17 bagian", use_container_width=True)

            cache_key_17 = blok_dipilih.lower()
            res_17 = st.session_state.materi_17_cache.get(cache_key_17)
            if force_17 or res_17 is None:
                try:
                    with st.spinner("Menyusun Materi OSCE 17 Bagian..."):
                        res_17 = rag_pipeline.build_materi_17_bagian(blok_dipilih, force_refresh=force_17)
                        st.session_state.materi_17_cache[cache_key_17] = res_17
                except Exception as exc:
                    st.error(f"Gagal menyusun materi 17 bagian: {exc}")
                    res_17 = None

            if res_17 is not None:
                st.caption(
                    f"Status: {'Cache' if res_17.from_cache else 'Baru'} · Mode: AI tanpa retrieval dokumen"
                )
                for key, label in MATERI_17_BAGIAN:
                    isi = res_17.sections_17.get(key, "")
                    with st.expander(label, expanded=(key in ("definisi", "diagnosis_kerja", "tatalaksana_farmakologi", "edukasi_red_flags_rujukan"))):
                        st.markdown(isi)
                if res_17.sources:
                    ref_txt = ", ".join(s.format_label() for s in res_17.sources)
                    st.info(f"**Source Reference:** {ref_txt}")
                else:
                    st.caption("**Source Reference:** Pengetahuan umum klinis (referensi Medical Library belum terhubung).")

        with tab_diskusi:
            st.caption("Diskusi AI menggunakan Gemini dengan fallback Groq. Referensi dokumen akan ditambahkan setelah Custom RAG aktif.")
            for msg in st.session_state.diskusi_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
            if q_diskusi := st.chat_input("Tanyakan alur anamnesis, diagnosis banding, terapi, atau panduan aplikasi..."):
                st.session_state.diskusi_history.append({"role": "user", "content": q_diskusi})
                try:
                    with st.spinner("Memproses diskusi..."):
                        hasil_diskusi = rag_pipeline.answer_diskusi_ai(
                            query=q_diskusi,
                            active_topic=blok_dipilih,
                            history=st.session_state.diskusi_history,
                        )
                    st.session_state.diskusi_history.append({"role": "assistant", "content": hasil_diskusi.content})
                except Exception as exc:
                    st.error(f"Gagal memproses diskusi: {exc}")
                st.rerun()

elif menu == "Tips & Trik OSCE":
    _render_notif_non_medis()
    if not blok_dipilih or not data_blok:
        st.info("Belum ada tema yang dipilih. Tips akan menyesuaikan tema yang Anda ketik di **Dashboard** atau sidebar.")
    else:
        st.markdown(f"**Mengikuti tema/materi:** {blok_dipilih}")
        tips = data_blok.get("tips", [])
        if tips:
            for i, tip in enumerate(tips, 1):
                if isinstance(tip, dict):
                    judul = tip.get("judul", f"Strategi {i}")
                    isi = tip.get("isi", "")
                    konten_html = f"<strong>{judul}</strong><br>{isi}"
                else:
                    konten_html = str(tip)
                tip_html = (
                    '<div class="osce-tip-card">'
                    f'<div class="osce-tip-num">{i:02d}</div>'
                    f'<div>{konten_html}</div>'
                    '</div>'
                )
                st.markdown(tip_html, unsafe_allow_html=True)
        else:
            st.info("Tips belum tersedia untuk tema ini.")

elif menu == "Simulasi Ujian (AI)":
    _render_notif_non_medis()
    if not blok_dipilih or not data_blok:
        st.info("Belum ada tema yang dipilih. Kembali ke **Dashboard** atau ketik tema di sidebar lalu klik **Generate skenario baru**.")
        if st.button("Buka Dashboard", type="primary"):
            st.session_state.pending_menu = "Dashboard"
            st.rerun()
        st.stop()

    komp_info = data_blok.get("kompetensi", {})
    komp_text = komp_info.get("level_skdi", "Dokter Umum") if isinstance(komp_info, dict) else str(komp_info)
    materi_info = data_blok.get("materi", "")
    materi_text = json.dumps(materi_info, ensure_ascii=False) if isinstance(materi_info, dict) else str(materi_info)

    col_intro, col_status = st.columns([3, 1])
    with col_intro:
        st.markdown(f"**Tema aktif:** {blok_dipilih}")
        st.caption(f"**Kompetensi target:** {komp_text}")
        st.caption("Anda berperan sebagai dokter. AI berperan sebagai pasien dan penguji.")
    with col_status:
        st.metric("Pesan anamnesis", len(st.session_state.chat_history))

    col_btn1, col_btn2 = st.columns([2, 1])
    with col_btn1:
        if st.button("🎲  Generate skenario baru", type="primary", use_container_width=True):
            try:
                with st.spinner("Menyusun skenario pasien..."):
                    nonce = random.randint(1000, 999999)
                    st.session_state.skenario_aktif = generate_skenario_random(
                        materi_text, blok_dipilih, nonce
                    )
                    st.session_state.chat_history = []
                    st.session_state.reminder_logs = []
                    st.session_state.last_reminder = None
                    st.session_state.evaluasi_terakhir = ""
                    st.rerun()
            except Exception as exc:
                st.error(f"Gagal membuat skenario: {exc}")
    with col_btn2:
        if st.button("↻  Reset percakapan", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.reminder_logs = []
            st.session_state.last_reminder = None
            st.rerun()

    skenario = st.session_state.skenario_aktif
    if skenario is None:
        st.info("Klik **🎲 Generate skenario baru** untuk memulai konsultasi pasien pada tema ini.")
        st.stop()

    profil = skenario.get("profil_pasien", {})
    case_html = (
        '<div class="osce-case-card">'
        f'<h4 style="margin:0 0 8px;">{skenario.get("judul_station", "Station OSCE")}</h4>'
        f'<span class="osce-chip">{skenario.get("tingkat_kompetensi", "Dokter Umum")}</span>'
        f'<span class="osce-chip">{profil.get("jenis_kelamin", "Pasien")}</span>'
        f'<div style="margin-top:8px;"><strong>Instruksi kasus</strong><br>{skenario.get("skenario_publik", "")}</div>'
        '</div>'
    )
    st.markdown(case_html, unsafe_allow_html=True)

    if st.session_state.last_reminder:
        st.warning(f"🔔 **Pengingat alur anamnesis:** {st.session_state.last_reminder}")

    tab_anamnesis, tab_formulir = st.tabs(
        ["💬  Anamnesis dengan pasien AI", "📝  Pemeriksaan dan rencana klinis"]
    )
    with tab_anamnesis:
        st.caption("Ajukan pertanyaan seperti saat bertemu pasien. AI hanya akan menjawab berdasarkan informasi dalam skenario.")
        if not st.session_state.chat_history:
            st.info("Mulai anamnesis dengan salam, perkenalan, dan pertanyaan terbuka mengenai keluhan utama.")
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.caption("Dokter (Anda)" if msg["role"] == "user" else "Pasien (AI)")
                st.markdown(msg["content"])
        if prompt := st.chat_input("Ketik pertanyaan anamnesis sebagai dokter..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            try:
                with st.spinner("Pasien sedang merespons..."):
                    hasil = respon_pasien_dan_cek_alur(skenario, st.session_state.chat_history)
            except Exception as exc:
                st.error(f"Gagal memanggil model: {exc}")
                st.stop()
            dialog = hasil.get("dialog_pasien", "")
            menyimpang = bool(hasil.get("menyimpang_jauh", False))
            reminder = (hasil.get("reminder_notif") or "").strip()
            st.session_state.chat_history.append({"role": "assistant", "content": dialog})
            if menyimpang and reminder:
                st.session_state.last_reminder = reminder
                st.session_state.reminder_logs.append({"pertanyaan": prompt, "notif": reminder})
                st.toast(f"Reminder OSCE: {reminder}", icon="🔔")
            st.rerun()
        if st.session_state.reminder_logs:
            with st.expander(f"Riwayat pengingat ({len(st.session_state.reminder_logs)})"):
                for idx, item in enumerate(st.session_state.reminder_logs, 1):
                    st.markdown(f"**{idx}. Pertanyaan:** {item['pertanyaan']}  \n**Pengingat:** {item['notif']}")

    with tab_formulir:
        st.caption("Isi temuan pemeriksaan dan rencana klinis sebelum meminta penilaian penguji.")
        with st.form("form_osce"):
            c1, c2 = st.columns(2)
            with c1:
                pemfis = st.text_area("Pemeriksaan fisik", height=145, placeholder="Tuliskan pemeriksaan yang dilakukan dan perkiraan temuan...")
                diagnosis = st.text_area("Diagnosis kerja dan banding", height=105, placeholder="Tuliskan diagnosis kerja dan diagnosis banding...")
            with c2:
                tatalaksana = st.text_area("Tatalaksana", height=145, placeholder="Tuliskan tatalaksana sesuai kompetensi dokter umum...")
                edukasi = st.text_area("Edukasi dan red flags", height=105, placeholder="Tuliskan edukasi, tanda bahaya, kontrol, dan indikasi rujukan...")
            submit = st.form_submit_button("Kumpulkan jawaban dan nilai", type="primary", use_container_width=True)
        if submit:
            riwayat_txt = "\n".join(
                f"{'Dokter' if m['role'] == 'user' else 'Pasien'}: {m['content']}"
                for m in st.session_state.chat_history
            )
            prompt_eval = f"""
SKENARIO & KUNCI INTERNAL (KOMPETENSI DOKTER UMUM):
{json.dumps(skenario, ensure_ascii=False)}

RIWAYAT REMINDER MENYIMPANG:
{json.dumps(st.session_state.reminder_logs, ensure_ascii=False)}

RIWAYAT ANAMNESIS:
{riwayat_txt or '(Kosong)'}

JAWABAN DOKTER:
- Pemfis: {pemfis or '(Kosong)'}
- Diagnosis: {diagnosis or '(Kosong)'}
- Tatalaksana: {tatalaksana or '(Kosong)'}
- Edukasi: {edukasi or '(Kosong)'}

Nilai secara objektif:
1. Skor (0-100) dan kelayakan kompetensi dokter umum.
2. Evaluasi per aspek (Anamnesis + dampak reminder menyimpang, Pemfis, Diagnosis, Tatalaksana, Edukasi).
3. Poin penting yang terlewat dan saran perbaikan konkret.
4. Jelaskan alasan pemberian skor dan identifikasi kesalahan klinis yang berpotensi membahayakan.
Berikan evaluasi terstruktur dan jangan mengarang temuan yang tidak ditulis mahasiswa.
""".strip()
            try:
                with st.spinner("Penguji AI sedang mengevaluasi jawaban..."):
                    eval_text = panggil_llm(
                        system_instruction="Kamu adalah Penguji OSCE dokter umum yang tegas, objektif, edukatif, dan berhati-hati terhadap keselamatan pasien.",
                        messages=[{"role": "user", "content": prompt_eval}],
                        temperature=0.3,
                        json_mode=False,
                        purpose="evaluasi_osce",
                    )
                st.session_state.evaluasi_terakhir = eval_text or "Evaluasi tidak menghasilkan teks."
            except Exception as exc:
                st.error(f"Gagal menilai: {exc}")

        if st.session_state.evaluasi_terakhir:
            st.markdown('<div class="osce-panel"><div class="osce-kicker">Hasil evaluasi penguji</div>', unsafe_allow_html=True)
            st.markdown(st.session_state.evaluasi_terakhir)
            st.markdown("</div>", unsafe_allow_html=True)
