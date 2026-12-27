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
from google_drive_service import DriveMappingEntry, DriveStateStore, GoogleDriveService
from medical_library import render_medical_library_page
from rag_pipeline import MATERI_17_BAGIAN, RagOscePipeline
from token_monitor import TokenMonitor

try:
    from ragflow_service import RagflowService  # type: ignore
except Exception:
    RagflowService = None  # type: ignore

# Load .env dari folder proyek
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)


def _get_secret(key: str, default: str = "") -> str:
    val = (os.getenv(key) or "").strip()
    if val:
        return val
    try:
        return str(st.secrets.get(key, default) or "").strip()
    except Exception:
        return default


API_KEY = _get_secret("GEMINI_API_KEY")
raw_model = _get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite")
MODEL_NAME = raw_model.removeprefix("models/") or "gemini-3.5-flash-lite"
if "2.5" in MODEL_NAME:
    MODEL_NAME = "gemini-3.5-flash-lite"

# Model ditentukan dari .env / Secrets, bukan dari tampilan sidebar.
MODEL_ACTIVE = MODEL_NAME

GROQ_API_KEY = _get_secret("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = _get_secret("GROQ_MODEL", "llama-3.3-70b-versatile")

RAGFLOW_BASE_URL = _get_secret("RAGFLOW_BASE_URL")
RAGFLOW_API_KEY = _get_secret("RAGFLOW_API_KEY")
RAGFLOW_DATASET_ID = _get_secret("RAGFLOW_DATASET_ID")

GOOGLE_OAUTH_CLIENT_ID = _get_secret("GOOGLE_OAUTH_CLIENT_ID")
GOOGLE_OAUTH_CLIENT_SECRET = _get_secret("GOOGLE_OAUTH_CLIENT_SECRET")
GOOGLE_OAUTH_REDIRECT_URI = _get_secret("GOOGLE_OAUTH_REDIRECT_URI")

st.set_page_config(page_title="OSCE Simulator | Medical Learning", page_icon="🩺", layout="wide")

if not API_KEY and not GROQ_API_KEY:
    st.error("GEMINI_API_KEY atau GROQ_API_KEY belum ditemukan di file `.env` atau Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=API_KEY) if API_KEY else None

drive_service = GoogleDriveService(
    client_id=GOOGLE_OAUTH_CLIENT_ID,
    client_secret=GOOGLE_OAUTH_CLIENT_SECRET,
    redirect_uri=GOOGLE_OAUTH_REDIRECT_URI,
    default_folder_name="OSCE Medical Library",
    store=DriveStateStore(fallback_path=BASE_DIR / ".state" / "drive_ragflow_map.json"),
)

ragflow_service = None
if RagflowService is not None and RAGFLOW_BASE_URL and RAGFLOW_API_KEY:
    try:
        ragflow_service = RagflowService(base_url=RAGFLOW_BASE_URL, api_key=RAGFLOW_API_KEY)
    except Exception:
        ragflow_service = None

COLOR_PRESETS = {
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
    "ui_theme": "Dark",
    "color_preset": "Medical Teal",
    "radius_px": 12,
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


def _reset_ui() -> None:
    for k, v in DEFAULT_UI.items():
        st.session_state[k] = v


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    bersih = (hex_color or "#159A98").lstrip("#")
    if len(bersih) != 6:
        bersih = "159A98"
    r, g, b = int(bersih[0:2], 16), int(bersih[2:4], 16), int(bersih[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _build_theme_css() -> str:
    is_dark = st.session_state.ui_theme == "Dark"
    preset_name = st.session_state.color_preset if st.session_state.color_preset in COLOR_PRESETS else "Medical Teal"
    cfg = COLOR_PRESETS[preset_name]

    accent = cfg["accent"]
    hero_start = cfg["hero_start"]
    hero_end = cfg["hero_end"]
    dash_bg = cfg["dash_bg_dark"] if is_dark else cfg["dash_bg_light"]
    dash_surface = cfg["dash_surface_dark"] if is_dark else cfg["dash_surface_light"]
    sb_bg = cfg["sb_bg_dark"] if is_dark else cfg["sb_bg_light"]
    sb_active_bg = cfg["sb_active_dark"] if is_dark else cfg["sb_active_light"]

    text = "#E6EFF6" if is_dark else "#1F3344"
    heading = "#F2F8FC" if is_dark else "#12293E"
    muted = "#9BB0C1" if is_dark else "#5E7385"
    sb_text = "#E2ECF4" if is_dark else "#1B3142"
    chip_fg = "#F9A8D4" if (is_dark and "Pink" in preset_name) else ("#7CE5DC" if is_dark else accent)

    sb_border = _hex_to_rgba(accent, 0.28 if is_dark else 0.18)
    line = _hex_to_rgba(accent, 0.26 if is_dark else 0.16)
    header_bg = _hex_to_rgba(dash_bg, 0.92)
    shadow = "0 10px 26px rgba(0,0,0,.26)" if is_dark else "0 10px 26px rgba(18,41,62,.06)"
    chip_bg = _hex_to_rgba(accent, 0.22 if is_dark else 0.13)
    accent_soft = _hex_to_rgba(accent, 0.16 if is_dark else 0.09)
    user_msg_bg = _hex_to_rgba(accent, 0.16 if is_dark else 0.08)
    radius_px = int(st.session_state.radius_px)

    font_heading = '"Plus Jakarta Sans", "Inter", "Segoe UI", system-ui, -apple-system, sans-serif'
    font_body = '"Inter", "Segoe UI", system-ui, -apple-system, sans-serif'

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root {{
  --page:{dash_bg}; --surface:{dash_surface}; --text:{text}; --muted:{muted};
  --line:{line}; --heading:{heading}; --accent:{accent}; --accent-soft:{accent_soft};
  --chip-bg:{chip_bg}; --chip-fg:{chip_fg}; --user-msg:{user_msg_bg};
  --sb-bg:{sb_bg}; --sb-text:{sb_text}; --sb-border:{sb_border}; --sb-active:{sb_active_bg};
  --radius:{radius_px}px; --shadow:{shadow};
  --font-heading:{font_heading}; --font-body:{font_body};
}}
.stApp {{
  background:radial-gradient(circle at top right, var(--accent-soft), transparent 42%), var(--page);
  color:var(--text);
  font-family:var(--font-body);
  font-size:15px;
  line-height:1.65;
  font-weight:400;
  -webkit-font-smoothing:antialiased;
}}
.stApp .stMarkdown, .stApp p, .stApp li, .stApp label,
.stApp button, .stApp input, .stApp textarea, .stApp table, .stApp th, .stApp td,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] button, [data-testid="stSidebar"] input {{
  font-family:var(--font-body);
}}
[data-testid="stHeader"] {{ background:{header_bg}; backdrop-filter:blur(8px); }}

[data-testid="stSidebar"] {{
  background:linear-gradient(180deg, var(--sb-bg) 0%, var(--sb-bg) 78%, var(--accent-soft) 100%) !important;
  border-right:1px solid var(--sb-border) !important;
}}
[data-testid="stSidebar"] > div:first-child {{ padding:1.1rem 0.95rem 1.75rem; }}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label, [data-testid="stSidebar"] .stMarkdown {{
  color:var(--sb-text) !important;
}}
[data-testid="stSidebar"] hr {{ border-color:var(--sb-border) !important; margin:0.85rem 0; }}
[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] [data-baseweb="select"] > div {{
  background:var(--surface) !important;
  color:var(--sb-text) !important;
  border:1px solid var(--sb-border) !important;
  border-radius:var(--radius) !important;
}}
[data-testid="stSidebar"] [data-testid="stExpander"] {{
  background:var(--surface) !important;
  border:1px solid var(--sb-border) !important;
  border-radius:calc(var(--radius) + 2px) !important;
  box-shadow:none;
  overflow:visible;
}}
[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {{
  padding:0.65rem 0.75rem 0.85rem !important;
  overflow:visible !important;
}}
[data-testid="stSidebar"] [data-testid="stIFrame"] {{
  width:100% !important;
  min-width:0 !important;
}}
[data-testid="stSidebar"] [data-testid="stIFrame"] > iframe {{
  width:100% !important;
  max-width:100% !important;
  display:block;
}}
[data-testid="stSidebar"] [data-baseweb="radio"] > div {{ gap:6px; }}
[data-testid="stSidebar"] [data-baseweb="radio"] label {{
  border:1px solid transparent;
  border-radius:calc(var(--radius) * 0.85);
  padding:9px 12px !important;
  transition:all .16s ease;
  background:transparent;
}}
[data-testid="stSidebar"] [data-baseweb="radio"] label:hover {{
  border-color:var(--sb-border);
  background:var(--accent-soft);
  transform:translateX(2px);
}}
[data-testid="stSidebar"] [data-baseweb="radio"] label:has(input:checked) {{
  background:var(--sb-active) !important;
  border-color:var(--accent) !important;
  box-shadow:inset 3px 0 0 var(--accent);
  font-weight:600;
}}

.sb-brand-card {{
  background:linear-gradient(135deg, {hero_start} 0%, {hero_end} 55%, {accent} 100%);
  border-radius:calc(var(--radius) + 4px);
  padding:15px 16px;
  color:#FFFFFF !important;
  box-shadow:0 10px 22px rgba(18,41,62,.18);
  margin-bottom:12px;
  border:1px solid rgba(255,255,255,.14);
}}
.sb-brand-row {{ display:flex; align-items:center; gap:12px; }}
.sb-brand-icon {{
  width:42px; height:42px; border-radius:12px; flex-shrink:0;
  background:rgba(255,255,255,.18);
  border:1px solid rgba(255,255,255,.22);
  display:flex; align-items:center; justify-content:center; font-size:21px;
}}
.sb-brand-title {{ font-family:var(--font-heading); font-size:16px; font-weight:700; color:#FFFFFF !important; line-height:1.15; letter-spacing:-.02em; }}
.sb-brand-sub {{ font-size:12px; font-weight:400; color:rgba(255,255,255,.88) !important; margin-top:2px; }}
.sb-pills {{ display:flex; gap:6px; flex-wrap:wrap; margin-top:11px; }}
.sb-pill {{
  font-size:10.5px; font-weight:600; letter-spacing:.04em;
  padding:3px 9px; border-radius:999px;
  background:rgba(255,255,255,.20); color:#FFFFFF !important;
}}
.sb-section-label {{
  font-family:var(--font-heading);
  font-size:11px; font-weight:700; letter-spacing:.09em;
  text-transform:uppercase; color:var(--muted) !important; margin:4px 0 7px;
}}
.sb-active-box {{
  background:var(--sb-active);
  border:1px solid var(--sb-border);
  border-left:3px solid var(--accent);
  border-radius:var(--radius);
  padding:10px 12px;
  margin:8px 0 10px;
  font-size:13px;
  line-height:1.5;
  color:var(--sb-text) !important;
}}
.sb-swatches {{ display:flex; gap:7px; align-items:center; margin:8px 0 10px; }}
.sb-swatch {{
  width:26px; height:26px; border-radius:8px;
  border:1px solid var(--sb-border);
  display:inline-flex; align-items:center; justify-content:center;
  font-size:11px; font-weight:600;
}}

.block-container {{ max-width:1420px; padding-top:1.75rem; padding-bottom:3rem; }}
h1,h2,h3,h4 {{ color:var(--heading) !important; letter-spacing:-.02em; font-family:var(--font-heading); font-weight:700; }}
p,li,label,.stMarkdown {{ color:var(--text); font-weight:400; }}

[data-testid="stMetric"] {{
  background:var(--surface);
  border:1px solid var(--line);
  border-top:3px solid var(--accent);
  border-radius:calc(var(--radius) + 4px);
  padding:16px 18px;
  box-shadow:var(--shadow);
}}
[data-testid="stMetricLabel"] {{ font-family:var(--font-heading); color:var(--muted) !important; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }}
[data-testid="stMetricValue"] {{ font-family:var(--font-heading); color:var(--heading) !important; font-weight:700; font-variant-numeric:tabular-nums; }}

.stButton > button, .stFormSubmitButton > button {{
  border-radius:var(--radius);
  border:1px solid var(--line);
  font-weight:500;
  min-height:2.7rem;
  background:var(--surface);
  color:var(--text);
  transition:all .15s ease;
}}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
  background:linear-gradient(135deg, {hero_end} 0%, {accent} 100%);
  border-color:var(--accent);
  color:#FFFFFF;
  font-weight:600;
  box-shadow:0 6px 16px var(--chip-bg);
}}
.stButton > button:hover {{ border-color:var(--accent); color:var(--accent); }}
.stButton > button[kind="primary"]:hover {{ color:#FFFFFF; filter:brightness(1.05); }}

.stTabs [data-baseweb="tab-list"] {{ gap:8px; border-bottom:1px solid var(--line); margin-bottom:12px; }}
.stTabs [data-baseweb="tab"] {{
  border-radius:var(--radius) var(--radius) 0 0;
  padding:10px 18px;
  color:var(--muted);
  background:transparent;
  font-weight:500;
}}
.stTabs [aria-selected="true"] {{
  color:var(--accent) !important;
  background:var(--accent-soft) !important;
  font-weight:600;
}}

[data-testid="stExpander"] {{
  border:1px solid var(--line);
  border-radius:var(--radius);
  background:var(--surface);
}}
[data-testid="stChatMessage"] {{
  border:1px solid var(--line);
  border-radius:calc(var(--radius) + 2px);
  padding:14px 16px;
  margin-bottom:8px;
  box-shadow:var(--shadow);
  font-size:14.5px;
  line-height:1.65;
}}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
  background:var(--user-msg);
  border-left:3px solid var(--accent);
}}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {{
  background:var(--surface);
}}
[data-testid="stChatInput"] {{ border-color:var(--line); border-radius:var(--radius); }}
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {{
  border-radius:var(--radius);
  background:var(--surface);
  color:var(--text);
  border-color:var(--line);
  font-size:14.5px;
}}
[data-testid="stCaptionContainer"] {{ color:var(--muted); font-size:13px; }}
hr {{ border-color:var(--line); }}

.osce-hero {{
  background:linear-gradient(115deg, {hero_start} 0%, {hero_end} 58%, {accent} 100%);
  padding:26px 30px;
  border-radius:calc(var(--radius) + 6px);
  color:#FFFFFF;
  margin:0 0 22px;
  box-shadow:0 14px 30px rgba(18,41,62,.16);
  border:1px solid rgba(255,255,255,.12);
}}
.osce-hero h1 {{ font-family:var(--font-heading); color:#FFFFFF !important; font-size:28px; margin:0 0 7px; font-weight:700; }}
.osce-hero p {{ font-family:var(--font-body); color:rgba(255,255,255,.92) !important; margin:0; font-size:14.5px; font-weight:400; max-width:74ch; }}
.osce-eyebrow {{ font-family:var(--font-heading); text-transform:uppercase; letter-spacing:.12em; font-size:11px; font-weight:600; color:rgba(255,255,255,.84) !important; margin-bottom:8px; }}
.osce-panel {{
  background:var(--surface);
  border:1px solid var(--line);
  border-radius:calc(var(--radius) + 4px);
  padding:20px 22px;
  box-shadow:var(--shadow);
  margin-bottom:16px;
}}
.osce-kicker {{ font-family:var(--font-heading); color:var(--muted) !important; font-size:11.5px; font-weight:700; text-transform:uppercase; letter-spacing:.08em; margin-bottom:8px; }}
.osce-chip {{
  display:inline-block;
  padding:5px 11px;
  border-radius:999px;
  background:var(--chip-bg);
  color:var(--chip-fg) !important;
  font-size:12px;
  font-weight:600;
  margin:2px 6px 6px 0;
  border:1px solid var(--line);
}}
.osce-tip-card {{
  background:var(--surface);
  border:1px solid var(--line);
  border-left:4px solid var(--accent);
  border-radius:var(--radius);
  padding:16px 18px;
  box-shadow:var(--shadow);
  margin-bottom:12px;
  display:flex;
  gap:14px;
  align-items:flex-start;
  line-height:1.65;
}}
.osce-tip-num {{
  font-family:var(--font-heading);
  background:var(--chip-bg);
  color:var(--chip-fg) !important;
  font-weight:700;
  font-size:13px;
  padding:6px 10px;
  border-radius:calc(var(--radius) * 0.75);
  flex-shrink:0;
  font-variant-numeric:tabular-nums;
}}
.osce-case-card {{
  background:var(--surface);
  border:1px solid var(--line);
  border-left:4px solid var(--accent);
  border-radius:calc(var(--radius) + 3px);
  padding:18px 22px;
  box-shadow:var(--shadow);
  margin:12px 0 16px;
  line-height:1.65;
}}
@media (max-width: 760px) {{
  .block-container {{ padding:1rem; }}
  .osce-hero {{ padding:20px; }}
  .osce-hero h1 {{ font-size:22px; }}
}}
</style>
"""


st.markdown(_build_theme_css(), unsafe_allow_html=True)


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


rag_pipeline = RagOscePipeline(
    llm_caller=panggil_llm,
    retriever=ragflow_service,
    dataset_id=RAGFLOW_DATASET_ID,
    top_k=4,
    similarity_threshold=0.2,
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


def _on_nav_change() -> None:
    st.session_state.menu_aktif = st.session_state.nav_radio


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


# --- NAVIGASI & SIDEBAR ---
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
    '<div class="sb-brand-sub">Medical Learning Platform</div>'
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

st.sidebar.markdown('<div class="sb-section-label">Navigasi</div>', unsafe_allow_html=True)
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
        st.session_state.nav_radio = target_menu

if st.session_state.menu_aktif not in daftar_menu:
    st.session_state.menu_aktif = "Dashboard"

if "nav_radio" not in st.session_state or st.session_state.nav_radio not in daftar_menu:
    st.session_state.nav_radio = st.session_state.menu_aktif

menu = st.sidebar.radio(
    "NAVIGASI",
    daftar_menu,
    key="nav_radio",
    label_visibility="collapsed",
    on_change=_on_nav_change,
    format_func=lambda x: {
        "Dashboard": "🏠  Dashboard",
        "Medical Library": "🗂️  Medical Library",
        "Daftar Kompetensi & Materi": "📚  Kompetensi & Materi",
        "Tips & Trik OSCE": "💡  Tips & Trik",
        "Simulasi Ujian (AI)": "🩺  Simulasi Ujian",
    }[x],
)
st.session_state.menu_aktif = menu

st.sidebar.divider()
st.sidebar.markdown('<div class="sb-section-label">Tema / Kasus OSCE</div>', unsafe_allow_html=True)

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

# --- HEADER HALAMAN ---
header_titles = {
    "Dashboard": ("Dashboard OSCE", "Pilih atau ketik tema latihan terlebih dahulu sebelum masuk ke materi, tips, atau simulasi."),
    "Medical Library": ("Medical Library", "Sinkronisasi Google Drive (OSCE Medical Library) ke RAGFlow dengan pemetaan incremental."),
    "Daftar Kompetensi & Materi": ("Kompetensi & Materi OSCE", "Kompetensi wajib, Materi 17 Bagian berbasis RAGFlow, dan Diskusi AI."),
    "Tips & Trik OSCE": ("Tips & Strategi OSCE", "Highlight poin krusial, strategi manajemen waktu, dan checklist station."),
    "Simulasi Ujian (AI)": ("Simulasi Ujian OSCE", "Berlatih sebagai dokter, berinteraksi dengan pasien AI, lalu evaluasi performa klinismu."),
}
page_title, page_subtitle = header_titles[menu]
hero_html = (
    '<div class="osce-hero">'
    '<div class="osce-eyebrow">MEDICAL LEARNING • OSCE PRACTICE</div>'
    f'<h1>{page_title}</h1>'
    f'<p>{page_subtitle}</p>'
    '</div>'
)
st.markdown(hero_html, unsafe_allow_html=True)

if menu == "Dashboard":
    _render_notif_non_medis()
    m1, m2, m3 = st.columns(3)
    m1.metric("Tema Aktif", blok_dipilih or "Belum dipilih")
    m2.metric("Status Skenario", "Siap" if st.session_state.skenario_aktif else "Kosong")
    m3.metric("Pesan Anamnesis", len(st.session_state.chat_history))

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
    rf_ok = bool(ragflow_service is not None)
    if rf_ok:
        rf_ok, rf_status = ragflow_service.check_connection()
    else:
        rf_status = "Terkonfigurasi (menunggu ragflow_service.py)" if (RAGFLOW_BASE_URL and RAGFLOW_API_KEY) else "Belum diatur"

    def _run_sync(folder_id: str, folder_name: str) -> tuple[dict[str, DriveMappingEntry], dict[str, Any]]:
        if ragflow_service is None or not RAGFLOW_DATASET_ID:
            raise RuntimeError("RAGFLOW_DATASET_ID atau modul ragflow_service.py belum siap untuk sinkronisasi.")
        mappings_out, report_obj = drive_service.sync_to_ragflow(
            access_token=st.session_state.get("gdrive_access_token", ""),
            folder_id=folder_id,
            folder_name=folder_name,
            dataset_id=RAGFLOW_DATASET_ID,
            ragflow_adapter=ragflow_service,
        )
        return mappings_out, {
            "uploaded": report_obj.uploaded,
            "updated": report_obj.updated,
            "skipped": report_obj.skipped,
            "deleted_or_disabled": report_obj.deleted_or_disabled,
            "errors": report_obj.errors,
        }

    render_medical_library_page(
        drive_service=drive_service,
        ragflow_connected=rf_ok,
        ragflow_status_text=rf_status,
        dataset_id=RAGFLOW_DATASET_ID,
        on_sync_now=_run_sync,
    )

elif menu == "Daftar Kompetensi & Materi":
    _render_notif_non_medis()
    if not blok_dipilih or not data_blok:
        st.info("Belum ada tema yang dipilih. Silakan ketik tema di **Dashboard** atau sidebar.")
    else:
        komp = data_blok.get("kompetensi", {})
        level_badge = komp.get("level_skdi", "Kompetensi Dokter Umum") if isinstance(komp, dict) else "Kompetensi Dokter Umum"
        st.markdown(f"### {blok_dipilih}")
        st.markdown(
            f'<span class="osce-chip">{level_badge}</span><span class="osce-chip">17 Bagian RAGFlow</span>',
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
                st.caption("Disusun otomatis dari cache topik dan maksimal 3-5 chunk RAGFlow (tanpa mengarang nomor halaman).")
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
                    f"Status: {'Cache' if res_17.from_cache else 'Baru'} · "
                    f"Retrieval RAGFlow: {'Aktif' if res_17.used_retrieval else 'Fallback umum'}"
                )
                for key, label in MATERI_17_BAGIAN:
                    isi = res_17.sections_17.get(key, "")
                    with st.expander(label, expanded=(key in ("definisi", "diagnosis_kerja", "tatalaksana_farmakologi", "edukasi_red_flags_rujukan"))):
                        st.markdown(isi)
                if res_17.sources:
                    ref_txt = ", ".join(s.format_label() for s in res_17.sources)
                    st.info(f"**Source Reference:** {ref_txt}")
                else:
                    st.caption("**Source Reference:** Pengetahuan umum klinis (tidak ada chunk RAGFlow yang cocok/tersedia).")

        with tab_diskusi:
            st.caption("Intent gate aktif: sapaan atau pertanyaan umum tidak memicu retrieval; pertanyaan klinis mengambil 3-5 chunk RAGFlow.")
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