"""
components/style.py
Feuille de style CSS injectée dans Streamlit.
"""

GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&family=Playfair+Display:wght@700;800&display=swap');

/* ── Reset & base ─────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'DM Sans', system-ui, sans-serif;
    color: #111111;
    background: #ffffff;
}

/* ── Sidebar ──────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 2px solid #111111;
    padding-top: 0;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 0;
}

/* ── Main container ────────────────────────────────────────────── */
.main .block-container {
    background: #ffffff;
    max-width: 1200px;
    padding: 2rem 2.5rem;
}

/* ── Typography ────────────────────────────────────────────────── */
h1 {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    color: #111111 !important;
    letter-spacing: -0.5px;
    line-height: 1.2;
}
h2 {
    font-family: 'DM Sans', system-ui, sans-serif !important;
    font-size: 1.15rem !important;
    font-weight: 700 !important;
    color: #111111 !important;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}
h3 {
    font-family: 'DM Sans', system-ui, sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    color: #111111 !important;
    letter-spacing: 0.5px;
}

/* ── Cards ─────────────────────────────────────────────────────── */
.ag-card {
    background: #ffffff;
    border: 1.5px solid #e0e0e0;
    border-radius: 0;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.ag-card-dark {
    background: #111111;
    color: #ffffff;
    border-radius: 0;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.ag-card-accent {
    background: #f7f7f7;
    border-left: 3px solid #111111;
    border-radius: 0;
    padding: 16px 20px;
    margin-bottom: 12px;
}

/* ── Section labels ────────────────────────────────────────────── */
.ag-label {
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #111111;
    border-bottom: 2px solid #111111;
    padding-bottom: 3px;
    margin-bottom: 14px;
}

/* ── KPI grid ──────────────────────────────────────────────────── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 1px;
    background: #111111;
    border: 1.5px solid #111111;
    margin-bottom: 24px;
}
.kpi-cell {
    background: #ffffff;
    padding: 18px 16px;
    text-align: center;
}
.kpi-val  { font-size: 22px; font-weight: 700; font-family: 'DM Mono', monospace; }
.kpi-lbl  { font-size: 9px; font-weight: 600; letter-spacing: 1.8px;
             text-transform: uppercase; color: #666666; margin-top: 4px; }

/* ── Result banners ────────────────────────────────────────────── */
.res-sain   { border: 2px solid #111111; background:#f9f9f9; padding:18px 22px; }
.res-maladie{ border: 2px solid #111111; background:#ffffff;  padding:18px 22px; }
.res-anomalie{border: 2px solid #555555; background:#f5f5f5; padding:18px 22px; }
.res-inexpl { border: 2px solid #aaaaaa; background:#fafafa; padding:18px 22px; }
.res-title  { font-size: 18px; font-weight: 700; margin-bottom: 8px; letter-spacing: -0.3px; }
.res-detail { font-size: 13px; color: #333333; line-height: 1.8; }

/* ── Metric inline table ───────────────────────────────────────── */
.metrics-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-family: 'DM Mono', monospace;
}
.metrics-table td {
    padding: 6px 10px;
    border-bottom: 1px solid #eeeeee;
}
.metrics-table tr:last-child td { border-bottom: none; }
.metrics-table .col-key   { color: #777777; width: 55%; }
.metrics-table .col-val   { font-weight: 600; color: #111111; }

/* ── Confidence bar ────────────────────────────────────────────── */
.conf-bar-bg {
    height: 6px; background: #eeeeee; border-radius: 0;
    margin: 6px 0 14px 0;
}
.conf-bar-fill {
    height: 6px; background: #111111; border-radius: 0;
    transition: width 0.4s ease;
}

/* ── Buttons ───────────────────────────────────────────────────── */
.stButton > button {
    background: #111111;
    color: #ffffff;
    border: none;
    border-radius: 0;
    font-family: 'DM Sans', sans-serif;
    font-weight: 600;
    font-size: 13px;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding: 12px 28px;
    cursor: pointer;
    transition: background 0.2s;
}
.stButton > button:hover { background: #333333; }

/* ── Streamlit misc ────────────────────────────────────────────── */
.stRadio > label  { font-size: 12px !important; font-weight: 600 !important;
                     letter-spacing: 0.8px; text-transform: uppercase; }
.stSlider label   { font-size: 12px !important; font-weight: 600 !important; }
.stCheckbox label { font-size: 12px !important; }
hr { border-color: #e0e0e0; margin: 1.5rem 0; }

/* Hide streamlit branding */
#MainMenu, footer { visibility: hidden; }

/* ── File uploader ─────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed #cccccc;
    border-radius: 0;
    padding: 10px;
}

/* ── Divider line accent ───────────────────────────────────────── */
.ag-divider {
    width: 40px;
    height: 3px;
    background: #111111;
    margin: 8px 0 18px 0;
}

/* ── Tabs ──────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    border-bottom: 2px solid #111111;
}
.stTabs [data-baseweb="tab"] {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    padding: 10px 20px;
    background: #ffffff;
    border: none;
    color: #666666;
}
.stTabs [aria-selected="true"] {
    background: #111111 !important;
    color: #ffffff !important;
}

/* ── Status pills ──────────────────────────────────────────────── */
.pill {
    display: inline-block;
    padding: 3px 10px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.pill-ok   { background:#111111; color:#ffffff; }
.pill-warn { background:#555555; color:#ffffff; }
.pill-err  { background:#111111; color:#ffffff; border: 1px solid #111; }
.pill-grey { background:#eeeeee; color:#333333; }
</style>
"""


# ── Status config ─────────────────────────────────────────────────────────────

STATUS_CONFIG = {
    "SAIN": {
        "cls":   "res-sain",
        "label": "Plante saine",
        "pill":  "pill-ok",
        "color": "#111111",
    },
    "MALADIE": {
        "cls":   "res-maladie",
        "label": "Maladie identifiee",
        "pill":  "pill-err",
        "color": "#111111",
    },
    "ANOMALIE": {
        "cls":   "res-anomalie",
        "label": "Anomalie detectee",
        "pill":  "pill-warn",
        "color": "#444444",
    },
    "PHOTO_INEXPLOITABLE": {
        "cls":   "res-inexpl",
        "label": "Photo inexploitable",
        "pill":  "pill-grey",
        "color": "#777777",
    },
}