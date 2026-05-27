# -*- coding: utf-8 -*-
"""Shared CSS theme for all dashboard pages — Sri Lankan Airlines inspired"""

AIRLINE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global ────────────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    color: #0C2340 !important;
}
.stApp { background-color: #F4F8FC !important; }

/* ── Sidebar ───────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C2340 0%, #003580 100%) !important;
}
section[data-testid="stSidebar"] * { color: #FFFFFF !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15) !important; }

/* ── Page Title ────────────────────────────────────────────────────────── */
.page-title {
    font-size: 2rem; font-weight: 800; color: #0C2340 !important;
    margin-bottom: 4px;
}
.page-sub {
    color: #5A7394 !important; margin-bottom: 24px; font-size: 0.95rem;
}

/* ── Section Headers ───────────────────────────────────────────────────── */
.section-hdr {
    font-size: 0.95rem; font-weight: 700; color: #0C2340 !important;
    background: #E8F0FA; padding: 8px 14px; border-radius: 8px;
    margin: 18px 0 10px 0; border-left: 4px solid #003580;
}

/* ── Stat Cards ────────────────────────────────────────────────────────── */
.stat-box {
    background: #FFFFFF; border-radius: 12px; padding: 18px 16px;
    text-align: center; box-shadow: 0 2px 10px rgba(12,35,64,0.06);
    border-top: 3px solid;
}
.stat-val { font-size: 1.9rem; font-weight: 800; }
.stat-lbl {
    font-size: 0.78rem; color: #5A7394 !important; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.5px;
}

/* ── Result Boxes ──────────────────────────────────────────────────────── */
.result-box {
    border-radius: 16px; padding: 28px 32px; text-align: center; margin-top: 10px;
}
.result-sat {
    background: linear-gradient(135deg, #E8F5E9 0%, #C8E6C9 100%);
    border: 2px solid #27AE60;
}
.result-dis {
    background: linear-gradient(135deg, #FFF3E0 0%, #FFE0B2 100%);
    border: 2px solid #E67E22;
}
.result-label { font-size: 1.7rem; font-weight: 800; color: #0C2340 !important; }
.result-prob  { font-size: 1rem; color: #5A7394 !important; margin-top: 6px; }

/* ── Confidence Badges ─────────────────────────────────────────────────── */
.conf-badge-high {
    background: #E8F5E9; color: #1B5E20 !important;
    padding: 5px 14px; border-radius: 20px; font-weight: 700;
}
.conf-badge-medium {
    background: #FFF8E1; color: #F57F17 !important;
    padding: 5px 14px; border-radius: 20px; font-weight: 700;
}
.conf-badge-low {
    background: #FFF3E0; color: #BF360C !important;
    padding: 5px 14px; border-radius: 20px; font-weight: 700;
}

/* ── Plot Title ────────────────────────────────────────────────────────── */
.plot-title {
    font-size: 1.15rem; font-weight: 700; color: #0C2340 !important;
    margin: 16px 0 6px 0;
}
.insight {
    background: #FFFFFF; border-left: 4px solid #003580;
    border-radius: 8px; padding: 12px 16px; margin: 6px 0 18px 0;
    font-size: 0.9rem; color: #0C2340 !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}

/* ── Winner Badge ──────────────────────────────────────────────────────── */
.winner-badge {
    background: linear-gradient(135deg, #E8F0FA 0%, #D6E4F0 100%);
    color: #003580 !important;
    padding: 12px 20px; border-radius: 12px; font-weight: 700;
    font-size: 1.05rem; text-align: center;
    border: 2px solid #003580; margin-bottom: 20px;
}

/* ── Factor row ────────────────────────────────────────────────────────── */
.factor-row {
    display: flex; justify-content: space-between;
    padding: 7px 12px; border-radius: 8px;
    background: #FFFFFF; margin: 4px 0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.factor-row span { color: #0C2340 !important; }

/* ── Ready card ────────────────────────────────────────────────────────── */
.ready-card {
    background: #FFFFFF; border-radius: 14px; padding: 40px;
    text-align: center; margin-top: 10px;
    box-shadow: 0 2px 12px rgba(12,35,64,0.06);
    border: 1px solid #D6E4F0;
}

/* ── Data frames ───────────────────────────────────────────────────────── */
.stDataFrame { background: #FFFFFF !important; border-radius: 8px; }

/* ── Fix Streamlit default elements ────────────────────────────────────── */
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
    color: #0C2340 !important;
}
.stMarkdown p, .stMarkdown li, .stMarkdown td, .stMarkdown th {
    color: #0C2340 !important;
}
.stAlert p { color: #0C2340 !important; }
</style>
"""
