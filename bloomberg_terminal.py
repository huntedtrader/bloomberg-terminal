"""
bloomberg_terminal.py
─────────────────────────────────────────────────────────────────────────────
Standalone Bloomberg Terminal — Streamlit app
  • Black background, amber/green/red, monospace font
  • Dense multi-panel layout (Security | GEX | Options Flow | Trade Setups)
  • Macro regime dashboard + ML analytics panel
  • Integrates: OpenFIGI · OpenBB · scikit-learn · trading system (optional)

Run:  streamlit run bloomberg_terminal.py --server.port 8889
─────────────────────────────────────────────────────────────────────────────
"""

import time, os, sys
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np

# ── Local modules ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bloomberg_data import (
    get_security_info, get_quote, get_gex, get_options_flow,
    get_macro, get_news, get_watchlist_bar, get_pca_grid,
    WATCHLIST, SECTORS, STATE_LABELS,
)
from bloomberg_charts import (
    fig_gex_profile, fig_options_flow, fig_ml_cluster,
    fig_macro_radar, fig_stress_gauge, fig_markov_heatmap,
    fig_watchlist_heatmap, fig_next_state_probs, fig_anomaly_timeline,
    fig_macro_multi,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config — MUST be first Streamlit call
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BLOOMBERG TERMINAL",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS — Full Bloomberg Terminal Theme
# ─────────────────────────────────────────────────────────────────────────────
BLOOMBERG_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;700&display=swap');

/* ═══ Base ═══ */
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: #000000 !important;
    color: #FFB000 !important;
    font-family: 'IBM Plex Mono', 'Courier New', monospace !important;
}
.block-container {
    padding: 0 12px 12px 12px !important;
    max-width: 100% !important;
}

/* ═══ Sidebar ═══ */
[data-testid="stSidebar"] {
    background-color: #060600 !important;
    border-right: 1px solid #FFB000 !important;
}
[data-testid="stSidebar"] * { color: #FFB000 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stRadio label { font-size: 11px !important; }

/* ═══ Panels ═══ */
.bb-panel {
    background: #0a0a00;
    border: 1px solid #2a2a00;
    border-top: 2px solid #FFB000;
    padding: 8px;
    margin-bottom: 6px;
}
.bb-panel-header {
    color: #FFB000;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    border-bottom: 1px solid #333300;
    padding-bottom: 4px;
    margin-bottom: 6px;
}
.bb-sub-header {
    color: #8B6914;
    font-size: 9px;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 2px;
}

/* ═══ Ticker Tape ═══ */
.ticker-tape-wrap {
    background: #0d0d00;
    border-top: 1px solid #FFB000;
    border-bottom: 1px solid #333300;
    overflow: hidden;
    white-space: nowrap;
    padding: 5px 0;
    position: relative;
}
.ticker-tape-inner {
    display: inline-block;
    animation: scroll-left 40s linear infinite;
}
@keyframes scroll-left {
    0%   { transform: translateX(100vw); }
    100% { transform: translateX(-100%); }
}
.tick-item { display: inline-block; margin: 0 24px; font-size: 12px; }
.tick-up   { color: #00FF41; }
.tick-dn   { color: #FF3131; }
.tick-neu  { color: #FFB000; }

/* ═══ Top bar ═══ */
.bb-topbar {
    background: #0d0d00;
    border-bottom: 2px solid #FFB000;
    padding: 6px 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    margin-bottom: 0;
}
.bb-logo { color: #FFB000; font-size: 15px; font-weight: 700; letter-spacing: 3px; }
.bb-status-live  { color: #00FF41; font-size: 10px; }
.bb-status-mock  { color: #FF8C00; font-size: 10px; }
.bb-fnkeys { color: #8B6914; font-size: 9px; letter-spacing: 1px; }

/* ═══ Metrics ═══ */
[data-testid="stMetric"] {
    background: #0a0a00 !important;
    border: 1px solid #2a2a00 !important;
    border-top: 2px solid #FFB000 !important;
    padding: 6px 10px !important;
    border-radius: 0 !important;
}
[data-testid="stMetricLabel"] p {
    color: #8B6914 !important;
    font-size: 9px !important;
    letter-spacing: 1px !important;
    font-family: 'IBM Plex Mono', monospace !important;
}
[data-testid="stMetricValue"] {
    color: #FFB000 !important;
    font-size: 18px !important;
    font-family: 'IBM Plex Mono', monospace !important;
}
[data-testid="stMetricDelta"] {
    font-size: 11px !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

/* ═══ Buttons ═══ */
.stButton > button {
    background: #1a1000 !important;
    color: #FFB000 !important;
    border: 1px solid #FFB000 !important;
    border-radius: 0 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 1px !important;
    padding: 4px 12px !important;
    width: 100% !important;
}
.stButton > button:hover {
    background: #FFB000 !important;
    color: #000 !important;
}

/* ═══ Selectbox / Radio ═══ */
.stSelectbox > div > div {
    background: #0d0d00 !important;
    color: #FFB000 !important;
    border: 1px solid #333300 !important;
    border-radius: 0 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 12px !important;
}

/* ═══ Tables / DataFrames ═══ */
.stDataFrame, .stDataFrame * {
    background-color: #000 !important;
    color: #FFB000 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    border-color: #2a2a00 !important;
}

/* ═══ Plotly charts ═══ */
.js-plotly-plot { border: 1px solid #2a2a00 !important; }

/* ═══ Dividers ═══ */
hr { border-color: #2a2a00 !important; }

/* ═══ Scrollbar ═══ */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: #000; }
::-webkit-scrollbar-thumb { background: #FFB000; }

/* ═══ Hide Streamlit chrome ═══ */
#MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stHeader"] {
    visibility: hidden !important;
    height: 0 !important;
}

/* ═══ Columns gap ═══ */
[data-testid="column"] { padding: 0 3px !important; }

/* ═══ Checkbox ═══ */
.stCheckbox label { color: #8B6914 !important; font-size: 11px !important; }

/* ═══ Warning / Info boxes ═══ */
.stAlert { background: #0a0a00 !important; border-color: #FFB000 !important; color: #FFB000 !important; }

/* ═══ Tabs ═══ */
.stTabs [role="tab"] {
    color: #8B6914 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 1px !important;
    background: #0a0a00 !important;
    border-radius: 0 !important;
}
.stTabs [aria-selected="true"] {
    color: #FFB000 !important;
    border-bottom: 2px solid #FFB000 !important;
    background: #1a1000 !important;
}
</style>
"""


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def color_val(v: float, positive_good: bool = True) -> str:
    """Return HTML-colored span for a numeric value."""
    clr = ("#00FF41" if v > 0 else "#FF3131") if positive_good else \
          ("#FF3131" if v > 0 else "#00FF41")
    sign = "+" if v > 0 else ""
    return f'<span style="color:{clr};font-weight:700">{sign}{v:.2f}</span>'


def state_badge(state: int) -> str:
    colors = {1: "#00FF41", 2: "#FFB000", 3: "#FF8C00", 4: "#FF3131"}
    clr = colors.get(state, "#FFB000")
    label = STATE_LABELS.get(state, f"STATE {state}")
    return (f'<span style="background:{clr};color:#000;font-weight:700;'
            f'padding:2px 6px;font-size:10px;letter-spacing:1px">'
            f'ST{state} {label}</span>')


def panel(title: str, content_fn, *args, **kwargs):
    st.markdown(f'<div class="bb-panel"><div class="bb-panel-header">■ {title}</div>',
                unsafe_allow_html=True)
    content_fn(*args, **kwargs)
    st.markdown('</div>', unsafe_allow_html=True)


def ticker_tape_html(items: list) -> str:
    parts = []
    for it in items:
        pct = it["change_pct"]
        cls = "tick-up" if pct > 0 else ("tick-dn" if pct < 0 else "tick-neu")
        sign = "▲" if pct > 0 else ("▼" if pct < 0 else "—")
        parts.append(
            f'<span class="tick-item">'
            f'<b>{it["ticker"]}</b> '
            f'<span class="{cls}">{it["price"]:.2f} {sign}{abs(pct):.2f}%</span>'
            f'</span>'
        )
    inner = "  ●  ".join(parts)
    return (f'<div class="ticker-tape-wrap">'
            f'<span class="ticker-tape-inner">{inner}</span>'
            f'</div>')


def flow_table_html(rows: list) -> str:
    hdr = ["TYPE", "STRIKE", "EXPIRY", "PREM", "VOL", "OI", "IV", "ΔDELTA", "SCORE"]
    th = "".join(f'<th style="color:#8B6914;font-size:9px;padding:2px 6px;'
                 f'border-bottom:1px solid #2a2a00;letter-spacing:1px">{h}</th>'
                 for h in hdr)
    rows_html = ""
    for r in rows[:15]:
        score = r.get("unusual_score", 0)
        t = r.get("option_type", "")
        clr = "#00FF41" if t == "CALL" else "#FF3131"
        score_clr = "#FF3131" if score > 0.7 else ("#FFB000" if score > 0.4 else "#444")
        flag = " ⚡" if score > 0.7 else ""
        cells = [
            f'<span style="color:{clr};font-weight:700">{t}{flag}</span>',
            f'{r.get("strike", 0):.0f}',
            r.get("expiry", "")[:10],
            f'${r.get("premium", 0):.2f}',
            f'{r.get("volume", 0):,}',
            f'{r.get("open_interest", 0):,}',
            f'{r.get("iv", 0):.1%}',
            f'{r.get("delta", 0):.2f}',
            f'<span style="color:{score_clr};font-weight:700">{score:.2f}</span>',
        ]
        td = "".join(f'<td style="padding:2px 6px;border-bottom:1px solid #111100;'
                     f'font-size:10px">{c}</td>' for c in cells)
        rows_html += f"<tr>{td}</tr>"

    return (f'<div style="overflow-x:auto">'
            f'<table style="width:100%;border-collapse:collapse;font-family:\'IBM Plex Mono\','
            f'Courier New,monospace">'
            f'<thead><tr>{th}</tr></thead>'
            f'<tbody>{rows_html}</tbody>'
            f'</table></div>')


def news_html(news_items: list, ticker: str) -> str:
    if not news_items:
        return f'<span style="color:#444;font-size:10px">No news for {ticker}</span>'
    out = ""
    for n in news_items[:3]:
        title = n.get("title", "")[:80]
        pub = n.get("published", "")[:16]
        out += (f'<div style="border-left:2px solid #FFB000;padding-left:8px;'
                f'margin-bottom:6px">'
                f'<span style="color:#FFB000;font-size:11px">{title}</span><br>'
                f'<span style="color:#8B6914;font-size:9px">{pub}</span>'
                f'</div>')
    return out


def setup_card_html(rank: int, ticker: str, strategy: str, score: float,
                    state: int, iv_rank: float, ev: float = 0.0) -> str:
    state_clr = {1: "#00FF41", 2: "#FFB000", 3: "#FF8C00", 4: "#FF3131"}.get(state, "#FFB000")
    score_clr = "#00FF41" if score >= 0.75 else ("#FFB000" if score >= 0.65 else "#FF3131")
    return (
        f'<div style="border:1px solid #2a2a00;border-left:3px solid {score_clr};'
        f'padding:6px 8px;margin-bottom:4px;background:#0a0a00">'
        f'<span style="color:#8B6914;font-size:9px">#{rank}</span> '
        f'<span style="color:#FFB000;font-weight:700;font-size:13px">{ticker}</span> '
        f'<span style="background:{state_clr};color:#000;font-size:9px;padding:1px 5px">'
        f'ST{state}</span><br>'
        f'<span style="color:#8B6914;font-size:10px">{strategy}</span><br>'
        f'<span style="color:{score_clr};font-weight:700">SCORE {score:.2f}</span>  '
        f'<span style="color:#444;font-size:10px">IV {iv_rank:.0%}</span>'
        f'</div>'
    )


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "ticker": "SPY",
        "last_refresh": 0.0,
        "auto_refresh": False,
        "refresh_interval": 30,
        "quote": None,
        "gex": None,
        "flow": None,
        "macro": None,
        "news": None,
        "watchlist": [],
        "pca_grid": None,
        "figi_info": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _load_data(ticker: str, force: bool = False):
    now = time.time()
    interval = st.session_state.get("refresh_interval", 30)
    stale = (now - st.session_state.last_refresh) > interval

    if not force and not stale and st.session_state.quote is not None:
        return

    with st.spinner("FETCHING MARKET DATA..."):
        st.session_state.quote    = get_quote(ticker)
        st.session_state.gex      = get_gex(ticker, st.session_state.quote)
        st.session_state.flow     = get_options_flow(ticker)
        st.session_state.macro    = get_macro()
        st.session_state.news     = get_news(ticker)
        st.session_state.watchlist = get_watchlist_bar()
        st.session_state.pca_grid  = get_pca_grid()
        st.session_state.figi_info = get_security_info(ticker)
        st.session_state.last_refresh = now


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown('<div style="font-size:14px;font-weight:700;letter-spacing:3px;'
                    'color:#FFB000;border-bottom:1px solid #FFB000;padding-bottom:8px;'
                    'margin-bottom:12px">■ BLOOMBERG TERMINAL</div>',
                    unsafe_allow_html=True)

        # Ticker select
        st.markdown('<div class="bb-sub-header">SECURITY</div>', unsafe_allow_html=True)
        ticker = st.selectbox("Select security", WATCHLIST,
                              index=WATCHLIST.index(st.session_state.ticker),
                              label_visibility="collapsed")
        if ticker != st.session_state.ticker:
            st.session_state.ticker = ticker
            st.session_state.quote = None

        # Refresh controls
        st.markdown('<hr style="border-color:#2a2a00">', unsafe_allow_html=True)
        st.markdown('<div class="bb-sub-header">REFRESH</div>', unsafe_allow_html=True)
        if st.button("⟳  REFRESH NOW"):
            _load_data(ticker, force=True)
            st.rerun()

        st.session_state.auto_refresh = st.checkbox(
            "AUTO-REFRESH", value=st.session_state.auto_refresh)
        st.session_state.refresh_interval = st.selectbox(
            "Refresh interval", [15, 30, 60, 120], index=1,
            format_func=lambda v: f"{v}s",
            label_visibility="collapsed",
        )

        # Status
        st.markdown('<hr style="border-color:#2a2a00">', unsafe_allow_html=True)
        q = st.session_state.quote
        is_mock = q.is_mock if q else True
        mode_html = ('<span class="bb-status-mock">● DEMO MODE</span>' if is_mock
                     else '<span class="bb-status-live">● LIVE DATA</span>')
        ts = datetime.fromtimestamp(st.session_state.last_refresh)
        st.markdown(f'{mode_html}<br>'
                    f'<span style="color:#8B6914;font-size:9px">'
                    f'LAST: {ts.strftime("%H:%M:%S")}</span>',
                    unsafe_allow_html=True)

        # Data sources
        st.markdown('<hr style="border-color:#2a2a00">', unsafe_allow_html=True)
        st.markdown('<div class="bb-sub-header">DATA SOURCES</div>', unsafe_allow_html=True)
        try:
            from openbb import obb
            obb_ok = True
        except ImportError:
            obb_ok = False
        try:
            import sklearn
            sk_ok = True
        except ImportError:
            sk_ok = False
        try:
            from market_data import get_market_snapshot
            ts_ok = True
        except ImportError:
            ts_ok = False

        def src_line(name, ok):
            clr = "#00FF41" if ok else "#444"
            sym = "●" if ok else "○"
            return f'<span style="color:{clr};font-size:10px">{sym} {name}</span>'

        st.markdown("<br>".join([
            src_line("OpenFIGI", True),
            src_line("OpenBB Platform", obb_ok),
            src_line("scikit-learn ML", sk_ok),
            src_line("Schwab / Trading Sys", ts_ok),
        ]), unsafe_allow_html=True)

        # FIGI info
        figi = st.session_state.figi_info
        if figi and figi.figi:
            st.markdown('<hr style="border-color:#2a2a00">', unsafe_allow_html=True)
            st.markdown('<div class="bb-sub-header">FIGI INFO</div>', unsafe_allow_html=True)
            st.markdown(
                f'<span style="color:#8B6914;font-size:9px">'
                f'FIGI: <span style="color:#FFB000">{figi.figi}</span><br>'
                f'NAME: {figi.name[:20]}<br>'
                f'EXCH: {figi.exchange}<br>'
                f'TYPE: {figi.security_type}</span>',
                unsafe_allow_html=True,
            )

    return ticker


# ─────────────────────────────────────────────────────────────────────────────
# Panels
# ─────────────────────────────────────────────────────────────────────────────
def render_security_monitor(quote, gex):
    """Left panel: price, key metrics, GEX state."""
    st.markdown('<div class="bb-panel"><div class="bb-panel-header">■ SECURITY MONITOR</div>',
                unsafe_allow_html=True)
    if not quote:
        st.warning("No data")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    # Price display
    chg_clr = "#00FF41" if quote.change_pct >= 0 else "#FF3131"
    sign = "▲" if quote.change_pct >= 0 else "▼"
    st.markdown(
        f'<div style="border-bottom:1px solid #2a2a00;padding-bottom:8px;margin-bottom:8px">'
        f'<div style="color:#8B6914;font-size:9px;letter-spacing:2px">{quote.ticker} US EQUITY</div>'
        f'<div style="color:#FFB000;font-size:28px;font-weight:700;line-height:1.1">'
        f'{quote.price:,.2f}</div>'
        f'<div style="color:{chg_clr};font-size:13px">'
        f'{sign} {abs(quote.change):.2f} ({abs(quote.change_pct):.2f}%)</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Key metrics grid
    metrics = [
        ("BID", f"{quote.bid:.2f}"),
        ("ASK", f"{quote.ask:.2f}"),
        ("HIGH", f"{quote.high:.2f}"),
        ("LOW",  f"{quote.low:.2f}"),
        ("OPEN", f"{quote.open_price:.2f}"),
        ("PREV", f"{quote.prev_close:.2f}"),
        ("VOL",  f"{quote.volume/1e6:.1f}M"),
        ("IV RK", f"{quote.iv_rank:.0%}"),
    ]
    rows = [metrics[i:i+2] for i in range(0, len(metrics), 2)]
    for row in rows:
        cols = st.columns(2)
        for col, (label, val) in zip(cols, row):
            with col:
                st.markdown(
                    f'<div style="background:#0d0d00;border:1px solid #1a1a00;'
                    f'padding:3px 6px;margin-bottom:2px">'
                    f'<div style="color:#8B6914;font-size:8px">{label}</div>'
                    f'<div style="color:#FFB000;font-size:12px;font-weight:700">{val}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # GEX state badge
    if gex:
        st.markdown('<div style="margin-top:6px">', unsafe_allow_html=True)
        st.markdown(state_badge(gex.gex_state), unsafe_allow_html=True)

        gex_clr = "#00FF41" if gex.total_gex > 0 else "#FF3131"
        gex_m = gex.total_gex / 1e9
        st.markdown(
            f'<div style="margin-top:6px;font-size:10px">'
            f'<span style="color:#8B6914">GEX</span> '
            f'<span style="color:{gex_clr};font-weight:700">'
            f'{"+" if gex.total_gex > 0 else ""}{gex_m:.2f}B</span><br>'
            f'<span style="color:#8B6914">G-FLIP</span> '
            f'<span style="color:#FFB000">{gex.gamma_flip:.2f}</span>  '
            f'<span style="color:#8B6914">MAX PAIN</span> '
            f'<span style="color:#FF8C00">{gex.max_pain:.2f}</span><br>'
            f'<span style="color:#8B6914">ML CLUSTER</span> '
            f'<span style="color:#00FFFF;font-weight:700">{gex.cluster_name}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_gex_panel(gex, quote):
    """Center panel: GEX chart + Markov heatmap tabs."""
    st.markdown('<div class="bb-panel"><div class="bb-panel-header">■ GEX PROFILE  |  MARKOV ENGINE</div>',
                unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["GEX PROFILE", "MARKOV MATRIX", "NEXT STATE"])
    with tab1:
        if gex and not gex.gex_by_strike.empty:
            fig = fig_gex_profile(gex.gex_by_strike, gex.price,
                                  gex.gamma_flip, gex.max_pain, gex.ticker)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("GEX data unavailable")
    with tab2:
        state = gex.gex_state if gex else 2
        fig = fig_markov_heatmap(state)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with tab3:
        if gex:
            fig = fig_next_state_probs(gex.next_state_probs, gex.gex_state)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            probs = gex.next_state_probs
            best_next = max(probs, key=probs.get)
            best_prob = probs[best_next]
            st.markdown(
                f'<div style="font-size:10px;margin-top:4px">'
                f'<span style="color:#8B6914">MOST LIKELY NEXT STATE: </span>'
                f'<span style="color:#00FFFF;font-weight:700">'
                f'ST{best_next} {STATE_LABELS.get(best_next,"")} ({best_prob:.0%})</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)


def render_options_flow(flow_rows, ticker):
    """Options flow panel with unusual activity table."""
    st.markdown('<div class="bb-panel"><div class="bb-panel-header">■ OPTIONS FLOW  |  ANOMALY DETECTION</div>',
                unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["FLOW TABLE", "FLOW SCATTER"])
    with tab1:
        if flow_rows:
            # Summary stats
            calls = [r for r in flow_rows if r.get("option_type") == "CALL"]
            puts  = [r for r in flow_rows if r.get("option_type") == "PUT"]
            call_vol = sum(r.get("volume", 0) for r in calls)
            put_vol  = sum(r.get("volume", 0) for r in puts)
            ratio = call_vol / put_vol if put_vol else 0
            ratio_clr = "#00FF41" if ratio > 1.2 else ("#FF3131" if ratio < 0.8 else "#FFB000")
            st.markdown(
                f'<div style="display:flex;gap:12px;margin-bottom:8px;font-size:10px">'
                f'<span><span style="color:#00FF41">CALLS</span> {call_vol:,}</span>'
                f'<span><span style="color:#FF3131">PUTS</span> {put_vol:,}</span>'
                f'<span>C/P <span style="color:{ratio_clr};font-weight:700">{ratio:.2f}</span></span>'
                f'<span style="color:#FF3131">⚡ UNUSUAL: '
                f'{sum(1 for r in flow_rows if r.get("unusual_score",0) > 0.6)}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(flow_table_html(flow_rows), unsafe_allow_html=True)
        else:
            st.info("No flow data")
    with tab2:
        fig = fig_options_flow(flow_rows or [], ticker)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)


def render_trade_setups(gex, macro, ticker):
    """Right panel: scored trade setup recommendations."""
    st.markdown('<div class="bb-panel"><div class="bb-panel-header">■ TRADE SETUPS</div>',
                unsafe_allow_html=True)

    if not gex:
        st.info("Run scan for setups")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    state = gex.gex_state
    iv_rank = gex.iv_rank

    # Strategy scoring heuristic (simplified edge model)
    strategy_scores = {
        1: [("Butterfly", 0.82), ("Credit Spread", 0.76), ("LEAPS", 0.61)],
        2: [("Credit Spread", 0.79), ("Butterfly", 0.72), ("Debit Spread", 0.68)],
        3: [("Debit Spread", 0.81), ("Outright Option", 0.74), ("LEAPS", 0.70)],
        4: [("Outright Option", 0.88), ("LEAPS", 0.81), ("Debit Spread", 0.67)],
    }.get(state, [("Debit Spread", 0.65)])

    # Adjust by IV rank
    adjusted = []
    for strat, base_score in strategy_scores:
        iv_adj = 0.0
        if "Credit" in strat:
            iv_adj = (iv_rank - 0.5) * 0.15
        elif "Debit" in strat or "Outright" in strat:
            iv_adj = (0.5 - iv_rank) * 0.10
        final = min(max(base_score + iv_adj, 0.0), 1.0)
        adjusted.append((strat, round(final, 3)))

    adjusted.sort(key=lambda x: x[1], reverse=True)

    for rank, (strat, score) in enumerate(adjusted, 1):
        st.markdown(setup_card_html(rank, ticker, strat, score, state, iv_rank),
                    unsafe_allow_html=True)

    # Regime note
    regime = macro.regime if macro else "UNKNOWN"
    regime_notes = {
        "RISK_ON_LOW_VOL":           ("LEAN TOWARD: Butterflies, Credit Spreads", "#00FF41"),
        "RISK_ON_MODERATE_VOL":      ("LEAN TOWARD: Credit Spreads, Debit Spreads", "#FFB000"),
        "UNCERTAINTY_ELEVATED_VOL":  ("SIZE DOWN 25% — favor credit + LEAPS", "#FF8C00"),
        "FEAR_HIGH_VOL":             ("CAUTION: high vol — credit spreads w/ wide stops", "#FF3131"),
        "CAPITULATION_EXTREME_VOL":  ("EXTREME CAUTION — cash or tiny positions only", "#FF3131"),
    }
    note, clr = regime_notes.get(regime, ("No regime note", "#8B6914"))
    st.markdown(
        f'<div style="border:1px solid #2a2a00;border-left:3px solid {clr};'
        f'padding:6px 8px;margin-top:8px;font-size:10px">'
        f'<span style="color:#8B6914">REGIME NOTE: </span>'
        f'<span style="color:{clr}">{note}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_macro_panel(macro):
    """Bottom-left: macro regime metrics + radar + multi-panel."""
    st.markdown('<div class="bb-panel"><div class="bb-panel-header">■ MACRO REGIME  |  STRESS ENGINE</div>',
                unsafe_allow_html=True)
    if not macro:
        st.info("No macro data")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    tab1, tab2, tab3 = st.tabs(["METRICS", "STRESS RADAR", "CHARTS"])

    with tab1:
        cols = st.columns(4)
        vix_clr = "#FF3131" if macro.vix > 25 else ("#FFB000" if macro.vix > 18 else "#00FF41")
        metrics = [
            ("VIX", f"{macro.vix:.2f}", vix_clr),
            ("DXY", f"{macro.dxy:.2f}", "#FFB000"),
            ("US10Y", f"{macro.us10y:.2f}%", "#FFB000"),
            ("SPREAD", f"{macro.us10y - macro.us2y:+.2f}%",
             "#00FF41" if macro.us10y > macro.us2y else "#FF3131"),
        ]
        for col, (label, val, clr) in zip(cols, metrics):
            with col:
                st.markdown(
                    f'<div style="background:#0d0d00;border:1px solid #1a1a00;'
                    f'padding:5px 8px;text-align:center">'
                    f'<div style="color:#8B6914;font-size:9px">{label}</div>'
                    f'<div style="color:{clr};font-size:16px;font-weight:700">{val}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)
        cols2 = st.columns(4)
        more = [
            ("GOLD", f"{macro.gold:,.0f}"),
            ("OIL", f"{macro.oil:.2f}"),
            ("P/C RATIO", f"{macro.put_call_ratio:.2f}"),
            ("STRESS", f"{macro.stress_index:.1f}/100"),
        ]
        for col, (label, val) in zip(cols2, more):
            with col:
                st.markdown(
                    f'<div style="background:#0d0d00;border:1px solid #1a1a00;'
                    f'padding:5px 8px;text-align:center">'
                    f'<div style="color:#8B6914;font-size:9px">{label}</div>'
                    f'<div style="color:#FFB000;font-size:14px;font-weight:700">{val}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # Regime banner
        regime_colors = {
            "RISK_ON_LOW_VOL": "#00FF41",
            "RISK_ON_MODERATE_VOL": "#00CC33",
            "UNCERTAINTY_ELEVATED_VOL": "#FF8C00",
            "FEAR_HIGH_VOL": "#FF3131",
            "CAPITULATION_EXTREME_VOL": "#FF0000",
        }
        rclr = regime_colors.get(macro.regime, "#FFB000")
        ts_badge = {"BACKWARDATION": "#FF3131", "FLAT": "#FFB000", "CONTANGO": "#00FF41"}
        yc_badge = {"INVERTED": "#FF3131", "FLAT": "#FFB000", "NORMAL": "#00FF41", "STEEP": "#00CC33"}
        st.markdown(
            f'<div style="margin-top:10px;border:1px solid {rclr};padding:8px;'
            f'background:#0a0500">'
            f'<span style="color:{rclr};font-weight:700;font-size:12px">'
            f'● {macro.regime_name.upper()}</span><br>'
            f'<span style="color:#8B6914;font-size:9px">VIX TERM: </span>'
            f'<span style="color:{ts_badge.get(macro.vix_term_structure,"#FFB000")};'
            f'font-size:10px">{macro.vix_term_structure}</span>  '
            f'<span style="color:#8B6914;font-size:9px">YIELD CURVE: </span>'
            f'<span style="color:{yc_badge.get(macro.yield_curve,"#FFB000")};'
            f'font-size:10px">{macro.yield_curve}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with tab2:
        c1, c2 = st.columns([2, 1])
        with c1:
            fig = fig_macro_radar(macro.stress_components, macro.stress_index)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        with c2:
            fig2 = fig_stress_gauge(macro.stress_index)
            st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    with tab3:
        fig = fig_macro_multi(vars(macro) if hasattr(macro, "__dict__") else {
            "vix": macro.vix, "vix_9d": macro.vix_9d, "vix_3m": macro.vix_3m,
            "us10y": macro.us10y, "us2y": macro.us2y,
            "dxy": macro.dxy, "gold": macro.gold,
        })
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("</div>", unsafe_allow_html=True)


def render_ml_panel(gex, pca_grid):
    """Bottom-right: ML clustering, anomaly detection, regime confidence."""
    st.markdown('<div class="bb-panel"><div class="bb-panel-header">■ ML ANALYTICS  |  K-MEANS + ISOLATION FOREST</div>',
                unsafe_allow_html=True)

    current = {}
    if gex:
        current = {
            "pca_x": gex.pca_x, "pca_y": gex.pca_y,
            "cluster": gex.cluster_label, "cluster_name": gex.cluster_name,
            "anomaly_score": gex.anomaly_score,
        }

    tab1, tab2 = st.tabs(["PCA CLUSTER MAP", "ANOMALY SCORE"])

    with tab1:
        fig = fig_ml_cluster(pca_grid if pca_grid is not None else pd.DataFrame(), current)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        if gex:
            anom_clr = "#FF3131" if gex.anomaly_score > 0.7 else \
                       ("#FFB000" if gex.anomaly_score > 0.4 else "#00FF41")
            st.markdown(
                f'<div style="font-size:10px;margin-top:4px;display:flex;gap:16px">'
                f'<span><span style="color:#8B6914">CLUSTER: </span>'
                f'<span style="color:#00FFFF;font-weight:700">{gex.cluster_name}</span></span>'
                f'<span><span style="color:#8B6914">ANOMALY: </span>'
                f'<span style="color:{anom_clr};font-weight:700">{gex.anomaly_score:.2f}</span>'
                f'{"  ⚡ UNUSUAL" if gex.anomaly_score > 0.7 else ""}'
                f'</span></div>',
                unsafe_allow_html=True,
            )

    with tab2:
        score = gex.anomaly_score if gex else 0.4
        ticker = gex.ticker if gex else "—"
        fig = fig_anomaly_timeline(score, ticker)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        # Model info
        try:
            import sklearn
            sk_ver = sklearn.__version__
        except ImportError:
            sk_ver = "not installed"
        st.markdown(
            f'<div style="color:#8B6914;font-size:9px;margin-top:4px">'
            f'MODEL: K-Means (k=4, n_init=10) + IsolationForest (contamination=5%)  '
            f'FEATURES: GEX, PRICE/FLIP, IV_RANK, MAXPAIN_PROX, MARKOV_ENTROPY<br>'
            f'scikit-learn v{sk_ver}'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_news_panel(news_items, ticker):
    """News + watchlist heatmap in tabs."""
    st.markdown('<div class="bb-panel"><div class="bb-panel-header">■ NEWS  |  WATCHLIST HEATMAP</div>',
                unsafe_allow_html=True)
    tab1, tab2 = st.tabs([f"{ticker} NEWS", "WATCHLIST MAP"])
    with tab1:
        st.markdown(news_html(news_items, ticker), unsafe_allow_html=True)
    with tab2:
        wl = st.session_state.watchlist
        if wl:
            fig = fig_watchlist_heatmap(wl)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main Layout
# ─────────────────────────────────────────────────────────────────────────────
def main():
    _init_state()

    # Inject CSS
    st.markdown(BLOOMBERG_CSS, unsafe_allow_html=True)

    # Sidebar + get ticker
    ticker = render_sidebar()

    # Load data (throttled)
    _load_data(ticker)

    q    = st.session_state.quote
    gex  = st.session_state.gex
    flow = st.session_state.flow
    macro = st.session_state.macro
    news = st.session_state.news
    pca  = st.session_state.pca_grid

    # ── Top bar ────────────────────────────────────────────────────────────────
    now_str = datetime.now().strftime("%Y-%m-%d  %H:%M:%S EST")
    is_mock = q.is_mock if q else True
    mode_str = ("● DEMO" if is_mock else "● LIVE")
    mode_clr = "#FF8C00" if is_mock else "#00FF41"
    st.markdown(
        f'<div class="bb-topbar">'
        f'<span class="bb-logo">■ BLOOMBERG TERMINAL</span>'
        f'<span class="bb-fnkeys">F1=SECURITY  F2=GEX  F3=FLOW  F4=SETUPS  '
        f'F5=MACRO  F6=ML  F7=NEWS  F8=BACKTEST</span>'
        f'<span style="display:flex;align-items:center;gap:12px">'
        f'<span style="color:{mode_clr};font-size:10px">{mode_str}</span>'
        f'<span style="color:#8B6914;font-size:10px">{now_str}</span>'
        f'</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Ticker tape ────────────────────────────────────────────────────────────
    if st.session_state.watchlist:
        st.markdown(ticker_tape_html(st.session_state.watchlist), unsafe_allow_html=True)

    st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)

    # ── Row 1: Security | GEX | Flow | Setups ─────────────────────────────────
    c1, c2, c3, c4 = st.columns([1.4, 2.2, 2.2, 1.4], gap="small")
    with c1:
        render_security_monitor(q, gex)
    with c2:
        render_gex_panel(gex, q)
    with c3:
        render_options_flow(flow, ticker)
    with c4:
        render_trade_setups(gex, macro, ticker)

    # ── Row 2: Macro | ML ─────────────────────────────────────────────────────
    c5, c6 = st.columns([3, 2], gap="small")
    with c5:
        render_macro_panel(macro)
    with c6:
        render_ml_panel(gex, pca)

    # ── Row 3: News + Watchlist ────────────────────────────────────────────────
    render_news_panel(news, ticker)

    # ── Auto-refresh ──────────────────────────────────────────────────────────
    if st.session_state.auto_refresh:
        interval = st.session_state.refresh_interval
        time.sleep(interval)
        _load_data(ticker, force=True)
        st.rerun()


if __name__ == "__main__":
    main()
