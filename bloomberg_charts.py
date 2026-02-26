"""
bloomberg_charts.py
─────────────────────────────────────────────────────────────────────────────
Bloomberg Terminal-style Plotly charts.
All charts use the dark amber/green/red color scheme.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Color Palette
# ─────────────────────────────────────────────────────────────────────────────
BG        = "#000000"
BG_PANEL  = "#0a0a00"
AMBER     = "#FFB000"
AMBER_DIM = "#8B6914"
GREEN     = "#00FF41"
RED       = "#FF3131"
CYAN      = "#00FFFF"
GRAY      = "#444444"
DARK      = "#111100"

FONT = dict(family="IBM Plex Mono, Courier New, monospace", color=AMBER)

_LAYOUT_BASE = dict(
    paper_bgcolor=BG, plot_bgcolor=BG_PANEL,
    font=FONT, margin=dict(l=40, r=20, t=32, b=28),
    xaxis=dict(gridcolor=GRAY, linecolor=GRAY, tickfont=dict(color=AMBER, size=10)),
    yaxis=dict(gridcolor=GRAY, linecolor=GRAY, tickfont=dict(color=AMBER, size=10)),
)

STATE_COLORS = {
    "RANGE BOUND": "#00FF41", "TRANSITIONAL": AMBER,
    "TRENDING": "#FF8C00", "BREAKOUT": RED,
}
CLUSTER_COLORS = ["#00FF41", AMBER, "#FF8C00", RED]


def _base_layout(**overrides) -> dict:
    layout = dict(_LAYOUT_BASE)
    layout.update(overrides)
    return layout


# ─────────────────────────────────────────────────────────────────────────────
# 1. GEX Profile
# ─────────────────────────────────────────────────────────────────────────────
def fig_gex_profile(gex_df: pd.DataFrame, price: float,
                    gamma_flip: float, max_pain: float, ticker: str = "") -> go.Figure:
    """Diverging GEX bar chart with flip/pain/price lines."""
    if gex_df.empty or "strike" not in gex_df.columns:
        fig = go.Figure()
        fig.update_layout(**_base_layout(title=dict(text="GEX PROFILE — NO DATA",
                          font=dict(color=AMBER, size=11))))
        return fig

    df = gex_df.copy()
    col = "total_gex" if "total_gex" in df.columns else df.columns[-1]
    df = df.dropna(subset=[col])
    df = df[(df["strike"] >= price * 0.88) & (df["strike"] <= price * 1.12)]
    df["color"] = df[col].apply(lambda v: GREEN if v >= 0 else RED)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["strike"], y=df[col],
        marker_color=df["color"],
        marker_line_width=0,
        name="GEX",
        hovertemplate="Strike: %{x:.1f}<br>GEX: %{y:,.0f}<extra></extra>",
    ))

    for val, label, color, dash in [
        (price,      "PRICE",  CYAN,  "solid"),
        (gamma_flip, "G-FLIP", AMBER, "dash"),
        (max_pain,   "MAX PAIN", "#FF8C00", "dot"),
    ]:
        fig.add_vline(x=val, line_dash=dash, line_color=color, line_width=1.5,
                      annotation_text=f" {label} {val:.1f}",
                      annotation_font=dict(color=color, size=9))

    fig.update_layout(**_base_layout(
        title=dict(text=f"GEX PROFILE  |  {ticker}", font=dict(color=AMBER, size=11),
                   x=0.01),
        bargap=0.1, showlegend=False,
        xaxis_title="Strike", yaxis_title="Net GEX ($)",
    ))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. Options Flow Scatter
# ─────────────────────────────────────────────────────────────────────────────
def fig_options_flow(flow_rows: List[dict], ticker: str = "") -> go.Figure:
    """Bubble chart: strike vs IV, size=volume, color=unusual_score."""
    if not flow_rows:
        fig = go.Figure()
        fig.update_layout(**_base_layout(title=dict(text="OPTIONS FLOW — NO DATA",
                          font=dict(color=AMBER, size=11))))
        return fig

    df = pd.DataFrame(flow_rows)
    calls = df[df["option_type"] == "CALL"]
    puts  = df[df["option_type"] == "PUT"]

    fig = go.Figure()
    for sub, color, name in [(calls, GREEN, "CALLS"), (puts, RED, "PUTS")]:
        if sub.empty:
            continue
        sizes = np.clip(sub["volume"].fillna(0) / sub["volume"].max() * 40 + 5, 5, 45)
        fig.add_trace(go.Scatter(
            x=sub["strike"], y=sub["iv"],
            mode="markers",
            marker=dict(size=sizes, color=color, opacity=0.75,
                        line=dict(width=1, color=AMBER)),
            name=name,
            text=[f"{r['option_type']} {r['strike']} | Vol {r['volume']:,} | "
                  f"IV {r['iv']:.1%} | Score {r.get('unusual_score', 0):.2f}"
                  for _, r in sub.iterrows()],
            hovertemplate="%{text}<extra></extra>",
        ))

    fig.update_layout(**_base_layout(
        title=dict(text=f"OPTIONS FLOW  |  {ticker}", font=dict(color=AMBER, size=11), x=0.01),
        xaxis_title="Strike", yaxis_title="Implied Volatility",
        legend=dict(bgcolor=BG, font=dict(color=AMBER, size=10)),
        yaxis_tickformat=".0%",
    ))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. ML Cluster Scatter (PCA)
# ─────────────────────────────────────────────────────────────────────────────
def fig_ml_cluster(pca_df: pd.DataFrame, current: dict) -> go.Figure:
    """2D PCA cluster scatter with current position marked."""
    fig = go.Figure()

    if not pca_df.empty:
        for i, name in enumerate(["RANGE BOUND", "TRANSITIONAL", "TRENDING", "BREAKOUT"]):
            sub = pca_df[pca_df["cluster"] == i]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["pca_x"], y=sub["pca_y"],
                mode="markers",
                marker=dict(size=5, color=CLUSTER_COLORS[i], opacity=0.35),
                name=name,
                hoverinfo="skip",
            ))

    # Current position
    if current.get("pca_x") is not None:
        fig.add_trace(go.Scatter(
            x=[current["pca_x"]], y=[current["pca_y"]],
            mode="markers+text",
            marker=dict(size=16, color=CYAN, symbol="star",
                        line=dict(color=AMBER, width=2)),
            text=["YOU ARE HERE"],
            textfont=dict(color=CYAN, size=9),
            textposition="top center",
            name="CURRENT",
            hovertemplate=f"Cluster: {current.get('cluster_name','')}<br>"
                          f"Anomaly: {current.get('anomaly_score', 0):.2f}<extra></extra>",
        ))

    fig.update_layout(**_base_layout(
        title=dict(text="ML REGIME CLUSTER  |  PCA 2D", font=dict(color=AMBER, size=11), x=0.01),
        legend=dict(bgcolor=BG, font=dict(color=AMBER, size=9)),
        xaxis_title="PC1", yaxis_title="PC2",
    ))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Macro Radar
# ─────────────────────────────────────────────────────────────────────────────
def fig_macro_radar(stress_components: Dict[str, float], stress_index: float) -> go.Figure:
    """Spider chart of macro stress components."""
    labels = [k.upper().replace("_", " ") for k in stress_components.keys()]
    values = [min(v, 1.0) for v in stress_components.values()]
    values += [values[0]]  # close the polygon
    labels += [labels[0]]

    fig = go.Figure(go.Scatterpolar(
        r=values, theta=labels,
        fill="toself",
        fillcolor=f"rgba(255,48,49,0.15)",
        line=dict(color=RED, width=2),
        marker=dict(color=AMBER, size=6),
        name="Stress",
        hovertemplate="%{theta}: %{r:.2f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=FONT,
        margin=dict(l=40, r=40, t=40, b=20),
        polar=dict(
            bgcolor=BG_PANEL,
            angularaxis=dict(gridcolor=GRAY, linecolor=GRAY, tickfont=dict(color=AMBER, size=9)),
            radialaxis=dict(gridcolor=GRAY, linecolor=GRAY, tickfont=dict(color=AMBER, size=8),
                            range=[0, 1]),
        ),
        title=dict(text=f"MACRO STRESS RADAR  |  INDEX: {stress_index:.1f}",
                   font=dict(color=AMBER, size=11), x=0.01),
        showlegend=False,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5. Stress Gauge
# ─────────────────────────────────────────────────────────────────────────────
def fig_stress_gauge(stress_index: float) -> go.Figure:
    """Gauge chart for composite macro stress index."""
    color = GREEN if stress_index < 33 else (AMBER if stress_index < 66 else RED)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=stress_index,
        number=dict(font=dict(color=color, size=28, family="IBM Plex Mono, Courier New, monospace")),
        title=dict(text="MACRO STRESS INDEX", font=dict(color=AMBER_DIM, size=10)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=GRAY, tickfont=dict(color=AMBER, size=9)),
            bar=dict(color=color),
            bgcolor=BG_PANEL,
            borderwidth=1, bordercolor=GRAY,
            steps=[
                dict(range=[0, 33],  color="#001a00"),
                dict(range=[33, 66], color="#1a0f00"),
                dict(range=[66, 100], color="#1a0000"),
            ],
            threshold=dict(line=dict(color=RED, width=2), thickness=0.75, value=70),
        ),
    ))
    fig.update_layout(
        paper_bgcolor=BG, font=FONT,
        margin=dict(l=20, r=20, t=40, b=10),
        height=200,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 6. Markov State Heatmap
# ─────────────────────────────────────────────────────────────────────────────
def fig_markov_heatmap(current_state: int) -> go.Figure:
    """4×4 Markov transition probability heatmap."""
    # Canonical Markov matrix (from trading system)
    M = np.array([
        [0.55, 0.30, 0.10, 0.05],
        [0.20, 0.45, 0.25, 0.10],
        [0.05, 0.20, 0.45, 0.30],
        [0.03, 0.07, 0.25, 0.65],
    ])
    labels = ["STATE 1\nRANGE", "STATE 2\nTRANS", "STATE 3\nTREND", "STATE 4\nBREAK"]
    text = [[f"{M[r][c]:.0%}" for c in range(4)] for r in range(4)]

    fig = go.Figure(go.Heatmap(
        z=M, x=labels, y=labels,
        text=text, texttemplate="%{text}",
        textfont=dict(color=BG, size=10, family="IBM Plex Mono, Courier New"),
        colorscale=[[0, BG_PANEL], [0.5, "#4d3000"], [1, AMBER]],
        showscale=False,
        xgap=2, ygap=2,
        hovertemplate="From %{y}<br>To %{x}: %{z:.1%}<extra></extra>",
    ))

    # Highlight current row
    for c in range(4):
        fig.add_shape(type="rect",
            x0=c - 0.5, x1=c + 0.5,
            y0=(current_state - 1) - 0.5, y1=(current_state - 1) + 0.5,
            line=dict(color=CYAN, width=2), fillcolor="rgba(0,255,255,0.05)",
        )

    fig.update_layout(**_base_layout(
        title=dict(text=f"MARKOV TRANSITIONS  |  CURRENT: STATE {current_state}",
                   font=dict(color=AMBER, size=11), x=0.01),
        xaxis=dict(side="top", tickfont=dict(color=AMBER, size=9), gridcolor="rgba(0,0,0,0)"),
        yaxis=dict(autorange="reversed", tickfont=dict(color=AMBER, size=9), gridcolor="rgba(0,0,0,0)"),
    ))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 7. Watchlist Heatmap
# ─────────────────────────────────────────────────────────────────────────────
def fig_watchlist_heatmap(watchlist_data: List[dict]) -> go.Figure:
    """Color-coded grid of watchlist tickers by % change."""
    if not watchlist_data:
        return go.Figure()

    df = pd.DataFrame(watchlist_data)
    df["color"] = df["change_pct"].apply(
        lambda v: GREEN if v > 0.5 else (RED if v < -0.5 else AMBER)
    )
    df["text"] = df.apply(
        lambda r: f"<b>{r['ticker']}</b><br>{r['price']:.2f}<br>{r['change_pct']:+.2f}%", axis=1
    )

    fig = go.Figure(go.Treemap(
        labels=df["ticker"],
        parents=[""] * len(df),
        values=[abs(v) + 0.5 for v in df["change_pct"]],
        text=df["text"],
        textinfo="text",
        hovertemplate="%{label}: %{text}<extra></extra>",
        marker=dict(
            colors=df["change_pct"],
            colorscale=[[0, RED], [0.5, "#1a1000"], [1, GREEN]],
            cmin=-3, cmid=0, cmax=3,
            showscale=False,
            line=dict(width=2, color=BG),
        ),
        textfont=dict(color=AMBER, size=11, family="IBM Plex Mono, Courier New"),
    ))
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG, font=FONT,
        margin=dict(l=0, r=0, t=32, b=0),
        title=dict(text="WATCHLIST HEATMAP", font=dict(color=AMBER, size=11), x=0.01),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 8. Next-State Probability Bar
# ─────────────────────────────────────────────────────────────────────────────
def fig_next_state_probs(probs: Dict[int, float], current_state: int) -> go.Figure:
    """Horizontal bar chart of next-state Markov probabilities."""
    states = [f"ST{k}" for k in sorted(probs)]
    values = [probs[k] for k in sorted(probs)]
    colors = [CYAN if (k == current_state) else AMBER for k in sorted(probs)]

    fig = go.Figure(go.Bar(
        x=values, y=states, orientation="h",
        marker=dict(color=colors, line_width=0),
        text=[f"{v:.0%}" for v in values],
        textposition="outside",
        textfont=dict(color=AMBER, size=10),
        hovertemplate="State %{y}: %{x:.1%}<extra></extra>",
    ))
    fig.update_layout(**_base_layout(
        title=dict(text="NEXT-STATE PROBS  |  MARKOV", font=dict(color=AMBER, size=11), x=0.01),
        xaxis=dict(tickformat=".0%", range=[0, 1], gridcolor=GRAY),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        bargap=0.3, showlegend=False, height=180,
    ))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 9. Anomaly Score Timeline (mock rolling window)
# ─────────────────────────────────────────────────────────────────────────────
def fig_anomaly_timeline(anomaly_score: float, ticker: str = "") -> go.Figure:
    """Rolling anomaly score with current value highlighted."""
    rng = np.random.default_rng(int(anomaly_score * 1000) % 9999)
    n = 60
    history = np.clip(rng.normal(0.4, 0.15, n), 0.05, 0.95)
    history[-1] = anomaly_score
    x = list(range(-n + 1, 1))

    color = RED if anomaly_score > 0.7 else (AMBER if anomaly_score > 0.4 else GREEN)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=history, mode="lines",
        line=dict(color=AMBER_DIM, width=1),
        fill="tozeroy", fillcolor="rgba(139,105,20,0.12)",
        name="Score",
        hovertemplate="T%{x}: %{y:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[0], y=[anomaly_score], mode="markers",
        marker=dict(size=10, color=color, symbol="diamond"),
        name="NOW", hovertemplate=f"NOW: {anomaly_score:.2f}<extra></extra>",
    ))
    fig.add_hline(y=0.7, line_dash="dash", line_color=RED, line_width=1,
                  annotation_text="ALERT", annotation_font=dict(color=RED, size=9))

    fig.update_layout(**_base_layout(
        title=dict(text=f"ANOMALY SCORE  |  {ticker}", font=dict(color=AMBER, size=11), x=0.01),
        xaxis_title="Bars Ago", yaxis_title="Score",
        yaxis_range=[0, 1], showlegend=False, height=180,
    ))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 10. Macro Multi-Panel (VIX / Yields / DXY)
# ─────────────────────────────────────────────────────────────────────────────
def fig_macro_multi(macro_data: dict) -> go.Figure:
    """3-row mini-chart: VIX term structure, yield curve, DXY vs Gold."""
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["VIX TERM STRUCTURE", "YIELD CURVE", "DXY vs GOLD"],
    )

    vix_vals = [macro_data.get("vix_9d", 20), macro_data.get("vix", 20),
                macro_data.get("vix_3m", 20)]
    fig.add_trace(go.Bar(x=["VIX 9D", "VIX", "VIX 3M"], y=vix_vals,
                         marker_color=[AMBER, RED if vix_vals[1] > 25 else GREEN, AMBER_DIM],
                         text=[f"{v:.1f}" for v in vix_vals], textposition="outside",
                         textfont=dict(color=AMBER), hoverinfo="skip"), row=1, col=1)

    us10y = macro_data.get("us10y", 4.4)
    us2y  = macro_data.get("us2y", 4.3)
    spread = us10y - us2y
    fig.add_trace(go.Bar(
        x=["2Y", "10Y", "SPREAD"],
        y=[us2y, us10y, spread],
        marker_color=[AMBER, CYAN, GREEN if spread > 0 else RED],
        text=[f"{v:.2f}%" for v in [us2y, us10y, spread]],
        textposition="outside", textfont=dict(color=AMBER), hoverinfo="skip"
    ), row=1, col=2)

    fig.add_trace(go.Scatter(
        x=["DXY", "GOLD"], mode="markers+text",
        y=[macro_data.get("dxy", 105), macro_data.get("gold", 2750) / 100],
        marker=dict(size=14, color=[AMBER, "#FFD700"]),
        text=[f"DXY {macro_data.get('dxy',105):.1f}",
              f"GOLD {macro_data.get('gold',2750):.0f}"],
        textposition="top center", textfont=dict(color=AMBER, size=9), hoverinfo="skip"
    ), row=1, col=3)

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG_PANEL, font=FONT,
        margin=dict(l=20, r=20, t=48, b=20), showlegend=False, height=220,
    )
    for ann in fig["layout"]["annotations"]:
        ann["font"] = dict(color=AMBER_DIM, size=10)

    for ax_key in fig.layout:
        if ax_key.startswith("xaxis") or ax_key.startswith("yaxis"):
            fig.layout[ax_key].update(gridcolor=GRAY, linecolor=GRAY,
                                       tickfont=dict(color=AMBER, size=9))
    return fig
