# Bloomberg Terminal — Python / Streamlit

A standalone Bloomberg Terminal-style trading dashboard built with Python and Streamlit.

![Python](https://img.shields.io/badge/python-3.11+-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.32+-red)
![License](https://img.shields.io/badge/license-MIT-green)

## Features

| Panel | Description |
|---|---|
| **Security Monitor** | Real-time price, bid/ask, volume, GEX state, OpenFIGI ID |
| **GEX Profile** | Gamma exposure bar chart, gamma flip level, max pain |
| **Markov Engine** | 4×4 state transition matrix, next-state probabilities |
| **Options Flow** | Options chain with ML anomaly detection (Isolation Forest) |
| **Trade Setups** | Scored strategy recommendations (Butterfly, Spreads, LEAPS) |
| **Macro Regime** | VIX term structure, yield curve, stress index radar |
| **ML Analytics** | K-Means cluster map (PCA 2D), anomaly score timeline |
| **News** | Live headlines via OpenBB / mock |
| **Watchlist Heatmap** | Treemap of all tickers colored by % change |

## Design

- **Black** background (`#000000`)
- **Amber** primary text (`#FFB000`)
- **Green** for positive / bullish (`#00FF41`)
- **Red** for negative / bearish (`#FF3131`)
- **IBM Plex Mono** font (monospace, Bloomberg-style)
- Dense multi-panel layout with animated ticker tape

## Data Sources

| Source | What | Auth |
|---|---|---|
| [OpenFIGI](https://www.openfigi.com) | FIGI instrument ID | None (optional key) |
| [OpenBB Platform](https://github.com/OpenBB-finance/OpenBBTerminal) | Equity quotes, options, news | yfinance (no key) |
| Schwab Trading System | GEX, Markov states, scoring | Schwab API (optional) |
| Built-in mock data | Realistic synthetic fallback | None |

## ML Components

- **K-Means (k=4)** — clusters market regime into 4 GEX states
- **Isolation Forest** — detects unusual options flow (contamination = 5%)
- **PCA (2D)** — visualises cluster separation in 2D space
- **Markov Chain** — 4-state transition matrix for regime persistence

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/bloomberg-terminal.git
cd bloomberg-terminal

pip install -r requirements.txt

streamlit run bloomberg_terminal.py --server.port 8889
```

Open `http://localhost:8889` in your browser.

## Optional: Live Data

### OpenBB (free, yfinance provider)
```bash
pip install openbb
```

### OpenFIGI higher rate limits
```bash
export OPENFIGI_API_KEY=your_key_here   # from openfigi.com
```

### Co-locate with Gamma Trading System
Place this repo in the same directory as the trading system to get live GEX,
Markov scoring, and Schwab API data:
```
trading-system/
├── market_data.py        ← trading system
├── scanner.py
├── trading_system.py
└── bloomberg-terminal/   ← this repo (as subdir)
    └── bloomberg_terminal.py
```

## Architecture

```
bloomberg_terminal.py   Main Streamlit app — layout, CSS, panels
bloomberg_data.py       Data layer — OpenFIGI, OpenBB, ML engine, mock data
bloomberg_charts.py     10 Bloomberg-style Plotly charts
```

## License

MIT
