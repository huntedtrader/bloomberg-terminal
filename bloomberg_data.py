"""
bloomberg_data.py
─────────────────────────────────────────────────────────────────────────────
Data layer for Bloomberg Terminal app.

Sources (in priority order):
  1. OpenBB Platform  — equity quotes, options, news (pip install openbb)
  2. OpenFIGI API     — instrument identification (free, no key required)
  3. Schwab trading system — GEX, Markov, scoring (if co-located)
  4. Self-contained rich mock data (always available as fallback)

ML Components (scikit-learn):
  • KMeans (4 clusters) — GEX regime classification
  • IsolationForest     — unusual options flow detection
  • PCA (2D)           — cluster visualization
"""

import os, sys, time, json, random, logging, requests
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional, Dict, List

import numpy as np
import pandas as pd

# ── Optional: co-located trading system ──────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from market_data import get_market_snapshot, get_macro_snapshot
    from scanner import build_macro_snapshot
    from trading_system import (
        calculate_gex, calculate_max_pain, calculate_iv_rank,
        classify_gex_state, get_markov_probabilities, compute_markov_entropy,
    )
    from macro_analyzer import compute_macro_stress_index
    _TRADING_SYSTEM = True
except ImportError:
    _TRADING_SYSTEM = False

# ── Optional: OpenBB Platform ────────────────────────────────────────────────
try:
    from openbb import obb
    _OPENBB = True
except ImportError:
    _OPENBB = False

# ── Optional: scikit-learn ───────────────────────────────────────────────────
try:
    from sklearn.cluster import KMeans
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    _SKLEARN = True
except ImportError:
    _SKLEARN = False

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
WATCHLIST = ["SPY", "QQQ", "IWM", "AAPL", "NVDA", "TSLA", "MSFT", "AMD", "AMZN", "META"]

SECTORS = {
    "SPY": "INDEX", "QQQ": "INDEX", "IWM": "INDEX",
    "AAPL": "TECH",  "NVDA": "TECH",  "MSFT": "TECH", "AMD": "TECH",
    "TSLA": "AUTO",  "AMZN": "CONSUMER", "META": "TECH",
}

BASE_PRICES = {
    "SPY": 485.30, "QQQ": 415.20, "IWM": 198.45, "AAPL": 228.10,
    "NVDA": 875.40, "TSLA": 342.15, "MSFT": 418.70, "AMD": 158.30,
    "AMZN": 215.80, "META": 612.45,
}

STATE_LABELS = {1: "RANGE BOUND", 2: "TRANSITIONAL", 3: "TRENDING", 4: "BREAKOUT"}
CLUSTER_NAMES = {0: "RANGE BOUND", 1: "TRANSITIONAL", 2: "TRENDING", 3: "BREAKOUT"}

# ─────────────────────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class SecurityInfo:
    ticker: str
    figi: str = ""
    name: str = ""
    exchange: str = ""
    market_sector: str = ""
    security_type: str = ""
    composite_figi: str = ""


@dataclass
class MarketQuote:
    ticker: str
    price: float
    change: float
    change_pct: float
    volume: int
    avg_volume: int
    bid: float
    ask: float
    high: float
    low: float
    open_price: float
    prev_close: float
    market_cap: float
    iv_rank: float = 0.5
    gex_state: int = 2
    gamma_flip: float = 0.0
    max_pain: float = 0.0
    is_mock: bool = True
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class OptionsFlow:
    ticker: str
    strike: float
    expiry: str
    option_type: str          # CALL | PUT
    premium: float
    volume: int
    open_interest: int
    iv: float
    delta: float
    unusual_score: float      # 0-1, higher = more anomalous
    flow_sentiment: str       # BULLISH | BEARISH | NEUTRAL
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class GEXSnapshot:
    ticker: str
    price: float
    total_gex: float
    gamma_flip: float
    max_pain: float
    gex_state: int
    state_label: str
    iv_rank: float
    next_state_probs: Dict[int, float]
    gex_by_strike: pd.DataFrame
    cluster_label: int
    cluster_name: str
    anomaly_score: float
    pca_x: float = 0.0
    pca_y: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class MacroData:
    vix: float
    vix_9d: float
    vix_3m: float
    dxy: float
    us10y: float
    us2y: float
    gold: float
    oil: float
    put_call_ratio: float
    spx_price: float
    regime: str
    regime_name: str
    stress_index: float
    stress_components: Dict[str, float]
    vix_term_structure: str
    yield_curve: str
    is_mock: bool = True
    timestamp: datetime = field(default_factory=datetime.now)


# ─────────────────────────────────────────────────────────────────────────────
# OpenFIGI Client
# ─────────────────────────────────────────────────────────────────────────────
class OpenFIGIClient:
    """Free OpenFIGI REST API — maps tickers to Financial Instrument Global IDs."""
    URL = "https://api.openfigi.com/v3/mapping"
    _cache: Dict[str, SecurityInfo] = {}

    @classmethod
    def lookup(cls, ticker: str) -> SecurityInfo:
        if ticker in cls._cache:
            return cls._cache[ticker]
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("OPENFIGI_API_KEY", "")
        if api_key:
            headers["X-OPENFIGI-APIKEY"] = api_key
        try:
            resp = requests.post(
                cls.URL,
                json=[{"idType": "TICKER", "idValue": ticker, "exchCode": "US"}],
                headers=headers, timeout=5,
            )
            if resp.status_code == 200:
                data = resp.json()
                if data and data[0].get("data"):
                    item = data[0]["data"][0]
                    info = SecurityInfo(
                        ticker=ticker,
                        figi=item.get("figi", ""),
                        name=item.get("name", ticker),
                        exchange=item.get("exchCode", "US"),
                        market_sector=item.get("marketSector", "Equity"),
                        security_type=item.get("securityType", "Common Stock"),
                        composite_figi=item.get("compositeFIGI", ""),
                    )
                    cls._cache[ticker] = info
                    return info
        except Exception as e:
            log.debug(f"OpenFIGI lookup failed for {ticker}: {e}")
        info = SecurityInfo(ticker=ticker, name=ticker, exchange="US",
                            market_sector="Equity", security_type="Common Stock")
        cls._cache[ticker] = info
        return info


# ─────────────────────────────────────────────────────────────────────────────
# OpenBB Provider
# ─────────────────────────────────────────────────────────────────────────────
class OpenBBProvider:
    """OpenBB Platform data provider (pip install openbb). Falls back silently."""

    @staticmethod
    def get_quote(ticker: str) -> Optional[dict]:
        if not _OPENBB:
            return None
        try:
            r = obb.equity.price.quote(symbol=ticker, provider="yfinance")
            if r and r.results:
                q = r.results[0]
                def g(attr, fallback=0):
                    return getattr(q, attr, None) or fallback
                return {
                    "price": g("last_price") or g("price"),
                    "change": g("change"),
                    "change_pct": g("change_percent"),
                    "volume": g("volume"),
                    "bid": g("bid"),
                    "ask": g("ask"),
                    "high": g("high"),
                    "low": g("low"),
                    "open_price": g("open"),
                    "prev_close": g("prev_close"),
                    "market_cap": g("market_cap"),
                }
        except Exception as e:
            log.debug(f"OpenBB quote error [{ticker}]: {e}")
        return None

    @staticmethod
    def get_news(ticker: str, limit: int = 5) -> List[dict]:
        if not _OPENBB:
            return []
        try:
            r = obb.news.company(symbols=ticker, limit=limit, provider="benzinga")
            if r and r.results:
                return [{"title": getattr(x, "headline", ""),
                         "url": getattr(x, "url", ""),
                         "published": str(getattr(x, "date", ""))}
                        for x in r.results]
        except Exception:
            pass
        return []

    @staticmethod
    def get_macro() -> Optional[dict]:
        """Pull VIX and macro data from OpenBB (yfinance)."""
        if not _OPENBB:
            return None
        try:
            vix = obb.equity.price.quote(symbol="^VIX", provider="yfinance")
            dxy = obb.equity.price.quote(symbol="DX-Y.NYB", provider="yfinance")
            res = {}
            if vix and vix.results:
                res["vix"] = float(getattr(vix.results[0], "last_price", 20) or 20)
            if dxy and dxy.results:
                res["dxy"] = float(getattr(dxy.results[0], "last_price", 105) or 105)
            return res if res else None
        except Exception:
            return None


# ─────────────────────────────────────────────────────────────────────────────
# ML Engine
# ─────────────────────────────────────────────────────────────────────────────
class MLEngine:
    """
    K-Means regime clustering + Isolation Forest anomaly detection.
    Feature vector: [total_gex, price_flip_ratio, iv_rank, max_pain_prox, entropy]
    """

    def __init__(self):
        self.kmeans = None
        self.iso_forest = None
        self.scaler = StandardScaler() if _SKLEARN else None
        self.pca = PCA(n_components=2) if _SKLEARN else None
        self._trained = False

    def _synthetic_training_data(self, n: int = 3000) -> np.ndarray:
        rng = np.random.default_rng(42)
        rows = []
        configs = [
            # (total_gex_mean, total_gex_std, flip_mean, flip_std, ivr, ivr_std, mpp, mpp_std, ent, ent_std)
            ( 5e9,  1e9, 0.95, 0.03, 0.25, 0.08, 0.88, 0.05, 0.15, 0.04),  # State 1
            ( 1e9, 0.5e9, 1.01, 0.02, 0.50, 0.10, 0.65, 0.10, 0.38, 0.07),  # State 2
            (-2e9, 0.8e9, 0.99, 0.02, 0.65, 0.10, 0.50, 0.10, 0.52, 0.08),  # State 3
            (-6e9,  2e9, 0.97, 0.03, 0.82, 0.10, 0.32, 0.10, 0.71, 0.07),  # State 4
        ]
        per = n // 4
        for gm, gs, fm, fs, im, is_, pm, ps, em, es in configs:
            for _ in range(per):
                rows.append([
                    rng.normal(gm, gs),
                    rng.normal(fm, fs),
                    np.clip(rng.normal(im, is_), 0, 1),
                    np.clip(rng.normal(pm, ps), 0, 1),
                    np.clip(rng.normal(em, es), 0, 1),
                ])
        return np.array(rows)

    def train(self):
        if not _SKLEARN:
            return
        X = self._synthetic_training_data()
        Xs = self.scaler.fit_transform(X)
        self.kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        self.kmeans.fit(Xs)
        self.iso_forest = IsolationForest(contamination=0.05, random_state=42)
        self.iso_forest.fit(Xs)
        self.pca.fit(Xs)
        self._trained = True

    def classify(self, total_gex: float, price_flip_ratio: float,
                 iv_rank: float, max_pain_prox: float, entropy: float) -> dict:
        if not _SKLEARN or not self._trained:
            return {"cluster": -1, "cluster_name": "N/A",
                    "anomaly_score": 0.5, "pca_x": 0.0, "pca_y": 0.0}
        X = np.array([[total_gex, price_flip_ratio, iv_rank, max_pain_prox, entropy]])
        Xs = self.scaler.transform(X)
        cluster = int(self.kmeans.predict(Xs)[0])
        raw_anom = float(self.iso_forest.decision_function(Xs)[0])
        anomaly_score = float(np.clip(0.5 - raw_anom, 0, 1))
        pca_xy = self.pca.transform(Xs)[0]
        return {
            "cluster": cluster,
            "cluster_name": CLUSTER_NAMES.get(cluster, f"C{cluster}"),
            "anomaly_score": anomaly_score,
            "pca_x": float(pca_xy[0]),
            "pca_y": float(pca_xy[1]),
        }

    def get_pca_grid(self) -> pd.DataFrame:
        """Return 200 random training points projected to 2D for cluster plot."""
        if not _SKLEARN or not self._trained:
            return pd.DataFrame()
        X = self._synthetic_training_data(800)
        Xs = self.scaler.transform(X)
        labels = self.kmeans.predict(Xs)
        coords = self.pca.transform(Xs)
        return pd.DataFrame({
            "pca_x": coords[:, 0], "pca_y": coords[:, 1],
            "cluster": labels,
            "cluster_name": [CLUSTER_NAMES.get(int(l), "") for l in labels],
        })

    def flag_unusual_flow(self, rows: List[dict]) -> List[dict]:
        """Add unusual_score to a list of option-flow dicts."""
        if not _SKLEARN or len(rows) < 5:
            for r in rows:
                r.setdefault("unusual_score", 0.0)
            return rows
        try:
            X = np.array([[r.get("volume", 0), r.get("open_interest", 0),
                           r.get("iv", 0.2)] for r in rows], dtype=float)
            sc = StandardScaler()
            Xs = sc.fit_transform(X)
            iso = IsolationForest(contamination=0.10, random_state=42)
            iso.fit(Xs)
            scores = iso.decision_function(Xs)
            for r, s in zip(rows, scores):
                r["unusual_score"] = float(np.clip(0.5 - s, 0, 1))
        except Exception:
            for r in rows:
                r.setdefault("unusual_score", 0.0)
        return rows


# ─────────────────────────────────────────────────────────────────────────────
# Singleton ML engine
# ─────────────────────────────────────────────────────────────────────────────
_ML = MLEngine()

def get_ml() -> MLEngine:
    if not _ML._trained:
        _ML.train()
    return _ML


# ─────────────────────────────────────────────────────────────────────────────
# Mock Data
# ─────────────────────────────────────────────────────────────────────────────
_rng = np.random.default_rng()

def _mock_quote(ticker: str) -> MarketQuote:
    base = BASE_PRICES.get(ticker, 200.0)
    noise = _rng.uniform(0.97, 1.03)
    price = round(base * noise, 2)
    chg_pct = round(float(_rng.uniform(-3.0, 3.0)), 2)
    chg = round(price * chg_pct / 100, 2)
    return MarketQuote(
        ticker=ticker, price=price, change=chg, change_pct=chg_pct,
        volume=int(_rng.integers(5_000_000, 50_000_000)),
        avg_volume=int(_rng.integers(20_000_000, 60_000_000)),
        bid=round(price - 0.01, 2), ask=round(price + 0.01, 2),
        high=round(price * 1.012, 2), low=round(price * 0.988, 2),
        open_price=round(price * float(_rng.uniform(0.99, 1.01)), 2),
        prev_close=round(base, 2),
        market_cap=round(price * float(_rng.integers(1_000_000_000, 10_000_000_000)), 2),
        iv_rank=round(float(_rng.uniform(0.20, 0.80)), 2),
        gex_state=int(_rng.integers(1, 5)),
        gamma_flip=round(price * 0.99, 2),
        max_pain=round(price * 1.005, 2),
        is_mock=True,
    )


def _mock_gex_snapshot(ticker: str, quote: Optional[MarketQuote] = None) -> GEXSnapshot:
    price = quote.price if quote else BASE_PRICES.get(ticker, 200.0)
    flip = round(price * 0.99, 2)
    strikes = np.arange(price * 0.90, price * 1.10, price * 0.005)
    gex_vals = _rng.normal(0, price * 1e5, len(strikes))
    gex_df = pd.DataFrame({"strike": strikes.round(2), "total_gex": gex_vals})
    state = int(_rng.integers(1, 5))
    probs = {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1}
    ml = get_ml()
    entropy = float(_rng.uniform(0.2, 0.7))
    ml_res = ml.classify(float(gex_vals.sum()), price / flip, 0.5,
                          1 - abs(price - price * 1.005) / price, entropy)
    return GEXSnapshot(
        ticker=ticker, price=price, total_gex=float(gex_vals.sum()),
        gamma_flip=flip, max_pain=round(price * 1.005, 2),
        gex_state=state, state_label=STATE_LABELS.get(state, "UNKNOWN"),
        iv_rank=round(float(_rng.uniform(0.2, 0.8)), 2),
        next_state_probs=probs,
        gex_by_strike=gex_df,
        cluster_label=ml_res["cluster"],
        cluster_name=ml_res["cluster_name"],
        anomaly_score=ml_res["anomaly_score"],
        pca_x=ml_res["pca_x"], pca_y=ml_res["pca_y"],
    )


def _mock_options_flow(ticker: str, n: int = 20) -> List[dict]:
    price = BASE_PRICES.get(ticker, 200.0)
    rows = []
    for _ in range(n):
        otype = random.choice(["CALL", "PUT"])
        strike = round(price * float(_rng.uniform(0.92, 1.08)), 0)
        dte = int(_rng.integers(7, 60))
        expiry = (datetime.now() + timedelta(days=dte)).strftime("%Y-%m-%d")
        iv = float(_rng.uniform(0.18, 0.65))
        delta = float(_rng.uniform(0.10, 0.90)) * (1 if otype == "CALL" else -1)
        vol = int(_rng.integers(100, 50000))
        oi = int(_rng.integers(500, 200000))
        prem = round(float(_rng.uniform(0.20, 5.00)), 2)
        rows.append({
            "ticker": ticker, "strike": strike, "expiry": expiry,
            "option_type": otype, "premium": prem,
            "volume": vol, "open_interest": oi,
            "iv": round(iv, 3), "delta": round(delta, 3),
            "flow_sentiment": "BULLISH" if otype == "CALL" else "BEARISH",
        })
    return get_ml().flag_unusual_flow(rows)


def _mock_macro() -> MacroData:
    vix = round(float(_rng.uniform(18, 28)), 2)
    return MacroData(
        vix=vix,
        vix_9d=round(vix + float(_rng.uniform(-2, 4)), 2),
        vix_3m=round(vix + float(_rng.uniform(-3, 2)), 2),
        dxy=round(float(_rng.uniform(103, 108)), 2),
        us10y=round(float(_rng.uniform(4.10, 4.70)), 3),
        us2y=round(float(_rng.uniform(3.90, 4.60)), 3),
        gold=round(float(_rng.uniform(2700, 2900)), 2),
        oil=round(float(_rng.uniform(68, 80)), 2),
        put_call_ratio=round(float(_rng.uniform(0.70, 1.10)), 2),
        spx_price=round(float(_rng.uniform(5000, 5600)), 2),
        regime="UNCERTAINTY_ELEVATED_VOL",
        regime_name="Elevated Uncertainty",
        stress_index=round(float(_rng.uniform(40, 65)), 1),
        stress_components={
            "vix": float(_rng.uniform(0.3, 0.8)),
            "term_structure": float(_rng.uniform(0.2, 0.6)),
            "put_call": float(_rng.uniform(0.3, 0.7)),
            "yield_curve": float(_rng.uniform(0.2, 0.5)),
            "move": float(_rng.uniform(0.3, 0.7)),
            "credit": float(_rng.uniform(0.2, 0.5)),
            "gold": float(_rng.uniform(0.1, 0.4)),
        },
        vix_term_structure=random.choice(["BACKWARDATION", "FLAT", "CONTANGO"]),
        yield_curve=random.choice(["INVERTED", "FLAT", "NORMAL"]),
        is_mock=True,
    )


def _mock_news(ticker: str) -> List[dict]:
    headlines = {
        "SPY": ["Fed holds rates steady amid inflation concerns",
                "S&P 500 consolidates near all-time highs",
                "Options market pricing elevated vol through FOMC"],
        "QQQ": ["Nasdaq tech rally continues on AI optimism",
                "Mega-cap earnings drive index dispersion",
                "QQQ puts seeing unusual accumulation"],
        "NVDA": ["NVIDIA data center revenue beats estimates",
                 "GPU shortage easing into Q2 2026",
                 "Options skew flips bullish post-earnings"],
        "AAPL": ["Apple Vision Pro supply chain normalizing",
                 "iPhone demand softens in China market",
                 "AAPL buyback program accelerates"],
        "TSLA": ["Tesla Model Y refresh drives order surge",
                 "Cybertruck production hits 1,000/week",
                 "Elon Musk tweets send TSLA volatile"],
    }
    base = headlines.get(ticker, [
        f"{ticker} reports quarterly results above consensus",
        f"Analyst upgrades {ticker} on margin expansion",
        f"Options market sees elevated activity in {ticker}",
    ])
    return [{"title": h, "url": "", "published": datetime.now().strftime("%Y-%m-%d %H:%M")}
            for h in base[:3]]


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def get_security_info(ticker: str) -> SecurityInfo:
    return OpenFIGIClient.lookup(ticker)


def get_quote(ticker: str) -> MarketQuote:
    """Get market quote — OpenBB → trading system → mock."""
    obb_data = OpenBBProvider.get_quote(ticker)
    if obb_data and obb_data.get("price", 0) > 0:
        p = obb_data["price"]
        prev = obb_data.get("prev_close", p)
        chg = round(p - prev, 2)
        chg_pct = round((chg / prev) * 100, 2) if prev else 0.0
        return MarketQuote(
            ticker=ticker, price=round(p, 2),
            change=chg, change_pct=chg_pct,
            volume=int(obb_data.get("volume", 0) or 0),
            avg_volume=int(obb_data.get("volume", 0) or 0),
            bid=round(obb_data.get("bid", p - 0.01), 2),
            ask=round(obb_data.get("ask", p + 0.01), 2),
            high=round(obb_data.get("high", p), 2),
            low=round(obb_data.get("low", p), 2),
            open_price=round(obb_data.get("open_price", p), 2),
            prev_close=round(prev, 2),
            market_cap=float(obb_data.get("market_cap", 0) or 0),
            is_mock=False,
        )

    if _TRADING_SYSTEM:
        try:
            snap = get_market_snapshot(ticker)
            p = snap.get("price", 0)
            base = BASE_PRICES.get(ticker, p)
            q = _mock_quote(ticker)
            q.price = p; q.is_mock = snap.get("is_mock", True)
            q.iv_rank = snap.get("iv_rank", 0.5)
            q.gex_state = snap.get("gex_state", 2)
            q.gamma_flip = snap.get("gamma_flip", p * 0.99)
            q.max_pain = snap.get("max_pain", p * 1.005)
            return q
        except Exception as e:
            log.debug(f"Trading system quote error [{ticker}]: {e}")

    return _mock_quote(ticker)


def get_gex(ticker: str, quote: Optional[MarketQuote] = None) -> GEXSnapshot:
    """Get GEX snapshot with ML cluster label."""
    if _TRADING_SYSTEM:
        try:
            snap = get_market_snapshot(ticker)
            chain_df = snap.get("chain_df", pd.DataFrame())
            price = snap.get("price", BASE_PRICES.get(ticker, 200.0))
            gex_state = snap.get("gex_state", 2)
            gamma_flip = snap.get("gamma_flip", price * 0.99)
            max_pain = snap.get("max_pain", price * 1.005)
            iv_rank = snap.get("iv_rank", 0.5)
            total_gex = snap.get("total_gex", 0.0)

            gex_df = pd.DataFrame()
            if not chain_df.empty:
                gex_by_strike, _, _ = calculate_gex(chain_df, price)
                gex_df = gex_by_strike

            probs = {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1}
            try:
                probs = get_markov_probabilities(gex_state)
            except Exception:
                pass

            ml = get_ml()
            flip_r = price / gamma_flip if gamma_flip else 1.0
            mpp = 1 - abs(price - max_pain) / price if price else 0.5
            entropy = 0.5
            try:
                entropy = compute_markov_entropy(probs)
            except Exception:
                pass
            ml_res = ml.classify(total_gex, flip_r, iv_rank, mpp, entropy)

            return GEXSnapshot(
                ticker=ticker, price=price, total_gex=total_gex,
                gamma_flip=gamma_flip, max_pain=max_pain,
                gex_state=gex_state, state_label=STATE_LABELS.get(gex_state, "UNKNOWN"),
                iv_rank=iv_rank, next_state_probs=probs,
                gex_by_strike=gex_df,
                cluster_label=ml_res["cluster"],
                cluster_name=ml_res["cluster_name"],
                anomaly_score=ml_res["anomaly_score"],
                pca_x=ml_res["pca_x"], pca_y=ml_res["pca_y"],
            )
        except Exception as e:
            log.debug(f"Trading system GEX error [{ticker}]: {e}")

    return _mock_gex_snapshot(ticker, quote)


def get_options_flow(ticker: str) -> List[dict]:
    """Get options flow data with ML anomaly scores."""
    rows = _mock_options_flow(ticker)
    return sorted(rows, key=lambda r: r.get("unusual_score", 0), reverse=True)


def get_macro() -> MacroData:
    """Get macro snapshot — trading system → OpenBB → mock."""
    if _TRADING_SYSTEM:
        try:
            raw = get_macro_snapshot()
            macro = build_macro_snapshot(raw)
            return MacroData(
                vix=macro.vix, vix_9d=macro.vix_9d, vix_3m=macro.vix_3m,
                dxy=macro.dxy, us10y=macro.us10y, us2y=macro.us2y,
                gold=macro.gold, oil=macro.oil,
                put_call_ratio=macro.put_call_ratio, spx_price=macro.spx_price,
                regime=macro.regime, regime_name=macro.regime_name,
                stress_index=macro.stress_index,
                stress_components=macro.stress_components,
                vix_term_structure=macro.vix_term_structure,
                yield_curve=macro.yield_curve, is_mock=macro.is_mock,
            )
        except Exception as e:
            log.debug(f"Trading system macro error: {e}")
    return _mock_macro()


def get_news(ticker: str) -> List[dict]:
    news = OpenBBProvider.get_news(ticker, limit=3)
    return news if news else _mock_news(ticker)


def get_watchlist_bar() -> List[dict]:
    """Lightweight watchlist data for ticker tape."""
    out = []
    for ticker in WATCHLIST:
        try:
            q = get_quote(ticker)
            out.append({"ticker": ticker, "price": q.price,
                        "change_pct": q.change_pct, "volume": q.volume})
        except Exception:
            base = BASE_PRICES.get(ticker, 200.0)
            out.append({"ticker": ticker, "price": base,
                        "change_pct": round(float(_rng.uniform(-2, 2)), 2),
                        "volume": int(_rng.integers(5_000_000, 40_000_000))})
    return out


def get_pca_grid() -> pd.DataFrame:
    return get_ml().get_pca_grid()
