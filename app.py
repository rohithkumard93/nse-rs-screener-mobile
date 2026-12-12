"""
Flask Backend API for NSE RS Screener
Fetches historical data, runs RS calculations, and serves results.
"""

import json
import os
import re
import time
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from flask import Flask, Response, request, send_from_directory
from flask_cors import CORS


def _convert_numpy(obj):
    """Recursively convert numpy types to native Python types for JSON safety."""
    if isinstance(obj, dict):
        return {k: _convert_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert_numpy(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) or np.isinf(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return _convert_numpy(obj.tolist())
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def safe_jsonify(data):
    """Serialize data with full numpy type safety."""
    cleaned = _convert_numpy(data)
    return Response(
        json.dumps(cleaned, ensure_ascii=False),
        mimetype="application/json",
    )

from rs_indicator import (
    screen_stock, calculate_rs, calculate_rs_ma, detect_zero_crossovers,
    compute_technical_analysis, compute_rs_backtest,
)
from nse_stocks import NSE_STOCKS, NIFTY_SYMBOL, get_nse_stocks, fetch_nifty_500_sectors

app = Flask(__name__)
CORS(app)

# ── Cache ─────────────────────────────────────────────────────────────────────
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

_screen_cache: dict = {}      # symbol -> result
_screen_lock = threading.Lock()
_scan_progress: dict = {
    "running": False,
    "total": 0,
    "done": 0,
    "started_at": None,
    "results": [],
    "last_updated": None,
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def fetch_ohlcv(symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Fetch OHLCV data from Yahoo Finance with caching."""
    cache_file = CACHE_DIR / f"{symbol.replace('^','IDX_').replace('.','_')}_{period}.pkl"
    
    # Use cache if < 4 hours old
    if cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < 4 * 3600:
            try:
                return pd.read_pickle(cache_file)
            except Exception:
                pass
    
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval, auto_adjust=True)
        if df is not None and len(df) > 10:
            df.to_pickle(cache_file)
            return df
    except Exception as e:
        print(f"[FETCH ERROR] {symbol}: {e}")
    
    return pd.DataFrame()


def run_full_scan(length: int = 55, ma_length: int = 50,
                  lookback_bars: int = 5, period: str = "2y",
                  universe: str = "nifty500", force_refresh_universe: bool = False,
                  sector: str = "ALL"):
    """Background thread: scan dynamically loaded NSE stocks and cache results."""
    global _scan_progress

    stocks = get_nse_stocks(universe=universe, force_refresh=force_refresh_universe, sector=sector)

    with _screen_lock:
        _scan_progress["running"] = True
        _scan_progress["total"] = len(stocks)
        _scan_progress["done"] = 0
        _scan_progress["started_at"] = datetime.now().isoformat()
        _scan_progress["results"] = []

    print(f"[SCAN] Starting full scan of {len(stocks)} stocks (universe={universe}) …")
    nifty_df = fetch_ohlcv(NIFTY_SYMBOL, period=period)

    if nifty_df.empty:
        with _screen_lock:
            _scan_progress["running"] = False
        print("[SCAN] Could not fetch Nifty data — aborting.")
        return

    def _process_symbol(symbol: str) -> dict:
        try:
            stock_df = fetch_ohlcv(symbol, period=period)
            if stock_df.empty:
                return {"symbol": symbol.replace(".NS", ""), "status": "NO_DATA", "signal": "NONE"}
            return screen_stock(symbol, stock_df, nifty_df, length, ma_length, lookback_bars)
        except Exception as e:
            return {"symbol": symbol.replace(".NS", ""), "status": "ERROR",
                    "signal": "NONE", "error": str(e)}

    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_process_symbol, sym): sym for sym in stocks}
        for future in as_completed(futures):
            results.append(future.result())
            with _screen_lock:
                _scan_progress["done"] = len(results)
                _scan_progress["last_updated"] = datetime.now().isoformat()

    # Sort: bullish crosses first, then bearish
    priority = {"BULLISH_CROSS": 0, "BEARISH_CROSS": 1, "NONE": 2}
    results.sort(key=lambda x: (priority.get(x.get("signal", "NONE"), 2),
                                 abs(x.get("current_rs", 0) or 0) * -1))

    with _screen_lock:
        _scan_progress["running"] = False
        _scan_progress["results"] = results
        _scan_progress["last_updated"] = datetime.now().isoformat()

    print(f"[SCAN] Done. {len(results)} stocks processed.")


# ── Static Mobile UI Routes (Single-Port Deployment for Homedroid / Mobile) ───
BASE_DIR = Path(__file__).resolve().parent


@app.route("/", methods=["GET"])
@app.route("/index.html", methods=["GET"])
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/paper_trading.html", methods=["GET"])
def serve_paper_trading():
    return send_from_directory(BASE_DIR, "paper_trading.html")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return safe_jsonify({"status": "ok", "time": datetime.now().isoformat()})


@app.route("/api/scan/start", methods=["POST"])
def start_scan():
    """Kick off a background scan."""
    if _scan_progress["running"]:
        return safe_jsonify({"status": "already_running", "progress": _scan_progress["done"],
                        "total": _scan_progress["total"]})

    data = request.get_json(silent=True) or {}
    length = int(data.get("length", 55))
    ma_length = int(data.get("ma_length", 50))
    lookback_bars = int(data.get("lookback_bars", 5))
    period = data.get("period", "2y")
    universe = data.get("universe", "nifty500")
    sector = data.get("sector", "ALL")
    refresh_universe = bool(data.get("refresh_universe", False))

    stocks = get_nse_stocks(universe=universe, force_refresh=refresh_universe, sector=sector)

    t = threading.Thread(
        target=run_full_scan,
        args=(length, ma_length, lookback_bars, period, universe, False, sector),
        daemon=True,
    )
    t.start()
    return safe_jsonify({"status": "started", "total": len(stocks), "universe": universe, "sector": sector})


@app.route("/api/scan/progress", methods=["GET"])
def scan_progress():
    """Return current scan progress (lightweight — no results payload)."""
    with _screen_lock:
        snap = {
            "running": bool(_scan_progress["running"]),
            "total": int(_scan_progress["total"]),
            "done": int(_scan_progress["done"]),
            "started_at": _scan_progress["started_at"],
            "last_updated": _scan_progress["last_updated"],
        }
    return safe_jsonify(snap)


@app.route("/api/scan/results", methods=["GET"])
def scan_results():
    """Return final screened results, optionally filtered."""
    signal_filter = request.args.get("signal", "ALL")  # ALL | BULLISH_CROSS | BEARISH_CROSS | BOTH

    with _screen_lock:
        results = list(_scan_progress["results"])
        last_updated = _scan_progress.get("last_updated")

    if signal_filter == "BULLISH_CROSS":
        results = [r for r in results if r.get("signal") == "BULLISH_CROSS" or r.get("just_crossed_above")]
    elif signal_filter == "BEARISH_CROSS":
        results = [r for r in results if r.get("signal") == "BEARISH_CROSS" or r.get("just_crossed_below")]
    elif signal_filter == "BOTH":
        results = [r for r in results if r.get("signal") in ("BULLISH_CROSS", "BEARISH_CROSS")
                   or r.get("just_crossed_above") or r.get("just_crossed_below")]

    return safe_jsonify({"count": len(results), "results": results, "last_updated": last_updated})


@app.route("/api/stock/<symbol>", methods=["GET"])
def stock_detail(symbol):
    """Return detailed RS data for a single stock."""
    length = int(request.args.get("length", 55))
    ma_length = int(request.args.get("ma_length", 50))
    lookback_bars = int(request.args.get("lookback_bars", 5))
    period = request.args.get("period", "2y")

    yf_symbol = f"{symbol}.NS" if not symbol.endswith(".NS") else symbol

    nifty_df = fetch_ohlcv(NIFTY_SYMBOL, period=period)
    stock_df = fetch_ohlcv(yf_symbol, period=period)

    if stock_df.empty or nifty_df.empty:
        return safe_jsonify({"error": "Could not fetch data", "symbol": symbol}), 404

    result = screen_stock(yf_symbol, stock_df, nifty_df, length, ma_length, lookback_bars=lookback_bars)
    result["technical_analysis"] = compute_technical_analysis(stock_df, result)
    result["trendlyne_momentum"] = fetch_trendlyne_momentum(symbol.replace(".NS", ""))
    result["backtest"] = compute_rs_backtest(stock_df, nifty_df, length=length)

    # Build chart data (last 300 bars)
    stock_close = stock_df['Close'].squeeze()
    nifty_close = nifty_df['Close'].squeeze()
    rs_full = calculate_rs(stock_close, nifty_close, length)
    rs_ma_full = calculate_rs_ma(rs_full, ma_length)

    # Align to common index
    common_idx = rs_full.index
    stock_aligned = stock_close.reindex(common_idx).ffill()

    # Price confirmation bubbles (Pine Script: pos_div / neg_div with lengthPriceSMA=50)
    price_sma50 = stock_aligned.rolling(50).mean()
    sma_rising3 = (price_sma50 > price_sma50.shift(1)) & (price_sma50.shift(1) > price_sma50.shift(2))
    sma_falling3 = (price_sma50 < price_sma50.shift(1)) & (price_sma50.shift(1) < price_sma50.shift(2))
    pos_div = sma_rising3 & (stock_aligned >= price_sma50)
    neg_div = sma_falling3 & (stock_aligned < price_sma50)

    tail = slice(-300, None)
    rs_dates = rs_full.index[tail].strftime("%Y-%m-%d").tolist()
    rs_values = [
        round(float(v), 6) if not (np.isnan(v) or np.isinf(v)) else 0.0
        for v in rs_full.iloc[tail].replace([np.inf, -np.inf], np.nan).fillna(0).tolist()
    ]
    rs_ma_values = [
        round(float(v), 6) if not (np.isnan(v) or np.isinf(v)) else None
        for v in rs_ma_full.iloc[tail].replace([np.inf, -np.inf], np.nan).tolist()
    ]
    prices = [float(p) for p in stock_aligned.iloc[tail].tolist()]
    price_dates = stock_aligned.index[tail].strftime("%Y-%m-%d").tolist()
    price_bull_flags = [bool(v) for v in pos_div.iloc[tail].fillna(False).tolist()]
    price_bear_flags = [bool(v) for v in neg_div.iloc[tail].fillna(False).tolist()]

    result["chart"] = {
        "rs_dates": rs_dates,
        "rs_values": rs_values,
        "rs_ma_values": rs_ma_values,
        "prices": prices,
        "price_dates": price_dates,
        "price_bull_flags": price_bull_flags,  # Pine Script pos_div bubbles
        "price_bear_flags": price_bear_flags,  # Pine Script neg_div bubbles
    }
    return safe_jsonify(result)


def fetch_trendlyne_momentum(symbol: str) -> dict:
    """Fetch Trendlyne Momentum Score for an NSE symbol with 4-hour local cache."""
    clean_sym = symbol.replace(".NS", "").strip().upper()
    cache_file = CACHE_DIR / f"tl_{clean_sym}.json"
    if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < 4 * 3600:
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    fallback_url = f"https://trendlyne.com/equity/{clean_sym}/stock/"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
    }
    try:
        resp = requests.get(fallback_url, headers=headers, timeout=10, allow_redirects=True)
        if resp.status_code == 200:
            m = re.search(r'"momentum":\{([^}]+)\}', resp.text)
            if m:
                mom_json = json.loads("{" + m.group(1) + "}")
                out = {
                    "score": float(mom_json.get("score")) if mom_json.get("score") is not None else None,
                    "max": int(mom_json.get("max", 100)),
                    "color": mom_json.get("color", "neutral"),
                    "label": mom_json.get("label", "Available"),
                    "url": resp.url,
                }
                cache_file.write_text(json.dumps(out), encoding="utf-8")
                return out
    except Exception as e:
        print(f"[TRENDLYNE FETCH ERROR] {clean_sym}: {e}")

    return {"score": None, "max": 100, "color": "neutral", "label": "Unavailable", "url": fallback_url}


def _fetch_nifty_fundamentals() -> dict:
    """Fetch NIFTY 50 P/E, P/B, Dividend Yield, Advances/Declines from NSE India."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "*/*",
    }
    try:
        s = requests.Session()
        s.headers.update(headers)
        s.get("https://www.nseindia.com", timeout=10)
        r = s.get("https://www.nseindia.com/api/allIndices", timeout=10)
        if r.status_code == 200:
            for idx in r.json().get("data", []):
                if idx.get("index") == "NIFTY 50":
                    return {
                        "pe": float(idx["pe"]) if idx.get("pe") else None,
                        "pb": float(idx["pb"]) if idx.get("pb") else None,
                        "dy": float(idx["dy"]) if idx.get("dy") else None,
                        "advances": int(idx["advances"]) if idx.get("advances") else None,
                        "declines": int(idx["declines"]) if idx.get("declines") else None,
                        "nse_last": float(idx["last"]) if idx.get("last") else None,
                        "nse_pct": float(idx["percentChange"]) if idx.get("percentChange") is not None else None,
                    }
    except Exception as e:
        print(f"[NIFTY FUNDAMENTALS ERROR] {e}")
    return {}


@app.route("/api/nifty_outlook", methods=["GET"])
def nifty_outlook():
    """Return NIFTY 50 Technical + Fundamental trend and next move outlook."""
    cache_file = CACHE_DIR / "nifty_outlook.json"
    if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < 900:
        try:
            return safe_jsonify(json.loads(cache_file.read_text(encoding="utf-8")))
        except Exception:
            pass

    nifty_df = fetch_ohlcv(NIFTY_SYMBOL, period="2y")
    if nifty_df.empty:
        return safe_jsonify({"error": "Could not fetch NIFTY data"}), 500

    close = nifty_df["Close"].squeeze().astype(float)
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
    chg_pct = ((last_close - prev_close) / prev_close) * 100.0 if prev_close else 0.0

    ta = compute_technical_analysis(
        nifty_df,
        {"signal": "NONE", "current_rs": 0.0, "just_crossed_above": False, "just_crossed_below": False},
    )
    # Determine NIFTY technical trend using EMA20, SMA50, MACD, RSI
    above_ema20 = last_close > ta["ema_20"]
    above_sma50 = last_close > ta["sma_50"]
    above_sma200 = (last_close > ta["sma_200"]) if ta.get("sma_200") else True

    tech_score = 0
    tech_score += 1 if above_ema20 else -1
    tech_score += 1 if above_sma50 else -1
    tech_score += 1 if above_sma200 else -1
    tech_score += 1 if ta["macd_bias"] == "BULLISH" else -1
    tech_score += 1 if ta["rsi_14"] >= 55 else (-1 if ta["rsi_14"] <= 45 else 0)

    fund = _fetch_nifty_fundamentals()
    pe = fund.get("pe")
    pb = fund.get("pb")
    dy = fund.get("dy")
    adv = fund.get("advances")
    dec = fund.get("declines")

    # India VIX
    vix_val = None
    try:
        vix_df = yf.Ticker("^INDIAVIX").history(period="5d")
        if vix_df is not None and not vix_df.empty:
            vix_val = round(float(vix_df["Close"].iloc[-1]), 2)
    except Exception:
        pass

    # Fundamental valuation assessment
    if pe is not None:
        if pe < 19.5:
            val_label = "Undervalued / Attractive"
            fund_score = 1
        elif pe <= 22.5:
            val_label = "Fairly Valued"
            fund_score = 1
        else:
            val_label = "Stretched Valuation"
            fund_score = -1
    else:
        val_label = "Unavailable"
        fund_score = 0

    vix_regime = (
        "Low Vol (Complacent)" if (vix_val is not None and vix_val < 13)
        else "Normal / Healthy" if (vix_val is not None and vix_val <= 18)
        else "Elevated Volatility" if vix_val is not None
        else "Unavailable"
    )

    total_score = tech_score + fund_score
    if total_score >= 3:
        trend = "BULLISH"
        next_move_title = "Bullish Continuation / Buy on Dips"
        next_move_desc = (
            f"NIFTY holds above key moving averages (EMA20 {ta['ema_20']:.0f}, SMA50 {ta['sma_50']:.0f}) "
            f"with {ta['macd_bias']} MACD and RSI at {ta['rsi_14']}. "
            f"Valuation ({f'P/E {pe}' if pe else 'neutral'}) supports upside toward {ta['resistance_20d']:.0f}–{ta['target_1']:.0f} "
            f"as long as {ta['support_20d']:.0f} holds."
        )
    elif total_score <= -2:
        trend = "BEARISH"
        next_move_title = "Bearish Pressure / Sell on Rallies"
        next_move_desc = (
            f"NIFTY trades below key averages (EMA20 {ta['ema_20']:.0f}, SMA50 {ta['sma_50']:.0f}) "
            f"with weak momentum (RSI {ta['rsi_14']}). "
            f"Watch immediate support at {ta['support_20d']:.0f}; a breakdown opens {ta['target_1']:.0f} while {ta['resistance_20d']:.0f} caps rallies."
        )
    else:
        trend = "RANGE-BOUND"
        next_move_title = "Consolidation / Breakout Watch"
        next_move_desc = (
            f"NIFTY is consolidating between Support {ta['support_20d']:.0f} and Resistance {ta['resistance_20d']:.0f} "
            f"(RSI {ta['rsi_14']}, {val_label}). "
            f"Next directional move triggers on a decisive daily close above {ta['resistance_20d']:.0f} (bullish) or below {ta['support_20d']:.0f} (bearish)."
        )

    payload = {
        "last_close": round(fund.get("nse_last") or last_close, 2),
        "change_pct": round(fund.get("nse_pct") if fund.get("nse_pct") is not None else chg_pct, 2),
        "trend": trend,
        "next_move_title": next_move_title,
        "next_move_desc": next_move_desc,
        "rsi_14": ta["rsi_14"],
        "macd_bias": ta["macd_bias"],
        "ema_20": ta["ema_20"],
        "sma_50": ta["sma_50"],
        "sma_200": ta["sma_200"],
        "support_20d": ta["support_20d"],
        "resistance_20d": ta["resistance_20d"],
        "pe": pe,
        "pb": pb,
        "dy": dy,
        "valuation": val_label,
        "vix": vix_val,
        "vix_regime": vix_regime,
        "advances": adv,
        "declines": dec,
    }
    try:
        cache_file.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass
    return safe_jsonify(payload)


@app.route("/api/nifty500_sectors", methods=["GET"])
def nifty500_sectors():
    """Return official NSE 500 sectors and stock counts."""
    refresh = request.args.get("refresh", "false").lower() == "true"
    sectors_map = fetch_nifty_500_sectors(force_refresh=refresh)
    sectors = [
        {"name": name, "count": len(syms)}
        for name, syms in sorted(sectors_map.items(), key=lambda x: -len(x[1]))
    ]
    return safe_jsonify({"sectors": sectors, "total_sectors": len(sectors)})


@app.route("/api/nifty_stocks_list", methods=["GET"])
def nifty_stocks_list():
    universe = request.args.get("universe", "nifty500")
    refresh = request.args.get("refresh", "false").lower() == "true"
    stocks = get_nse_stocks(universe=universe, force_refresh=refresh)
    return safe_jsonify({"universe": universe, "stocks": [s.replace(".NS", "") for s in stocks], "total": len(stocks)})


# ── Paper Trading Persistence & Live Market Engine ────────────────────────────

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
PAPER_TRADES_FILE = DATA_DIR / "paper_trades.json"
_paper_lock = threading.Lock()


def _load_paper_trades() -> list[dict]:
    if not PAPER_TRADES_FILE.exists():
        return []
    try:
        data = json.loads(PAPER_TRADES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_paper_trades(trades: list[dict]) -> None:
    PAPER_TRADES_FILE.write_text(json.dumps(trades, indent=2), encoding="utf-8")


def _fetch_live_quote(yf_symbol: str) -> dict | None:
    """Fetch fresh live price, day high, and day low from Yahoo Finance."""
    try:
        t = yf.Ticker(yf_symbol)
        fi = getattr(t, "fast_info", None)
        if fi is not None:
            lp = fi.get("last_price") if isinstance(fi, dict) else getattr(fi, "last_price", None)
            dh = fi.get("day_high") if isinstance(fi, dict) else getattr(fi, "day_high", None)
            dl = fi.get("day_low") if isinstance(fi, dict) else getattr(fi, "day_low", None)
            if lp and not np.isnan(lp) and float(lp) > 0:
                return {
                    "price": round(float(lp), 2),
                    "day_high": round(float(dh), 2) if dh and not np.isnan(dh) else None,
                    "day_low": round(float(dl), 2) if dl and not np.isnan(dl) else None,
                }
        df = t.history(period="1d", interval="1m")
        if df is None or df.empty:
            df = t.history(period="5d", interval="1d")
        if df is not None and not df.empty:
            return {
                "price": round(float(df["Close"].iloc[-1]), 2),
                "day_high": round(float(df["High"].max()), 2),
                "day_low": round(float(df["Low"].min()), 2),
            }
    except Exception as e:
        print(f"[LIVE PRICE ERROR] {yf_symbol}: {e}")
    return None


def _fetch_live_price(yf_symbol: str) -> float | None:
    """Fetch fresh live/latest price from Yahoo Finance (no 4h cache)."""
    q = _fetch_live_quote(yf_symbol)
    return q["price"] if q else None


def _compute_trade_metrics(trade: dict, live_price: float | None = None) -> dict:
    """Compute live/realized P&L and target/stop-loss exit suggestion."""
    t = dict(trade)
    qty = int(t.get("qty", 1) or 1)
    bought_price = float(t.get("bought_price", 0) or 0)
    bias = t.get("bias", "BULLISH")
    t1 = float(t["target_1"]) if t.get("target_1") is not None else None
    t2 = float(t["target_2"]) if t.get("target_2") is not None else None
    sl = float(t["stop_loss"]) if t.get("stop_loss") is not None else None

    if t.get("status") == "CLOSED":
        sold = float(t.get("sold_price") or bought_price)
        pnl = (sold - bought_price) * qty if bias == "BULLISH" else (bought_price - sold) * qty
        pnl_pct = ((pnl / (bought_price * qty)) * 100.0) if bought_price > 0 else 0.0
        t["current_price"] = sold
        t["live_pnl"] = round(pnl, 2)
        t["live_pnl_pct"] = round(pnl_pct, 2)
        t["exit_value"] = round(sold * qty, 2)
        t["exit_suggestion"] = "CLOSED"
        t["suggestion_type"] = "CLOSED"
        return t

    curr = live_price if live_price is not None else float(t.get("current_price") or bought_price)
    pnl = (curr - bought_price) * qty if bias == "BULLISH" else (bought_price - curr) * qty
    pnl_pct = ((pnl / (bought_price * qty)) * 100.0) if bought_price > 0 else 0.0

    suggestion = "HOLD (In Trade)"
    s_type = "HOLD"
    if bias == "BULLISH":
        if t2 and curr >= t2:
            suggestion = "TARGET 2 HIT — Exit Now"
            s_type = "TARGET_2"
        elif t1 and curr >= t1:
            suggestion = "TARGET 1 HIT — Suggest Exit"
            s_type = "TARGET_1"
        elif sl and (curr < sl if t.get("sl_trailed") else curr <= sl):
            suggestion = "STOP-LOSS HIT — Exit Now"
            s_type = "STOP_LOSS"
    else:
        if t2 and curr <= t2:
            suggestion = "TARGET 2 HIT — Exit Now"
            s_type = "TARGET_2"
        elif t1 and curr <= t1:
            suggestion = "TARGET 1 HIT — Suggest Exit"
            s_type = "TARGET_1"
        elif sl and (curr > sl if t.get("sl_trailed") else curr >= sl):
            suggestion = "STOP-LOSS HIT — Exit Now"
            s_type = "STOP_LOSS"

    t["current_price"] = round(curr, 2)
    t["live_pnl"] = round(pnl, 2)
    t["live_pnl_pct"] = round(pnl_pct, 2)
    t["exit_suggestion"] = suggestion
    t["suggestion_type"] = s_type
    return t


@app.route("/api/paper_trades", methods=["GET"])
def list_paper_trades():
    """
    Return all persisted paper trades; if live=true, refresh open positions live.
    Supports trailing_sl=true (trails SL to bought_price at T1) and auto_exit=true.
    """
    fetch_live = request.args.get("live", "false").lower() == "true"
    trailing_sl = request.args.get("trailing_sl", "false").lower() == "true"
    auto_exit = request.args.get("auto_exit", "false").lower() == "true"

    with _paper_lock:
        trades = _load_paper_trades()

    live_quotes = {}
    if fetch_live:
        open_syms = list({f"{t['symbol']}.NS" for t in trades if t.get("status") == "OPEN"})
        if open_syms:
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = {ex.submit(_fetch_live_quote, s): s for s in open_syms}
                for fut in as_completed(futs):
                    sym = futs[fut]
                    live_quotes[sym] = fut.result()

    # Apply live prices, day high/low, trailing SL, and optional auto-exit
    if fetch_live and live_quotes:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with _paper_lock:
            cur_trades = _load_paper_trades()
            for ct in cur_trades:
                if ct.get("status") != "OPEN":
                    continue
                q = live_quotes.get(f"{ct['symbol']}.NS")
                if not q:
                    continue
                lp = q["price"]
                ct["current_price"] = lp
                if q.get("day_high") is not None:
                    ct["day_high"] = q["day_high"]
                if q.get("day_low") is not None:
                    ct["day_low"] = q["day_low"]
                metrics = _compute_trade_metrics(ct, lp)
                s_type = metrics.get("suggestion_type")

                # Trailing Stop-Loss: move SL to breakeven when Target 1 is hit
                if trailing_sl and s_type in ("TARGET_1", "TARGET_2") and not ct.get("sl_trailed"):
                    ct["stop_loss"] = float(ct["bought_price"])
                    ct["sl_trailed"] = True

                # Auto-Exit on Target 2 or Stop-Loss (or Target 1 if trailing_sl is off)
                should_exit = (
                    s_type in ("TARGET_2", "STOP_LOSS")
                    or (s_type == "TARGET_1" and not trailing_sl)
                )
                if auto_exit and should_exit:
                    qty = int(ct.get("qty", 1) or 1)
                    ct["sold_price"] = lp
                    ct["exit_value"] = round(lp * qty, 2)
                    ct["exit_at"] = now_str
                    ct["status"] = "CLOSED"
                    ct["auto_exited"] = True
            _save_paper_trades(cur_trades)
            trades = cur_trades

    enriched = []
    open_pnl = 0.0
    realized_pnl = 0.0
    closed_trades = []
    for tr in trades:
        yf_sym = f"{tr['symbol']}.NS"
        q = live_quotes.get(yf_sym)
        lp = q["price"] if q else None
        item = _compute_trade_metrics(tr, lp)
        if q:
            if q.get("day_high") is not None:
                item["day_high"] = q["day_high"]
            if q.get("day_low") is not None:
                item["day_low"] = q["day_low"]
        enriched.append(item)
        if item.get("status") == "OPEN":
            open_pnl += item.get("live_pnl", 0.0)
        else:
            realized_pnl += item.get("live_pnl", 0.0)
            closed_trades.append(item)

    # Analytics & Cumulative Equity Curve over closed trades
    closed_sorted = sorted(closed_trades, key=lambda x: x.get("exit_at") or "")
    wins = [c for c in closed_sorted if c.get("live_pnl", 0) > 0]
    losses = [c for c in closed_sorted if c.get("live_pnl", 0) < 0]
    gross_profit = sum(c["live_pnl"] for c in wins)
    gross_loss = abs(sum(c["live_pnl"] for c in losses))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (round(gross_profit, 2) if gross_profit > 0 else 0.0)
    win_rate = round((len(wins) / len(closed_sorted)) * 100.0, 1) if closed_sorted else 0.0
    avg_win = (gross_profit / len(wins)) if wins else 0.0
    avg_loss = (gross_loss / len(losses)) if losses else 0.0
    avg_rr = round(avg_win / avg_loss, 2) if avg_loss > 0 else (round(avg_win, 2) if avg_win > 0 else 0.0)

    cum = 0.0
    equity_curve = []
    for c in closed_sorted:
        cum += c.get("live_pnl", 0.0)
        equity_curve.append({
            "label": f"{c['symbol']} ({(c.get('exit_at') or '')[5:16]})",
            "pnl": round(c.get("live_pnl", 0.0), 2),
            "cumulative_pnl": round(cum, 2),
        })

    return safe_jsonify({
        "trades": enriched,
        "summary": {
            "total_trades": len(enriched),
            "open_count": sum(1 for x in enriched if x.get("status") == "OPEN"),
            "closed_count": len(closed_sorted),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": win_rate,
            "profit_factor": profit_factor,
            "avg_rr": avg_rr,
            "open_pnl": round(open_pnl, 2),
            "realized_pnl": round(realized_pnl, 2),
            "total_pnl": round(open_pnl + realized_pnl, 2),
            "equity_curve": equity_curve,
            "polled_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    })


@app.route("/api/paper_trades/add", methods=["POST"])
def add_paper_trade():
    """Add a stock to persistent paper trading."""
    data = request.get_json(silent=True) or {}
    symbol = str(data.get("symbol", "")).replace(".NS", "").strip().upper()
    if not symbol:
        return safe_jsonify({"error": "Symbol is required"}), 400

    qty = int(data.get("qty", 1) or 1)
    bought_price = data.get("bought_price")
    if bought_price is None:
        bought_price = _fetch_live_price(f"{symbol}.NS")
    if bought_price is None:
        return safe_jsonify({"error": "Could not determine bought price"}), 400

    bought_price = round(float(bought_price), 2)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    trade = {
        "id": uuid.uuid4().hex[:10],
        "symbol": symbol,
        "qty": qty,
        "bias": data.get("bias", "BULLISH"),
        "rating": data.get("rating", "BUY"),
        "bought_price": bought_price,
        "bought_at": now_str,
        "current_price": bought_price,
        "target_1": round(float(data["target_1"]), 2) if data.get("target_1") is not None else None,
        "target_2": round(float(data["target_2"]), 2) if data.get("target_2") is not None else None,
        "stop_loss": round(float(data["stop_loss"]), 2) if data.get("stop_loss") is not None else None,
        "sold_price": None,
        "exit_value": None,
        "exit_at": None,
        "status": "OPEN",
    }

    with _paper_lock:
        trades = _load_paper_trades()
        trades.insert(0, trade)
        _save_paper_trades(trades)

    return safe_jsonify({"status": "added", "trade": _compute_trade_metrics(trade)})


@app.route("/api/paper_trades/<trade_id>/exit", methods=["POST"])
def exit_paper_trade(trade_id):
    """Exit an open paper trade (full or partial qty), recording sold price, exit value, and exit date & time."""
    data = request.get_json(silent=True) or {}
    with _paper_lock:
        trades = _load_paper_trades()
        target_trade = next((t for t in trades if t.get("id") == trade_id), None)
        if not target_trade:
            return safe_jsonify({"error": "Trade not found"}), 404

    sold_price = data.get("sold_price")
    if sold_price is None:
        sold_price = _fetch_live_price(f"{target_trade['symbol']}.NS")
    if sold_price is None:
        sold_price = target_trade.get("current_price") or target_trade.get("bought_price")

    sold_price = round(float(sold_price), 2)
    full_qty = int(target_trade.get("qty", 1) or 1)
    exit_qty = int(data.get("exit_qty") or full_qty)
    exit_qty = max(1, min(exit_qty, full_qty))
    exit_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    updated = None
    with _paper_lock:
        trades = _load_paper_trades()
        for idx, t in enumerate(trades):
            if t.get("id") == trade_id:
                if exit_qty < full_qty:
                    # Partial exit: reduce remaining qty & trail SL to cost, create closed child record
                    t["qty"] = full_qty - exit_qty
                    t["stop_loss"] = float(t["bought_price"])
                    t["sl_trailed"] = True
                    closed_part = dict(t)
                    closed_part["id"] = uuid.uuid4().hex[:10]
                    closed_part["qty"] = exit_qty
                    closed_part["sold_price"] = sold_price
                    closed_part["current_price"] = sold_price
                    closed_part["exit_value"] = round(sold_price * exit_qty, 2)
                    closed_part["exit_at"] = exit_at
                    closed_part["status"] = "CLOSED"
                    closed_part["partial_exit"] = True
                    trades.insert(idx + 1, closed_part)
                    updated = _compute_trade_metrics(closed_part)
                else:
                    t["sold_price"] = sold_price
                    t["current_price"] = sold_price
                    t["exit_value"] = round(sold_price * full_qty, 2)
                    t["exit_at"] = exit_at
                    t["status"] = "CLOSED"
                    updated = _compute_trade_metrics(t)
                break
        _save_paper_trades(trades)

    return safe_jsonify({"status": "exited", "trade": updated})


@app.route("/api/paper_trades/<trade_id>", methods=["DELETE"])
def delete_paper_trade(trade_id):
    """Remove a paper trade entry."""
    with _paper_lock:
        trades = _load_paper_trades()
        new_trades = [t for t in trades if t.get("id") != trade_id]
        _save_paper_trades(new_trades)
    return safe_jsonify({"status": "deleted", "id": trade_id})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("=" * 60)
    print("  NSE RS Screener (Mobile / Homedroid) — UI + API")
    print(f"  http://0.0.0.0:{port}")
    print("=" * 60)
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)