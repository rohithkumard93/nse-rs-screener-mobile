"""
Relative Strength Indicator logic (ported from Pine Script)
Matches the Pine Script indicator by bharatTrader.

Formula:
  RS = (stock_close / stock_close[length]) / (nifty_close / nifty_close[length]) - 1

Zero-line crossover detection:
  - Bullish Crossover: RS crosses from below 0 to above 0 (buy signal)
  - Bearish Crossover: RS crosses from above 0 to below 0 (sell signal)
"""

import numpy as np
import pandas as pd


def calculate_rs(stock_close: pd.Series, benchmark_close: pd.Series, length: int = 123) -> pd.Series:
    """
    Calculate the Relative Strength of a stock vs benchmark (Nifty).
    
    Args:
        stock_close: Daily close prices of the stock
        benchmark_close: Daily close prices of Nifty index
        length: Lookback period (default 123, same as Pine Script default)
    
    Returns:
        RS series aligned with input index
    """
    # Align both series on common dates
    combined = pd.DataFrame({
        'stock': stock_close,
        'bench': benchmark_close
    }).dropna()
    
    if len(combined) < length + 2:
        return pd.Series(dtype=float)
    
    stock = combined['stock']
    bench = combined['bench']
    
    # Pine Script formula: res = baseSymbol / baseSymbol[length] / (comparativeSymbol / comparativeSymbol[length]) - 1
    stock_ratio = stock / stock.shift(length)
    bench_ratio = bench / bench.shift(length)
    rs = (stock_ratio / bench_ratio) - 1
    
    return rs.dropna()


def calculate_rs_ma(rs: pd.Series, ma_length: int = 50) -> pd.Series:
    """Calculate Simple Moving Average of RS."""
    return rs.rolling(window=ma_length).mean()


def detect_zero_crossovers(rs: pd.Series, lookback_bars: int = 5) -> dict:
    """
    Detect zero-line crossovers in the RS indicator.
    
    Args:
        rs: RS series
        lookback_bars: Number of recent bars to check for crossover
    
    Returns:
        dict with crossover details
    """
    if len(rs) < 2:
        return {"signal": "NONE", "current_rs": None, "prev_rs": None}
    
    current_rs = rs.iloc[-1]
    prev_rs = rs.iloc[-2]
    
    # Check for recent crossovers within lookback_bars
    signal = "NONE"
    crossover_bar = None
    
    # Look at recent bars for crossover
    recent = rs.iloc[-lookback_bars:] if len(rs) >= lookback_bars else rs
    
    for i in range(1, len(recent)):
        prev = recent.iloc[i - 1]
        curr = recent.iloc[i]
        if prev <= 0 and curr > 0:
            signal = "BULLISH_CROSS"  # Crossed above 0
            crossover_bar = i
        elif prev >= 0 and curr < 0:
            signal = "BEARISH_CROSS"  # Crossed below 0
            crossover_bar = i
    
    # If last bar itself is the crossover
    is_just_crossed_above = prev_rs <= 0 and current_rs > 0
    is_just_crossed_below = prev_rs >= 0 and current_rs < 0
    
    return {
        "signal": signal,
        "current_rs": round(float(current_rs), 6) if not np.isnan(current_rs) else None,
        "prev_rs": round(float(prev_rs), 6) if not np.isnan(prev_rs) else None,
        "just_crossed_above": bool(is_just_crossed_above),
        "just_crossed_below": bool(is_just_crossed_below),
        "crossover_bar_index": int(crossover_bar) if crossover_bar is not None else None,
    }


def screen_stock(symbol: str, stock_df: pd.DataFrame, nifty_df: pd.DataFrame,
                 length: int = 123, ma_length: int = 50,
                 lookback_bars: int = 5) -> dict:
    """
    Full RS screening for a single stock.
    
    Returns:
        dict with all screening results
    """
    try:
        stock_close = stock_df['Close'].squeeze()
        nifty_close = nifty_df['Close'].squeeze()

        rs = calculate_rs(stock_close, nifty_close, length)
        
        if len(rs) < 2:
            return {"symbol": symbol, "status": "INSUFFICIENT_DATA", "signal": "NONE"}

        rs_ma = calculate_rs_ma(rs, ma_length)
        crossover = detect_zero_crossovers(rs, lookback_bars)
        
            # MA trend (Pine Script: ma_rising = ta.rising(sma_res, 3))
        ma_rising = False
        ma_falling = False
        if len(rs_ma.dropna()) >= 3:
            last_ma = rs_ma.dropna().iloc[-3:]
            ma_rising = bool(float(last_ma.iloc[-1]) > float(last_ma.iloc[-2]) > float(last_ma.iloc[-3]))
            ma_falling = bool(float(last_ma.iloc[-1]) < float(last_ma.iloc[-2]) < float(last_ma.iloc[-3]))

        # Price confirmation (Pine Script: pos_div / neg_div)
        price_sma = stock_close.rolling(50).mean()
        price_rising = False
        price_falling = False
        if len(price_sma.dropna()) >= 3:
            last_price = float(stock_close.iloc[-1])
            last_sma = float(price_sma.iloc[-1])
            sma_3 = price_sma.dropna().iloc[-3:]
            rising_sma = bool(float(sma_3.iloc[-1]) > float(sma_3.iloc[-2]) > float(sma_3.iloc[-3]))
            falling_sma = bool(float(sma_3.iloc[-1]) < float(sma_3.iloc[-2]) < float(sma_3.iloc[-3]))
            price_rising = rising_sma and last_price >= last_sma
            price_falling = falling_sma and last_price < last_sma

        # RS history for sparkline (last 60 values)
        rs_history = rs.iloc[-60:].replace([np.inf, -np.inf], np.nan).dropna()
        rs_history_list = [round(v, 5) for v in rs_history.tolist()]

        return {
            "symbol": symbol.replace(".NS", ""),
            "yf_symbol": symbol,
            "status": "OK",
            "signal": crossover["signal"],
            "current_rs": crossover["current_rs"],
            "prev_rs": crossover["prev_rs"],
            "just_crossed_above": bool(crossover["just_crossed_above"]),
            "just_crossed_below": bool(crossover["just_crossed_below"]),
            "ma_rising": bool(ma_rising),
            "ma_falling": bool(ma_falling),
            "price_confirmation_bullish": bool(price_rising),
            "price_confirmation_bearish": bool(price_falling),
            "rs_history": rs_history_list,
            "rs_ma_current": round(float(rs_ma.dropna().iloc[-1]), 6) if len(rs_ma.dropna()) > 0 else None,
            "last_close": round(float(stock_close.iloc[-1]), 2),
        }
    except Exception as e:
        return {"symbol": symbol.replace(".NS", ""), "yf_symbol": symbol, "status": "ERROR", "signal": "NONE", "error": str(e)}


def compute_technical_analysis(stock_df: pd.DataFrame, rs_result: dict) -> dict:
    """
    Compute full institutional-style technical analysis, support/resistance,
    and actionable Target / Stop-Loss levels from OHLCV + RS signal.
    """
    close = stock_df["Close"].squeeze().astype(float)
    high = stock_df["High"].squeeze().astype(float) if "High" in stock_df else close
    low = stock_df["Low"].squeeze().astype(float) if "Low" in stock_df else close
    vol = stock_df["Volume"].squeeze().astype(float) if "Volume" in stock_df else pd.Series(0.0, index=close.index)

    entry = float(close.iloc[-1])

    # Moving averages
    ema_20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    sma_50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else float(close.mean())
    sma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs_rsi = gain / loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs_rsi))
    rsi_14 = float(rsi_series.iloc[-1]) if not np.isnan(rsi_series.iloc[-1]) else 50.0

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_val = float(macd_line.iloc[-1])
    macd_sig_val = float(macd_sig.iloc[-1])
    macd_hist = macd_val - macd_sig_val
    macd_bias = "BULLISH" if macd_val > macd_sig_val else "BEARISH"

    # ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_val = float(tr.rolling(14).mean().iloc[-1]) if len(tr) >= 14 else float(tr.mean())
    if np.isnan(atr_val) or atr_val <= 0:
        atr_val = entry * 0.02
    atr_pct = (atr_val / entry) * 100.0

    # Volume vs 20d avg
    vol_avg20 = float(vol.rolling(20).mean().iloc[-1]) if len(vol) >= 20 else float(vol.mean())
    vol_curr = float(vol.iloc[-1]) if len(vol) > 0 else 0.0
    vol_ratio = (vol_curr / vol_avg20) if vol_avg20 > 0 else 1.0

    # Support / Resistance & 52W High/Low
    support_20d = float(low.iloc[-20:].min())
    resistance_20d = float(high.iloc[-20:].max())
    high_52w = float(high.iloc[-252:].max()) if len(high) >= 252 else float(high.max())
    low_52w = float(low.iloc[-252:].min()) if len(low) >= 252 else float(low.min())

    # Determine bias from RS crossover & current RS
    signal = rs_result.get("signal", "NONE")
    curr_rs = rs_result.get("current_rs") or 0.0
    just_bull = bool(rs_result.get("just_crossed_above"))
    just_bear = bool(rs_result.get("just_crossed_below"))
    price_bull = bool(rs_result.get("price_confirmation_bullish"))
    price_bear = bool(rs_result.get("price_confirmation_bearish"))

    is_bullish = (signal == "BULLISH_CROSS") or just_bull or (signal == "NONE" and curr_rs >= 0)

    if is_bullish:
        bias = "BULLISH"
        # Stop-loss below recent swing low or 1.5x ATR, clamped to [1.0*ATR, 2.5*ATR] risk
        atr_sl = entry - 1.5 * atr_val
        swing_sl = support_20d * 0.995
        stop_loss = max(swing_sl, entry - 2.5 * atr_val)
        stop_loss = min(stop_loss, entry - 1.0 * atr_val)
        if stop_loss <= 0:
            stop_loss = atr_sl
        risk = max(entry - stop_loss, entry * 0.01)
        target_1 = max(entry + 1.5 * risk, resistance_20d if resistance_20d > entry * 1.01 else entry + 1.5 * risk)
        target_2 = max(entry + 2.5 * risk, target_1 + 1.0 * risk)
    else:
        bias = "BEARISH"
        swing_sl = resistance_20d * 1.005
        stop_loss = min(swing_sl, entry + 2.5 * atr_val)
        stop_loss = max(stop_loss, entry + 1.0 * atr_val)
        risk = max(stop_loss - entry, entry * 0.01)
        target_1 = min(entry - 1.5 * risk, support_20d if support_20d < entry * 0.99 else entry - 1.5 * risk)
        target_2 = min(entry - 2.5 * risk, target_1 - 1.0 * risk)
        target_1 = max(target_1, 0.01)
        target_2 = max(target_2, 0.01)

    risk_pct = (abs(entry - stop_loss) / entry) * 100.0
    reward_1_pct = (abs(target_1 - entry) / entry) * 100.0
    reward_2_pct = (abs(target_2 - entry) / entry) * 100.0
    rr_1 = reward_1_pct / risk_pct if risk_pct > 0 else 1.5
    rr_2 = reward_2_pct / risk_pct if risk_pct > 0 else 2.5

    # Conviction score (-5 to +5)
    score = 0
    score += 2 if (just_bull or signal == "BULLISH_CROSS") else (-2 if (just_bear or signal == "BEARISH_CROSS") else (1 if curr_rs >= 0 else -1))
    score += 1 if entry > ema_20 else -1
    score += 1 if entry > sma_50 else -1
    score += 1 if macd_bias == "BULLISH" else -1
    if is_bullish and price_bull:
        score += 1
    elif (not is_bullish) and price_bear:
        score -= 1

    if score >= 4:
        rating = "STRONG BUY"
    elif score >= 2:
        rating = "BUY"
    elif score <= -4:
        rating = "STRONG SELL"
    elif score <= -2:
        rating = "SELL"
    else:
        rating = "HOLD / WATCH"

    # Analyst commentary bullets
    rsi_zone = (
        "Overbought (>70)" if rsi_14 >= 70
        else "Bullish Momentum (55–70)" if rsi_14 >= 55
        else "Neutral (40–55)" if rsi_14 >= 40
        else "Oversold (<30)" if rsi_14 <= 30
        else "Weak (<40)"
    )
    ma_stack = (
        "Price > EMA20 & SMA50 (Bullish Structure)" if (entry > ema_20 and entry > sma_50)
        else "Price < EMA20 & SMA50 (Bearish Structure)" if (entry < ema_20 and entry < sma_50)
        else "Mixed MA Structure (Consolidation)"
    )

    summary_points = [
        f"RS vs NIFTY is {curr_rs:+.4f} ({'outperforming' if curr_rs >= 0 else 'underperforming'} index"
        + (", fresh zero-line crossover!" if (just_bull or just_bear) else ")"),
        f"Trend Structure: {ma_stack} — EMA20 ₹{ema_20:.2f}, SMA50 ₹{sma_50:.2f}"
        + (f", SMA200 ₹{sma_200:.2f}" if sma_200 else ""),
        f"Momentum: RSI(14) at {rsi_14:.1f} [{rsi_zone}] | MACD {macd_bias} (Hist {macd_hist:+.2f})",
        f"Volatility & Volume: ATR(14) ₹{atr_val:.2f} ({atr_pct:.2f}%) | Volume {vol_ratio:.2f}x 20-day avg",
        f"Key Levels: 20D Support ₹{support_20d:.2f} | 20D Resistance ₹{resistance_20d:.2f} | 52W Range ₹{low_52w:.2f}–₹{high_52w:.2f}",
    ]

    return {
        "bias": bias,
        "rating": rating,
        "score": int(score),
        "entry": round(entry, 2),
        "stop_loss": round(stop_loss, 2),
        "target_1": round(target_1, 2),
        "target_2": round(target_2, 2),
        "risk_pct": round(risk_pct, 2),
        "reward_1_pct": round(reward_1_pct, 2),
        "reward_2_pct": round(reward_2_pct, 2),
        "risk_reward_1": round(rr_1, 2),
        "risk_reward_2": round(rr_2, 2),
        "rsi_14": round(rsi_14, 1),
        "rsi_zone": rsi_zone,
        "ema_20": round(ema_20, 2),
        "sma_50": round(sma_50, 2),
        "sma_200": round(sma_200, 2) if sma_200 else None,
        "macd": round(macd_val, 2),
        "macd_signal": round(macd_sig_val, 2),
        "macd_hist": round(macd_hist, 2),
        "macd_bias": macd_bias,
        "atr_14": round(atr_val, 2),
        "atr_pct": round(atr_pct, 2),
        "vol_ratio": round(vol_ratio, 2),
        "support_20d": round(support_20d, 2),
        "resistance_20d": round(resistance_20d, 2),
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "summary_points": summary_points,
    }


def compute_rs_backtest(stock_df: pd.DataFrame, nifty_df: pd.DataFrame,
                        length: int = 55, hold_days: int = 20) -> dict:
    """
    Backtest historical RS zero-line crossovers on the given stock over the
    available OHLCV window.
    """
    stock_close = stock_df["Close"].squeeze().astype(float)
    nifty_close = nifty_df["Close"].squeeze().astype(float)
    rs = calculate_rs(stock_close, nifty_close, length)

    if len(rs) < 10:
        return {"total_trades": 0, "win_rate_pct": 0.0, "avg_return_10d_pct": 0.0,
                "avg_return_20d_pct": 0.0, "max_drawdown_pct": 0.0, "recent_trades": []}

    aligned_close = stock_close.reindex(rs.index).ffill()
    trades = []
    i = 1
    n = len(rs)
    cooldown = 5  # avoid duplicate whipsaw entries within 5 bars

    while i < n - 2:
        prev_v = float(rs.iloc[i - 1])
        curr_v = float(rs.iloc[i])
        direction = None
        if prev_v <= 0 and curr_v > 0:
            direction = "BULLISH"
        elif prev_v >= 0 and curr_v < 0:
            direction = "BEARISH"

        if direction:
            entry_p = float(aligned_close.iloc[i])
            entry_dt = rs.index[i].strftime("%Y-%m-%d")
            idx_10 = min(i + 10, n - 1)
            idx_20 = min(i + hold_days, n - 1)
            p10 = float(aligned_close.iloc[idx_10])
            p20 = float(aligned_close.iloc[idx_20])

            if direction == "BULLISH":
                ret_10 = ((p10 - entry_p) / entry_p) * 100.0
                ret_20 = ((p20 - entry_p) / entry_p) * 100.0
                window_prices = aligned_close.iloc[i:idx_20 + 1]
                dd = ((float(window_prices.min()) - entry_p) / entry_p) * 100.0
            else:
                ret_10 = ((entry_p - p10) / entry_p) * 100.0
                ret_20 = ((entry_p - p20) / entry_p) * 100.0
                window_prices = aligned_close.iloc[i:idx_20 + 1]
                dd = ((entry_p - float(window_prices.max())) / entry_p) * 100.0

            trades.append({
                "date": entry_dt,
                "direction": direction,
                "entry_price": round(entry_p, 2),
                "exit_price_20d": round(p20, 2),
                "ret_10d_pct": round(ret_10, 2),
                "ret_20d_pct": round(ret_20, 2),
                "drawdown_pct": round(dd, 2),
                "win": bool(ret_20 > 0),
            })
            i += cooldown
            continue
        i += 1

    if not trades:
        return {"total_trades": 0, "win_rate_pct": 0.0, "avg_return_10d_pct": 0.0,
                "avg_return_20d_pct": 0.0, "max_drawdown_pct": 0.0, "recent_trades": []}

    wins = sum(1 for t in trades if t["win"])
    rets_10 = [t["ret_10d_pct"] for t in trades]
    rets_20 = [t["ret_20d_pct"] for t in trades]
    dds = [t["drawdown_pct"] for t in trades]

    return {
        "total_trades": len(trades),
        "wins": wins,
        "win_rate_pct": round((wins / len(trades)) * 100.0, 1),
        "avg_return_10d_pct": round(float(np.mean(rets_10)), 2),
        "avg_return_20d_pct": round(float(np.mean(rets_20)), 2),
        "best_trade_pct": round(float(max(rets_20)), 2),
        "worst_trade_pct": round(float(min(rets_20)), 2),
        "max_drawdown_pct": round(float(min(dds)), 2),
        "recent_trades": list(reversed(trades[-6:])),
    }