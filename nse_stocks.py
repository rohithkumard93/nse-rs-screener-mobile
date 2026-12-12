"""
Dynamic NSE Stock Universe Loader
Fetches NSE listed equities, Nifty 500, and 52-week high stocks on a daily basis
with local daily caching and offline fallback.
"""

import io
import json
import re
from datetime import date
from pathlib import Path

import pandas as pd
import requests

NIFTY_SYMBOL = "^NSEI"

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
}

# Offline fallback universe (used only if NSE India is unreachable)
FALLBACK_NSE_STOCKS = [
    # Nifty 50
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "BHARTIARTL.NS", "ICICIBANK.NS",
    "INFOSYS.NS", "SBIN.NS", "HINDUNILVR.NS", "ITC.NS", "LT.NS",
    "KOTAKBANK.NS", "AXISBANK.NS", "BAJFINANCE.NS", "ASIANPAINT.NS", "MARUTI.NS",
    "SUNPHARMA.NS", "TITAN.NS", "NESTLEIND.NS", "ULTRACEMCO.NS", "WIPRO.NS",
    "ONGC.NS", "NTPC.NS", "POWERGRID.NS", "M&M.NS", "TATAMOTORS.NS",
    "HCLTECH.NS", "BAJAJFINSV.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "ADANIENT.NS",
    "ADANIPORTS.NS", "COALINDIA.NS", "HINDALCO.NS", "BPCL.NS", "INDUSINDBK.NS",
    "GRASIM.NS", "DRREDDY.NS", "APOLLOHOSP.NS", "CIPLA.NS", "EICHERMOT.NS",
    "BRITANNIA.NS", "DIVISLAB.NS", "HEROMOTOCO.NS", "SHREECEM.NS", "TATACONSUM.NS",
    "SBILIFE.NS", "HDFCLIFE.NS", "BAJAJ-AUTO.NS", "UPL.NS", "TECHM.NS",
    # Nifty Next 50 / Midcap
    "ADANIGREEN.NS", "ADANITRANS.NS", "AMBUJACEM.NS", "AUROPHARMA.NS",
    "BANDHANBNK.NS", "BERGEPAINT.NS", "BIOCON.NS", "BOSCHLTD.NS", "CANBK.NS",
    "CHOLAFIN.NS", "COLPAL.NS", "CONCOR.NS", "DABUR.NS", "DLF.NS",
    "FEDERALBNK.NS", "GAIL.NS", "GODREJCP.NS", "GODREJPROP.NS", "HAVELLS.NS",
    "HDFC.NS", "HINDPETRO.NS", "ICICIGI.NS", "ICICIPRULI.NS", "IDFCFIRSTB.NS",
    "INDHOTEL.NS", "INDUSTOWER.NS", "IOC.NS", "IRCTC.NS", "JUBLFOOD.NS",
    "LICI.NS", "LTIM.NS", "LTTS.NS", "LUPIN.NS", "MARICO.NS",
    "MAXHEALTH.NS", "MCDOWELL-N.NS", "MFSL.NS", "MOTHERSON.NS", "MPHASIS.NS",
    "MRF.NS", "NMDC.NS", "OFSS.NS", "PAGEIND.NS", "PERSISTENT.NS",
    "PETRONET.NS", "PIIND.NS", "PNB.NS", "POLYCAB.NS", "RECLTD.NS",
    "SAIL.NS", "SRF.NS", "SUNTV.NS", "TATACOMM.NS", "TATAELXSI.NS",
    "TRENT.NS", "TORNTPHARM.NS", "VOLTAS.NS", "WHIRLPOOL.NS", "ZOMATO.NS",
    # Additional popular NSE stocks
    "ABCAPITAL.NS", "ALKEM.NS", "APOLLOTYRE.NS", "ASHOKLEY.NS", "ASTRAL.NS",
    "AUBANK.NS", "AWL.NS", "BALKRISIND.NS", "BATAINDIA.NS", "BEL.NS",
    "BHARATFORG.NS", "BHEL.NS", "CEAT.NS", "CG.NS", "COFORGE.NS",
    "CROMPTON.NS", "CUMMINSIND.NS", "DEEPAKNTR.NS", "DIXON.NS", "ESCORTS.NS",
    "EXIDEIND.NS", "FLUOROCHEM.NS", "FORTIS.NS", "GLENMARK.NS", "GNFC.NS",
    "GRANULES.NS", "GSPL.NS", "HDFCAMC.NS", "HONAUT.NS", "INDIAMART.NS",
    "INDIANB.NS", "INDIGO.NS", "JKCEMENT.NS", "JSL.NS", "KAJARIACER.NS",
    "KEI.NS", "KPITTECH.NS", "LALPATHLAB.NS", "LAURUSLABS.NS", "LICHSGFIN.NS",
    "LINDEINDIA.NS", "MANAPPURAM.NS", "MCX.NS", "METROPOLIS.NS", "MUTHOOTFIN.NS",
    "NATCOPHARM.NS", "NAUKRI.NS", "NAVINFLUOR.NS", "NBCC.NS", "NYKAA.NS",
    "OBEROIRLTY.NS", "PAYTM.NS", "PHOENIXLTD.NS", "PIDILITIND.NS", "PVR.NS",
    "RAMCOCEM.NS", "RATNAMANI.NS", "RITES.NS", "ROUTE.NS", "SBICARD.NS",
    "SCHAEFFLER.NS", "SHYAMMETL.NS", "SIEMENS.NS", "SOBHA.NS", "STARHEALTH.NS",
    "SUMICHEM.NS", "SUPREMEIND.NS", "SYNGENE.NS", "TATACHEM.NS", "TATAPOWER.NS",
    "THERMAX.NS", "TIMKEN.NS", "TIINDIA.NS", "UCOBANK.NS", "UNIONBANK.NS",
    "UNITDSPR.NS", "UBL.NS", "VEDL.NS", "VBL.NS", "ZEEL.NS",
]


def _to_yf_symbol(sym: str) -> str:
    """Normalize an NSE symbol to Yahoo Finance format (SYMBOL.NS)."""
    s = str(sym).strip().upper()
    if not s or s == "NAN":
        return ""
    if not s.endswith(".NS"):
        s = f"{s}.NS"
    return s


def _dedupe_preserve_order(symbols: list[str]) -> list[str]:
    seen = set()
    out = []
    for s in symbols:
        norm = _to_yf_symbol(s)
        if norm and re.match(r"^[A-Z0-9&\-]+\.NS$", norm) and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def fetch_nse_52week_high() -> list[str]:
    """
    Fetch daily 52-week high equity stocks from NSE India:
    https://www.nseindia.com/market-data/52-week-high-equity-market
    """
    try:
        session = requests.Session()
        session.headers.update(_NSE_HEADERS)
        session.get(
            "https://www.nseindia.com/market-data/52-week-high-equity-market",
            timeout=15,
        )
        resp = session.get(
            "https://www.nseindia.com/api/live-analysis-data-52weekhighstock",
            timeout=15,
        )
        if resp.status_code == 200:
            payload = resp.json()
            rows = payload.get("data", [])
            symbols = [_to_yf_symbol(r.get("symbol", "")) for r in rows if r.get("symbol")]
            return _dedupe_preserve_order(symbols)
    except Exception as e:
        print(f"[NSE 52W HIGH FETCH ERROR] {e}")
    return []


def fetch_nifty_500_sectors(force_refresh: bool = False) -> dict[str, list[str]]:
    """
    Fetch official Nifty 500 constituents grouped by NSE Industry/Sector
    with daily local caching.
    """
    today_str = date.today().isoformat()
    cache_file = CACHE_DIR / f"nifty500_sectors_{today_str}.json"

    if not force_refresh and cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and len(data) > 0:
                return data
        except Exception:
            pass

    try:
        resp = requests.get(
            "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
            headers=_NSE_HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            df = pd.read_csv(io.StringIO(resp.text))
            sym_col = "Symbol" if "Symbol" in df.columns else "SYMBOL"
            ind_col = "Industry" if "Industry" in df.columns else None
            sectors: dict[str, list[str]] = {}
            if ind_col:
                for ind, grp in df.groupby(ind_col):
                    ind_name = str(ind).strip()
                    syms = _dedupe_preserve_order([_to_yf_symbol(s) for s in grp[sym_col].dropna().tolist()])
                    if ind_name and syms:
                        sectors[ind_name] = syms
            if sectors:
                for old_file in CACHE_DIR.glob("nifty500_sectors_*.json"):
                    if old_file != cache_file:
                        old_file.unlink(missing_ok=True)
                cache_file.write_text(json.dumps(sectors), encoding="utf-8")
                return sectors
    except Exception as e:
        print(f"[NIFTY 500 SECTORS FETCH ERROR] {e}")
    return {}


def fetch_nifty_500() -> list[str]:
    """Fetch official Nifty 500 constituent list from NSE archives."""
    try:
        resp = requests.get(
            "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
            headers=_NSE_HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            df = pd.read_csv(io.StringIO(resp.text))
            col = "Symbol" if "Symbol" in df.columns else "SYMBOL"
            symbols = [_to_yf_symbol(s) for s in df[col].dropna().tolist()]
            return _dedupe_preserve_order(symbols)
    except Exception as e:
        print(f"[NIFTY 500 FETCH ERROR] {e}")
    return []


def fetch_nse_all_listed() -> list[str]:
    """Fetch all NSE listed equity symbols (EQ series) from NSE EQUITY_L.csv."""
    try:
        resp = requests.get(
            "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
            headers=_NSE_HEADERS,
            timeout=20,
        )
        if resp.status_code == 200:
            df = pd.read_csv(io.StringIO(resp.text))
            df.columns = [c.strip() for c in df.columns]
            if "SERIES" in df.columns:
                df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
            symbols = [_to_yf_symbol(s) for s in df["SYMBOL"].dropna().tolist()]
            return _dedupe_preserve_order(symbols)
    except Exception as e:
        print(f"[NSE EQUITY_L FETCH ERROR] {e}")
    return []


def get_nse_stocks(universe: str = "nifty500", force_refresh: bool = False, sector: str = "ALL") -> list[str]:
    """
    Get NSE stock symbols for a given universe (and optional Nifty 500 sector)
    with daily local caching.

    Universes:
      - 'nifty500' : Nifty 500 + today's NSE 52-week high stocks (default)
      - '52w_high' : Today's NSE 52-week high equity stocks only
      - 'all_nse'  : All NSE listed EQ stocks (EQUITY_L.csv) + 52-week high
      - 'core'     : Core 189 stocks + 52-week high
    """
    if sector and sector != "ALL":
        sectors_map = fetch_nifty_500_sectors(force_refresh=force_refresh)
        if sector in sectors_map:
            return list(sectors_map[sector])

    today_str = date.today().isoformat()
    cache_file = CACHE_DIR / f"universe_{universe}_{today_str}.json"

    if not force_refresh and cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) > 0:
                return data
        except Exception:
            pass

    high_52w = fetch_nse_52week_high()

    if universe == "52w_high":
        stocks = high_52w if high_52w else list(FALLBACK_NSE_STOCKS)
    elif universe == "all_nse":
        all_eq = fetch_nse_all_listed()
        stocks = _dedupe_preserve_order(high_52w + all_eq) if all_eq else _dedupe_preserve_order(high_52w + FALLBACK_NSE_STOCKS)
    elif universe == "core":
        stocks = _dedupe_preserve_order(high_52w + FALLBACK_NSE_STOCKS)
    else:  # 'nifty500' default
        n500 = fetch_nifty_500()
        stocks = _dedupe_preserve_order(high_52w + n500) if n500 else _dedupe_preserve_order(high_52w + FALLBACK_NSE_STOCKS)

    if stocks:
        try:
            # Clean up older daily universe cache files for this universe
            for old_file in CACHE_DIR.glob(f"universe_{universe}_*.json"):
                if old_file != cache_file:
                    old_file.unlink(missing_ok=True)
            cache_file.write_text(json.dumps(stocks), encoding="utf-8")
        except Exception as e:
            print(f"[UNIVERSE CACHE WRITE ERROR] {e}")

    return stocks


# Dynamically populated daily on startup (falls back to FALLBACK_NSE_STOCKS if offline)
NSE_STOCKS = get_nse_stocks("nifty500")