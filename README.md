# NSE RS Screener — Mobile / Homedroid Edition

Mobile-first edition of the NSE Relative Strength vs NIFTY Screener & Paper Trading app, designed for **Android WebView / Homedroid**, Termux, or mobile browsers over LAN.

## Key Differences from Desktop Edition
- **Single-Port Architecture**: `app.py` serves both the REST API (`/api/...`) and the HTML UI (`/`, `/index.html`, `/paper_trading.html`) on **port 5000** (`0.0.0.0:5000`).
- **Relative API URLs**: Uses `/api/...` instead of `http://localhost:5000/api`, so it works on `localhost`, LAN IPs (`http://192.168.x.x:5000`), or inside Homedroid's embedded server/WebView.
- **Mobile-First Responsive UI**:
  - `index.html`: Sticky header with quick symbol search, collapsible **⚙️ Filters** drawer, List ↔ Detail view switching with `← Back to Stocks`, and 2-column mobile grids for Trade Plan, Metrics, and Backtest.
  - `paper_trading.html`: Switches from a wide table to touch-friendly **Trade Cards** on mobile screens (`<= 768px`) with 1-second live polling, Day High/Low, Trailing SL, Auto-Exit, 50% Partial Exit, Sound/Desktop Alerts, Equity Curve, and sticky bottom P&L bar.

## How to Run
```bash
pip install -r requirements.txt
python app.py
```
Then open **`http://localhost:5000`** (or **`http://<your-ip>:5000`** in Homedroid / mobile browser).