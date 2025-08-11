
# Breakout Scanner & Tracker (Streamlit, Mobile-ready)

This app scans a watchlist for **20‑day high** and **tight-base** breakouts with **volume surge**, **relative strength vs. SPY**, and **ATR%** filters. Works on **daily or intraday** timeframes (1m–1h). Includes a simple tracker and optional **Telegram alerts**.

## Quick start (local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Cloud (recommended for phone)

1. Push this folder to a GitHub repo.
2. In Streamlit Cloud: **Deploy app** → select your repo and `app.py`.
3. In **Settings → Secrets**, add:

```toml
[telegram]
token = "123:ABC..."
chat_id = "123456789"
```

4. Open your app URL on your phone → **Add to Home screen** for a full‑screen app-like feel.

## Notes

- Intraday via yfinance has history limits (e.g., 1m ≈ 7 days).
- The app can auto-refresh **when open** during US market hours. For true push notifications, keep it deployed and enable **Telegram alerts**.
- Data saved to `/data` (tracker CSV, alert state).
