import json
import logging
import os
import sys
import urllib.request
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import psycopg
from psycopg import sql

# ---------------------------------------------------------------------------
# Import from the refactored train.py
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import US30ModelTrainer, FEATURES, HORIZONS  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("us30_predict")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DB_URL = os.environ.get("DATABASE_URL")
DATA_DIR = Path(".")
MODEL_DIR = DATA_DIR

TABLES = {
    "30m": "supreme_grid_log",
    "4h":  "supreme_grid_log_4h",
}

# ---------------------------------------------------------------------------
# Live quote helper (produced by data.py)
# ---------------------------------------------------------------------------
def get_live_spot_quote():
    """Read latest_quote.json if a fresh quote was received."""
    quote_path = DATA_DIR / "latest_quote.json"
    if not quote_path.exists():
        return None
    try:
        with quote_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("status") == "QUOTE_RECEIVED":
            price = data.get("current_price")
            if price is not None and float(price) > 1000:
                return float(price)
    except Exception as exc:
        log.warning("Note reading latest_quote.json: %s", exc)
    return None


# ---------------------------------------------------------------------------
# Telegram alert
# ---------------------------------------------------------------------------
def send_telegram_alert(tf, signal, price_0d, entry_zone, eq_0d, ema_0d, rsi, stretch_pct):
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not (bot_token and chat_id and signal in ("BUY", "SELL")):
        return

    icon = "🟢" if signal == "BUY" else "🔴"
    msg = (
        f"🦅 *US30 QUANTUM ({tf.upper()})*\n"
        f"========================\n"
        f"{icon} *SIGNAL: {signal}*\n"
        f"💰 *Live Price:* {price_0d:.0f}\n"
        f"🏁 *Midline:* {eq_0d:.0f} | *EMA:* {ema_0d:.0f}\n"
        f"📍 *Limit Tiers:* {entry_zone}\n"
        f"📊 *Stretch:* {stretch_pct:.1f}% | *RSI:* {rsi:.1f}"
    )
    try:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        data = urllib.parse.urlencode(
            {"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"}
        ).encode("utf-8")
        req = urllib.request.Request(url, data=data)
        urllib.request.urlopen(req, timeout=10)
        log.info("[%s] Telegram alert sent!", tf.upper())
    except Exception as exc:
        log.warning("[%s] Telegram alert note: %s", tf.upper(), exc)


# ---------------------------------------------------------------------------
# Database helpers (safe identifiers)
# ---------------------------------------------------------------------------
def init_signal_table(conn, table_name):
    with conn.cursor() as cur:
        cur.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS {} (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMPTZ NOT NULL,
                    price NUMERIC(12, 2) NOT NULL,
                    signal VARCHAR(16) NOT NULL,
                    reason TEXT,
                    entry_zone VARCHAR(128),
                    entry NUMERIC(12, 2),
                    take_profit NUMERIC(12, 2),
                    status VARCHAR(32) DEFAULT 'ACTIVE',
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS {} ON {} (timestamp);
                """
            ).format(
                sql.Identifier(table_name),
                sql.Identifier(f"idx_{table_name}_timestamp"),
                sql.Identifier(table_name),
            )
        )
    conn.commit()


# ---------------------------------------------------------------------------
# Core prediction logic
# ---------------------------------------------------------------------------
def predict_for_timeframe(trainer, conn, tf, live_spot):
    model_path = MODEL_DIR / f"model_{tf}.pkl"
    table_name = TABLES[tf]

    # ------------------------------------------------------------------
    # Ensure model exists (train on the fly if missing / stale)
    # ------------------------------------------------------------------
    needs_training = False
    if not model_path.exists():
        log.info("[%s] Model file missing. Training %s...", tf.upper(), tf)
        needs_training = True
    else:
        try:
            payload = joblib.load(model_path)
            saved_features = payload.get("features", [])
            if saved_features != FEATURES:
                log.warning(
                    "[%s] Feature mismatch (saved=%s, current=%s). Retraining...",
                    tf.upper(), saved_features, FEATURES,
                )
                needs_training = True
        except Exception as exc:
            log.warning("[%s] Could not load model (%s). Retraining...", tf.upper(), exc)
            needs_training = True

    if needs_training:
        trainer.train_horizon(trainer.raw_df, tf, HORIZONS[tf])
        payload = joblib.load(model_path)

    models = {"up": payload["up"], "down": payload["down"]}

    # ------------------------------------------------------------------
    # Build features EXACTLY as in training
    # ------------------------------------------------------------------
    df_feat = trainer.build_features(trainer.raw_df, tf)
    df_feat = df_feat.dropna(subset=FEATURES).reset_index(drop=True)

    if df_feat.empty:
        log.warning("[%s] Not enough warmup bars to compute features.", tf.upper())
        return

    latest_row = df_feat.iloc[[-1]]
    X_latest = latest_row[FEATURES]

    price = float(live_spot) if live_spot is not None else float(latest_row["close"].iloc[0])
    rsi = float(latest_row["rsi"].iloc[0])
    anchor_ema = float(latest_row["ema_fast"].iloc[0])
    atr_val = max(float(latest_row["atr"].iloc[0]), 1.0)  # avoid div-by-zero

    # ------------------------------------------------------------------
    # Predict (targets were normalized by ATR during training -> denormalize here)
    # ------------------------------------------------------------------
    pred_up = float(models["up"].predict(X_latest)[0])
    pred_down = float(models["down"].predict(X_latest)[0])

    proj_high = anchor_ema + pred_up * atr_val
    proj_low = anchor_ema - pred_down * atr_val

    # Guarantee a minimum projected range of one ATR
    if proj_high - proj_low < atr_val:
        mid_temp = (proj_high + proj_low) / 2.0
        proj_high = mid_temp + (atr_val / 2.0)
        proj_low = mid_temp - (atr_val / 2.0)

    total_range = max(proj_high - proj_low, 10.0)
    midline_eq = (proj_high + proj_low) / 2.0
    half_range = total_range / 2.0

    # ------------------------------------------------------------------
    # Signal trigger: 55% of half_range from equilibrium
    # ------------------------------------------------------------------
    sell_trigger = midline_eq + (half_range * 0.55)
    buy_trigger = midline_eq - (half_range * 0.55)

    if price <= buy_trigger:
        signal = "BUY"
    elif price >= sell_trigger:
        signal = "SELL"
    else:
        signal = "WAIT"

    # ------------------------------------------------------------------
    # Limit tiers (0.55 / 0.80 / 1.00 of half_range from EQ)
    # ------------------------------------------------------------------
    b_055 = round(midline_eq - (half_range * 0.55), 0)
    b_080 = round(midline_eq - (half_range * 0.80), 0)
    b_100 = round(midline_eq - (half_range * 1.00), 0)

    s_055 = round(midline_eq + (half_range * 0.55), 0)
    s_080 = round(midline_eq + (half_range * 0.80), 0)
    s_100 = round(midline_eq + (half_range * 1.00), 0)

    price_0d = round(price, 0)
    eq_0d = round(midline_eq, 0)
    ema_0d = round(anchor_ema, 0)

    entry_zone = (
        f"B0.55:{b_055:.0f},B0.80:{b_080:.0f},B1.00:{b_100:.0f} | "
        f"S0.55:{s_055:.0f},S0.80:{s_080:.0f},S1.00:{s_100:.0f}"
    )

    # True stretch % from equilibrium toward outer limit
    stretch_pct = min((abs(price - midline_eq) / max(half_range, 1.0)) * 100.0, 100.0)

    reason = f"Bias:{stretch_pct:.1f}% | RSI:{rsi:.1f} | EQ:{eq_0d:.0f} | EMA:{ema_0d:.0f}"
    run_ts = datetime.now(timezone.utc)

    # ------------------------------------------------------------------
    # Persist signal
    # ------------------------------------------------------------------
    init_signal_table(conn, table_name)

    with conn.cursor() as cur:
        cur.execute(
            sql.SQL(
                """
                INSERT INTO {} (timestamp, price, signal, reason, entry_zone, entry, take_profit, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'ACTIVE')
                """
            ).format(sql.Identifier(table_name)),
            (run_ts, price_0d, signal, reason, entry_zone, price_0d, eq_0d),
        )
    conn.commit()

    log.info(
        "[%s] %s @ %s (Spot: %.2f) | AnchorEMA:%s | "
        "Buy(0.55/0.8/1.0): %s/%s/%s | "
        "Sell(0.55/0.8/1.0): %s/%s/%s | Midline: %s | Stretch: %.1f%%",
        tf.upper(),
        signal,
        price_0d,
        price,
        ema_0d,
        b_055, b_080, b_100,
        s_055, s_080, s_100,
        eq_0d,
        stretch_pct,
    )

    send_telegram_alert(tf, signal, price_0d, entry_zone, eq_0d, ema_0d, rsi, stretch_pct)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    if not DB_URL:
        log.error("DATABASE_URL environment variable is required.")
        sys.exit(1)

    trainer = US30ModelTrainer(db_url=DB_URL)

    try:
        trainer.raw_df = trainer.load_data()
    except Exception as exc:
        log.exception("Failed to load data: %s", exc)
        sys.exit(1)

    if trainer.raw_df.empty:
        log.error("No data available for prediction.")
        sys.exit(1)

    live_spot = get_live_spot_quote()
    if live_spot:
        log.info("Live spot quote: %.2f", live_spot)
    else:
        log.info("No live quote available; falling back to latest bar close.")

    with psycopg.connect(DB_URL) as conn:
        for tf in ("30m", "4h"):
            try:
                predict_for_timeframe(trainer, conn, tf, live_spot)
            except Exception:
                log.exception("Prediction failed for %s", tf)


if __name__ == "__main__":
    main()
