import logging
import os
import datetime as dt
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import psycopg
from psycopg import sql
from psycopg.extras import execute_values
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("us30_train")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DB_URL = os.environ.get("DATABASE_URL")
TABLE_NAME = "m5_bars"
DATA_DIR = Path(".")
CSV_PATH = DATA_DIR / "data_m5.csv"

FEATURES: List[str] = [
    "ema_diff",
    "ema_stretch",
    "rsi",
    "atr",
    "ret_short",
    "ret_long",
    "vol_ratio",
    "hour_sin",
    "hour_cos",
]

# All spans are expressed in M5 bars (the base resolution of the dataset).
TIMEFRAME_CONFIG: Dict[str, Dict[str, int]] = {
    "30m": {
        "bars_per_unit": 6,
        "ema_fast": 20 * 6,
        "ema_slow": 50 * 6,
        "atr_period": 14 * 6,
        "rsi_period": 14 * 6,
        "ret_short_bars": 3 * 6,
        "ret_long_bars": 12 * 6,
        "vol_ma_bars": 20 * 6,
    },
    "4h": {
        "bars_per_unit": 48,
        "ema_fast": 20 * 48,
        "ema_slow": 50 * 48,
        "atr_period": 14 * 48,
        "rsi_period": 14 * 48,
        "ret_short_bars": 3 * 48,
        "ret_long_bars": 12 * 48,
        "vol_ma_bars": 20 * 48,
    },
}

HORIZONS: Dict[str, int] = {
    "30m": 6,   # 6 x M5 = 30 minutes
    "4h": 48,   # 48 x M5 = 4 hours
}

TRAIN_FRACTION = 0.80


def parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse timestamps robustly, returning tz-aware UTC datetimes."""
    return pd.to_datetime(series, utc=True, errors="coerce")


class US30ModelTrainer:
    def __init__(
        self,
        db_url: Optional[str] = None,
        table_name: str = TABLE_NAME,
        data_dir: Path = DATA_DIR,
    ):
        self.db_url = db_url or DB_URL
        self.table_name = table_name
        self.data_dir = Path(data_dir)
        self.csv_path = self.data_dir / "data_m5.csv"
        self.data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Database helpers
    # ------------------------------------------------------------------
    def _table_ident(self) -> sql.Identifier:
        return sql.Identifier(self.table_name)

    def _index_ident(self, name: str) -> sql.Identifier:
        return sql.Identifier(name)

    def ensure_schema(self, conn: psycopg.Connection) -> None:
        """Create table if missing, deduplicate timestamps, enforce unique index."""
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {} (
                        timestamp TIMESTAMPTZ NOT NULL,
                        open DOUBLE PRECISION,
                        high DOUBLE PRECISION,
                        low DOUBLE PRECISION,
                        close DOUBLE PRECISION,
                        volume DOUBLE PRECISION
                    );
                    """
                ).format(self._table_ident())
            )
            cur.execute(
                sql.SQL("DROP INDEX IF EXISTS {}").format(
                    self._index_ident(f"idx_{self.table_name}_timestamp")
                )
            )
            # Keep the row with the smallest ctid for each duplicate timestamp
            cur.execute(
                sql.SQL(
                    """
                    DELETE FROM {} a
                    USING (
                        SELECT MIN(ctid) AS keep_ctid, timestamp
                        FROM {}
                        GROUP BY timestamp
                        HAVING COUNT(*) > 1
                    ) b
                    WHERE a.timestamp = b.timestamp AND a.ctid <> b.keep_ctid;
                    """
                ).format(self._table_ident(), self._table_ident())
            )
            cur.execute(
                sql.SQL("CREATE UNIQUE INDEX {} ON {} (timestamp)").format(
                    self._index_ident(f"idx_{self.table_name}_timestamp"),
                    self._table_ident(),
                )
            )
        conn.commit()
        log.info("Schema ensured for table %s", self.table_name)

    def load_from_db(self, conn: psycopg.Connection) -> pd.DataFrame:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    "SELECT timestamp, open, high, low, close, volume FROM {}"
                ).format(self._table_ident())
            )
            rows = cur.fetchall()
            col_names = [desc.name for desc in cur.description]
        df = pd.DataFrame(rows, columns=col_names)
        log.info("Loaded %d raw rows from %s", len(df), self.table_name)
        return df

    def sync_csv_to_db(
        self, conn: psycopg.Connection, local_df: pd.DataFrame, db_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Insert new bars from local CSV into Supabase; return merged DataFrame."""
        existing_ts = set(db_df["timestamp"])
        new_bars = local_df[~local_df["timestamp"].isin(existing_ts)].copy()

        if new_bars.empty:
            log.info("No new bars in data_m5.csv to sync.")
            return db_df

        log.info("Found %d new bars in data_m5.csv; syncing to %s", len(new_bars), self.table_name)

        insert_data = [
            (
                row["timestamp"].isoformat(),
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                float(row.get("volume", 0.0) or 0.0),
            )
            for _, row in new_bars.iterrows()
        ]

        insert_sql = sql.SQL(
            """
            INSERT INTO {} (timestamp, open, high, low, close, volume)
            VALUES %s
            ON CONFLICT (timestamp) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                volume = EXCLUDED.volume
            """
        ).format(self._table_ident())

        with conn.cursor() as cur:
            execute_values(cur, insert_sql, insert_data, page_size=100)
        conn.commit()

        merged = pd.concat([db_df, new_bars[db_df.columns]], ignore_index=True)
        log.info("Synced %d new bars. Total rows now: %d", len(new_bars), len(merged))
        return merged

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def load_data(self) -> pd.DataFrame:
        if not self.db_url:
            log.warning("DATABASE_URL not set; falling back to %s", self.csv_path)
            if not self.csv_path.exists():
                raise FileNotFoundError("Neither DATABASE_URL nor data_m5.csv is available.")
            df = pd.read_csv(self.csv_path)
            df["timestamp"] = parse_timestamps(df["timestamp"])
            return df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

        with psycopg.connect(self.db_url) as conn:
            self.ensure_schema(conn)
            db_df = self.load_from_db(conn)

        db_df["timestamp"] = parse_timestamps(db_df["timestamp"])
        db_df = db_df.dropna(subset=["timestamp"])

        if self.csv_path.exists():
            try:
                local_df = pd.read_csv(self.csv_path)
                local_df.columns = [c.lower() for c in local_df.columns]
                if "timestamp" in local_df.columns and "close" in local_df.columns:
                    local_df["timestamp"] = parse_timestamps(local_df["timestamp"])
                    local_df = local_df.dropna(subset=["timestamp"])
                    with psycopg.connect(self.db_url) as conn:
                        db_df = self.sync_csv_to_db(conn, local_df, db_df)
            except Exception as exc:
                log.warning("CSV sync check failed: %s", exc)

        for col in ["open", "high", "low", "close", "volume"]:
            db_df[col] = pd.to_numeric(db_df[col], errors="coerce")
        db_df["volume"] = db_df["volume"].fillna(0.0)

        db_df = (
            db_df.dropna(subset=["timestamp", "open", "high", "low", "close"])
            .drop_duplicates(subset=["timestamp"], keep="last")
            .sort_values(by="timestamp")
            .reset_index(drop=True)
        )

        # Persist cleaned dataset atomically
        tmp_csv = self.csv_path.with_suffix(self.csv_path.suffix + ".tmp")
        db_df.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, self.csv_path)

        log.info("=" * 70)
        log.info("FULL US30 DATASET READY FOR TRAINING ('%s')", self.table_name)
        log.info("Clean unique M5 bars: %d", len(db_df))
        if not db_df.empty:
            log.info("Start timestamp: %s", db_df["timestamp"].iloc[0])
            log.info("Latest timestamp: %s", db_df["timestamp"].iloc[-1])
        log.info("=" * 70)

        return db_df

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------
    def build_features(self, df: pd.DataFrame, tf_name: str) -> pd.DataFrame:
        if tf_name not in TIMEFRAME_CONFIG:
            raise ValueError(
                f"Unknown timeframe {tf_name!r}. Available: {list(TIMEFRAME_CONFIG)}"
            )
        cfg = TIMEFRAME_CONFIG[tf_name]

        out = df.copy()
        out["ema_fast"] = out["close"].ewm(span=cfg["ema_fast"], adjust=False).mean()
        out["ema_slow"] = out["close"].ewm(span=cfg["ema_slow"], adjust=False).mean()
        out["ema_diff"] = out["ema_fast"] - out["ema_slow"]

        high_low = out["high"] - out["low"]
        high_close = (out["high"] - out["close"].shift(1)).abs()
        low_close = (out["low"] - out["close"].shift(1)).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        out["atr"] = tr.ewm(alpha=1.0 / cfg["atr_period"], adjust=False).mean()

        out["ema_stretch"] = (out["close"] - out["ema_fast"]) / (out["atr"] + 1e-8)

        delta = out["close"].diff(1)
        gain = delta.clip(lower=0.0).ewm(
            alpha=1.0 / cfg["rsi_period"],
            min_periods=cfg["rsi_period"],
            adjust=False,
        ).mean()
        loss = (-delta.clip(upper=0.0)).ewm(
            alpha=1.0 / cfg["rsi_period"],
            min_periods=cfg["rsi_period"],
            adjust=False,
        ).mean()
        rs = gain / (loss + 1e-9)
        out["rsi"] = 100.0 - (100.0 / (1.0 + rs))

        out["ret_short"] = out["close"].pct_change(cfg["ret_short_bars"])
        out["ret_long"] = out["close"].pct_change(cfg["ret_long_bars"])
        vol_ma = out["volume"].rolling(cfg["vol_ma_bars"], min_periods=1).mean()
        out["vol_ratio"] = out["volume"] / (vol_ma + 1.0)

        ts = parse_timestamps(out["timestamp"])
        utc_hour = ts.dt.hour + (ts.dt.minute / 60.0)
        out["hour_sin"] = np.sin(2.0 * np.pi * utc_hour / 24.0)
        out["hour_cos"] = np.cos(2.0 * np.pi * utc_hour / 24.0)

        return out

    # ------------------------------------------------------------------
    # Target construction
    # ------------------------------------------------------------------
    def make_targets(self, df: pd.DataFrame, horizon_bars: int) -> pd.DataFrame:
        """Create ATR-normalized forward excursion targets."""
        indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=horizon_bars)
        future_high = df["high"].shift(-1).rolling(window=indexer).max()
        future_low = df["low"].shift(-1).rolling(window=indexer).min()

        out = df.copy()
        out["target_up"] = (future_high - out["ema_fast"]) / (out["atr"] + 1e-8)
        out["target_down"] = (out["ema_fast"] - future_low) / (out["atr"] + 1e-8)
        return out

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    @staticmethod
    def _time_series_split(
        df: pd.DataFrame, fraction: float = TRAIN_FRACTION
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        split_idx = int(len(df) * fraction)
        return df.iloc[:split_idx], df.iloc[split_idx:]

    def train_horizon(self, raw_df: pd.DataFrame, tf_name: str, horizon_bars: int) -> None:
        log.info("Training %s horizon=%d bars...", tf_name.upper(), horizon_bars)

        df = self.build_features(raw_df, tf_name)
        df = self.make_targets(df, horizon_bars)

        # Remove rows where forward window is incomplete and drop NaNs
        df_valid = df.iloc[:-horizon_bars].copy()
        df_valid = df_valid.dropna(subset=FEATURES + ["target_up", "target_down"]).reset_index(drop=True)

        if len(df_valid) < 1000:
            raise ValueError(f"Not enough valid rows ({len(df_valid)}) to train {tf_name} model.")

        train_df, val_df = self._time_series_split(df_valid)

        X_train = train_df[FEATURES]
        y_train_up = train_df["target_up"]
        y_train_down = train_df["target_down"]

        X_val = val_df[FEATURES]
        y_val_up = val_df["target_up"]
        y_val_down = val_df["target_down"]

        model_up = RandomForestRegressor(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=25,
            random_state=42,
            n_jobs=-1,
        )
        model_down = RandomForestRegressor(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=25,
            random_state=42,
            n_jobs=-1,
        )

        model_up.fit(X_train, y_train_up)
        model_down.fit(X_train, y_train_down)

        # Validation metrics
        pred_up = model_up.predict(X_val)
        pred_down = model_down.predict(X_val)

        rmse_up = float(np.sqrt(mean_squared_error(y_val_up, pred_up)))
        mae_up = float(mean_absolute_error(y_val_up, pred_up))
        rmse_down = float(np.sqrt(mean_squared_error(y_val_down, pred_down)))
        mae_down = float(mean_absolute_error(y_val_down, pred_down))

        log.info(
            "[%s] Train=%d Val=%d | Up RMSE=%.4f MAE=%.4f | Down RMSE=%.4f MAE=%.4f",
            tf_name.upper(),
            len(X_train),
            len(X_val),
            rmse_up,
            mae_up,
            rmse_down,
            mae_down,
        )

        # Save model + metadata atomically
        model_path = self.data_dir / f"model_{tf_name}.pkl"
        tmp_path = model_path.with_suffix(model_path.suffix + ".tmp")

        payload = {
            "up": model_up,
            "down": model_down,
            "features": FEATURES,
            "horizon_bars": horizon_bars,
            "tf_name": tf_name,
            "target_normalization": "atr",
            "trained_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "val_metrics": {
                "up_rmse": rmse_up,
                "up_mae": mae_up,
                "down_rmse": rmse_down,
                "down_mae": mae_down,
            },
            "timeframe_config": TIMEFRAME_CONFIG[tf_name],
        }

        joblib.dump(payload, tmp_path)
        os.replace(tmp_path, model_path)

        log.info("[%s] Saved model to %s", tf_name.upper(), model_path)
        if not df_valid.empty:
            log.info(
                "[%s] Window: %s --> %s | Latest RSI: %.2f",
                tf_name.upper(),
                df_valid["timestamp"].iloc[0],
                df_valid["timestamp"].iloc[-1],
                df["rsi"].iloc[-1],
            )

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------
    def run(self) -> None:
        raw_df = self.load_data()
        if raw_df.empty:
            log.error("No data available for training. Aborting.")
            return

        for tf_name, horizon_bars in HORIZONS.items():
            try:
                self.train_horizon(raw_df, tf_name, horizon_bars)
            except Exception as exc:
                log.exception("Failed to train %s: %s", tf_name, exc)


if __name__ == "__main__":
    trainer = US30ModelTrainer()
    trainer.run()
