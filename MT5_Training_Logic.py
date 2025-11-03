"""
MT5 Training Logic Module
Purpose:
- Collects OHLC data from MT5
- Computes indicators (EMA, RSI, ADX, ATR, Bollinger Bands)
- Detects price action + chart patterns
- Labels data for supervised learning
- Saves to training_data.csv
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import sys
import ta  # Technical Analysis library

# ============================================================
# 🧩 CONFIGURATION
# ============================================================

SYMBOL = "EURUSD"
TIMEFRAME = mt5.TIMEFRAME_M15  # 15-minute candles
BARS = 5000                    # Number of bars to collect
FUTURE_WINDOW = 10             # Candles ahead for outcome labeling
SUCCESS_THRESHOLD = 0.0015     # ~15 pips = profitable trade

OUTPUT_FILE = "training_data.csv"

# ============================================================
# 🧮 INDICATOR FUNCTIONS
# ============================================================

def compute_indicators(df):
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
    df["ema_slope"] = df["ema50"].diff()

    df["rsi"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()
    df["adx"] = ta.trend.ADXIndicator(df["high"], df["low"], df["close"], window=14).adx()
    df["atr"] = ta.volatility.AverageTrueRange(df["high"], df["low"], df["close"], window=14).average_true_range()

    bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
    df["bb_width"] = bb.bollinger_hband() - bb.bollinger_lband()

    return df

# ============================================================
# 📈 PRICE ACTION + CHART PATTERN DETECTORS
# ============================================================

def detect_patterns(df):
    body = abs(df["close"] - df["open"])
    upper_wick = df["high"] - df[["close", "open"]].max(axis=1)
    lower_wick = df[["close", "open"]].min(axis=1) - df["low"]

    df["candle_body"] = body
    df["upper_wick"] = upper_wick
    df["lower_wick"] = lower_wick
    df["candle_dir"] = np.where(df["close"] > df["open"], 1, 0)

    # Bullish engulfing
    df["bullish_engulfing"] = (
        (df["close"] > df["open"]) &
        (df["open"].shift() > df["close"].shift()) &
        (df["close"] > df["open"].shift()) &
        (df["open"] < df["close"].shift())
    ).astype(int)

    # Bearish engulfing
    df["bearish_engulfing"] = (
        (df["close"] < df["open"]) &
        (df["open"].shift() < df["close"].shift()) &
        (df["close"] < df["open"].shift()) &
        (df["open"] > df["close"].shift())
    ).astype(int)

    # Pin Bar
    df["pin_bar"] = ((upper_wick > 2 * body) | (lower_wick > 2 * body)).astype(int)

    # Inside Bar
    df["inside_bar"] = (
        (df["high"] < df["high"].shift()) &
        (df["low"] > df["low"].shift())
    ).astype(int)

    # Higher High / Lower Low structure
    df["higher_high"] = (df["high"] > df["high"].shift()).astype(int)
    df["lower_low"] = (df["low"] < df["low"].shift()).astype(int)

    return df

# ============================================================
# 🏷️ LABEL CREATION
# ============================================================

def create_labels(df):
    df["future_price"] = df["close"].shift(-FUTURE_WINDOW)
    df["future_return"] = (df["future_price"] - df["close"]) / df["close"]
    df["label"] = (df["future_return"] >= SUCCESS_THRESHOLD).astype(int)
    return df

# ============================================================
# 💾 SAVE TRAINING DATA
# ============================================================

def save_training_data(df):
    df = df.dropna()
    cols = [
        "ema50","ema200","adx","rsi","atr","bb_width","label"
    ]
    df = df[cols]
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Training data saved: {OUTPUT_FILE} ({len(df)} rows)")



# ============================================================
# 🚀 MAIN FUNCTION
# ============================================================

def collect_training_data():
    if not mt5.initialize():
        print("❌ MT5 initialization failed.")
        return

    print(f"📡 Fetching {BARS} bars of {SYMBOL} on M15 timeframe...")
    rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, BARS)
    if rates is None:
        print("❌ Failed to fetch rates from MT5.")
        mt5.shutdown()
        return

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df["symbol"] = SYMBOL

    df = compute_indicators(df)
    df = detect_patterns(df)
    df = create_labels(df)
    save_training_data(df)

    mt5.shutdown()
    print("✅ Data collection complete.")

# ============================================================
# 🎯 ENTRY POINT
# ============================================================

if __name__ == "__main__":
    if "--collect" in sys.argv or len(sys.argv) == 1:
        collect_training_data()
    else:
        print("🚀 (No trading logic here — this module is for data collection only)")
