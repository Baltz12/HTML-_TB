"""
MT5_AutoTrader_Balanced.py
----------------------------------
Balanced weighted trading logic for USDCHF
One position at a time | Dynamic ATR stop loss | Trailing stop | Soft TP | Continuous logging

Author: Klee + GPT-5
(Upgraded to add market_signals.csv continuous logging + basic pattern detection)
Now supports optional AI confirmation: if an AI model+scaler exist, the AI must agree with the rule to open a trade.
If no AI model is found, the script behaves exactly as rule-based only.
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import math
import os
import csv
import glob
import pickle

# Try optional imports for ML model types
try:
    from tensorflow import keras
except Exception:
    keras = None

try:
    import joblib
except Exception:
    joblib = None

# =============================================
# CONFIGURATION
# =============================================

SYMBOL = "USDCHF"
TIMEFRAME = mt5.TIMEFRAME_M15
MAX_BARS = 500
BALANCE_MODE = "balanced"   # conservative | balanced | aggressive

# Trade parameters
RISK_PER_TRADE = 0.01
LOT_SIZE = 0.01
SL_MULTIPLIER = 1.5
TP_MULTIPLIER = 3
TRAIL_START_ATR = 1.0
TRAIL_DISTANCE_ATR = 1.0
TRAIL_TIGHTEN_ATR = 0.5
CONF_THRESHOLD = {"conservative": 0.75, "balanced": 0.6, "aggressive": 0.45}[BALANCE_MODE]

# AI config (you can change file names)
AI_MODEL_H5 = "model_balanced_ai.h5"
AI_SCALER_PKL = "scaler_balanced_ai.pkl"
AI_THRESHOLD = 0.6  # used if model outputs probability for BUY

# CSV Logger setup
TRADE_CSV = "training_data.csv"
MARKET_CSV = "market_signals.csv"

TRADE_FIELDS = [
    "timestamp", "symbol", "direction", "confidence",
    "ema50", "ema200", "rsi", "adx", "atr", "close",
    "profit", "status"
]

MARKET_FIELDS = [
    "timestamp", "symbol", "close",
    "ema50", "ema200", "rsi", "adx", "atr", "bb_width",
    "signal", "confidence", "pattern"
]

# =============================================
# MT5 SETUP
# =============================================

if not mt5.initialize():
    raise RuntimeError("MT5 initialization failed")

# =============================================
# INDICATOR HELPERS
# =============================================

def get_data(symbol=SYMBOL, timeframe=TIMEFRAME, n=MAX_BARS):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, n)
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    return df

def calculate_indicators(df):
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
    df["rsi"] = compute_rsi(df["close"], 14)
    df["atr"] = compute_atr(df, 14)
    df["adx"] = compute_adx(df, 14)
    df["bb_upper"], df["bb_middle"], df["bb_lower"] = bollinger_bands(df["close"], 20)
    df["bb_width"] = df["bb_upper"] - df["bb_lower"]
    return df

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(period).mean()
    avg_loss = pd.Series(loss).rolling(period).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs))

def compute_atr(df, period=14):
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def compute_adx(df, period=14):
    plus_dm = df['high'].diff()
    minus_dm = df['low'].diff() * -1
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm < 0] = 0
    tr = compute_atr(df, period)
    plus_di = 100 * (plus_dm.ewm(span=period).mean() / (tr + 1e-10))
    minus_di = 100 * (minus_dm.ewm(span=period).mean() / (tr + 1e-10))
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)) * 100
    adx = dx.ewm(span=period).mean()
    return adx

def bollinger_bands(series, period=20, std_dev=2):
    middle = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    return upper, middle, lower

# =============================================
# PATTERN DETECTION (BASIC)
# =============================================

def detect_pattern(df):
    """
    Detect a basic pattern on the last closed candle (use -2 index for last closed if -1 is forming).
    Patterns: doji, bullish_engulfing, bearish_engulfing, hammer
    Returns string name or ''.
    """
    if len(df) < 3:
        return ""
    # use the last closed candle (index -2)
    c = df.iloc[-2]
    p = df.iloc[-3]

    body = abs(c['close'] - c['open'])
    range_ = c['high'] - c['low']
    upper_wick = c['high'] - max(c['close'], c['open'])
    lower_wick = min(c['close'], c['open']) - c['low']

    # Doji: very small body relative to range
    if range_ > 0 and (body / range_) < 0.1:
        return "Doji"

    # Bullish engulfing: previous bearish, current bullish and engulfs previous body
    if (p['close'] < p['open']) and (c['close'] > c['open']) and (c['close'] > p['open']) and (c['open'] < p['close']):
        return "Bullish Engulfing"

    # Bearish engulfing
    if (p['close'] > p['open']) and (c['close'] < c['open']) and (c['open'] > p['close']) and (c['close'] < p['open']):
        return "Bearish Engulfing"

    # Hammer-like: small body near top for bullish hammer (long lower wick)
    # and inverted hammer for bearish hammer (long upper wick)
    if body > 0:
        if (lower_wick > 2 * body) and (upper_wick < body):
            return "Hammer"
        if (upper_wick > 2 * body) and (lower_wick < body):
            return "Inverted Hammer"

    return ""

# =============================================
# CSV LOGGING HELPERS
# =============================================

def ensure_csv(file_path, fieldnames):
    if not os.path.exists(file_path):
        with open(file_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

def append_csv(file_path, row, fieldnames):
    ensure_csv(file_path, fieldnames)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)

# =============================================
# SIGNAL LOGIC
# =============================================

def weighted_signal(df):
    row = df.iloc[-1]
    weights = {
        "ema_trend": 0.3,
        "adx_strength": 0.25,
        "price_action": 0.2,
        "volatility": 0.15,
        "rsi_confirm": 0.1,
    }

    score_buy, score_sell = 0, 0

    if row["ema50"] > row["ema200"]:
        score_buy += weights["ema_trend"]
    elif row["ema50"] < row["ema200"]:
        score_sell += weights["ema_trend"]

    if row["adx"] > 25:
        score_buy += weights["adx_strength"]
        score_sell += weights["adx_strength"]

    candle_body = abs(row["close"] - row["open"])
    if row["close"] > row["open"] and candle_body > 0.5 * row["atr"]:
        score_buy += weights["price_action"]
    elif row["open"] > row["close"] and candle_body > 0.5 * row["atr"]:
        score_sell += weights["price_action"]

    if row["atr"] > df["atr"].iloc[-5:].mean():
        score_buy += weights["volatility"]
        score_sell += weights["volatility"]

    if 55 <= row["rsi"] <= 70:
        score_buy += weights["rsi_confirm"]
    elif 30 <= row["rsi"] <= 45:
        score_sell += weights["rsi_confirm"]

    if score_buy >= CONF_THRESHOLD:
        return "BUY", score_buy
    elif score_sell >= CONF_THRESHOLD:
        return "SELL", score_sell
    else:
        return None, max(score_buy, score_sell)

# =============================================
# TRADE MANAGEMENT
# =============================================

def get_open_position():
    positions = mt5.positions_get(symbol=SYMBOL)
    return positions[0] if positions else None

def send_order(direction, price, atr, indicators):
    deviation = 20
    if direction == "BUY":
        sl = price - SL_MULTIPLIER * atr
        tp = price + TP_MULTIPLIER * atr
        order_type = mt5.ORDER_TYPE_BUY
    else:
        sl = price + SL_MULTIPLIER * atr
        tp = price - TP_MULTIPLIER * atr
        order_type = mt5.ORDER_TYPE_SELL

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": LOT_SIZE,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": deviation,
        "magic": 123456,
        "comment": "BalancedAutoTrader",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_FOK,
    }
    result = mt5.order_send(request)
    print("Trade result:", result)

    # Log trade open
    append_csv(TRADE_CSV, {
        "timestamp": datetime.now().isoformat(),
        "symbol": SYMBOL,
        "direction": direction,
        "confidence": indicators["confidence"],
        "ema50": indicators["ema50"],
        "ema200": indicators["ema200"],
        "rsi": indicators["rsi"],
        "adx": indicators["adx"],
        "atr": indicators["atr"],
        "close": indicators["close"],
        "profit": "",
        "status": "opened"
    }, TRADE_FIELDS)

    return result

def manage_trailing_stop(position, atr):
    if not position:
        return

    symbol_tick = mt5.symbol_info_tick(SYMBOL)
    price = symbol_tick.bid if position.type == 0 else symbol_tick.ask
    profit = position.profit

    trail_dist = TRAIL_DISTANCE_ATR * atr
    # keep your original multiplier logic but guarded
    try:
        if profit is not None and (profit >= 3 * atr * 10000):
            trail_dist = TRAIL_TIGHTEN_ATR * atr
    except Exception:
        pass

    if position.type == 0:
        new_sl = price - trail_dist
        if (position.sl is None) or (new_sl > position.sl):
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": SYMBOL,
                "position": position.ticket,
                "sl": new_sl,
                "tp": position.tp,
            }
            res = mt5.order_send(request)
            print(f"Trailing stop updated for BUY: SL={new_sl}")
            return res
    elif position.type == 1:
        new_sl = price + trail_dist
        if (position.sl is None) or (new_sl < position.sl) or (position.sl == 0.0):
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": SYMBOL,
                "position": position.ticket,
                "sl": new_sl,
                "tp": position.tp,
            }
            res = mt5.order_send(request)
            print(f"Trailing stop updated for SELL: SL={new_sl}")
            return res

# =============================================
# AI LOADER & PREDICT (optional)
# =============================================

_ai_model = None
_ai_scaler = None
_ai_model_type = None  # 'h5' or 'pkl'

def _find_latest(patterns, dirs=["models", "."]):
    candidates = []
    for d in dirs:
        for p in patterns:
            candidates.extend(glob.glob(os.path.join(d, p)))
    return max(candidates, key=os.path.getmtime) if candidates else None

def load_ai_model():
    """
    Attempts to load an AI model and scaler.
    Priority:
      1) Keras H5: model_balanced_ai.h5 + scaler_balanced_ai.pkl
      2) any .pkl model (pickled sklearn/custom) + latest scaler .pkl
    If none found, leaves AI disabled.
    """
    global _ai_model, _ai_scaler, _ai_model_type
    # Try explicit filenames first
    try:
        if os.path.exists(AI_MODEL_H5) and os.path.exists(AI_SCALER_PKL) and keras is not None and joblib is not None:
            _ai_model = keras.models.load_model(AI_MODEL_H5)
            _ai_scaler = joblib.load(AI_SCALER_PKL)
            _ai_model_type = "h5"
            print(f"🧠 Loaded Keras model {AI_MODEL_H5} and scaler {AI_SCALER_PKL}")
            return
    except Exception as e:
        print("⚠️ Failed loading explicit H5 model/scaler:", e)

    # Try generic latest .pkl model
    try:
        pkl_model = _find_latest(["*.pkl"], dirs=["models", "."])
        # skip scaler candidates that match scaler pattern
        if pkl_model:
            # avoid accidentally loading scaler as model: prefer filenames that are not 'scaler'
            if 'scaler' not in os.path.basename(pkl_model).lower():
                try:
                    with open(pkl_model, "rb") as f:
                        _ai_model = pickle.load(f)
                    _ai_model_type = "pkl"
                    print(f"🧠 Loaded pickled model: {pkl_model}")
                except Exception as e:
                    _ai_model = None
                    print("⚠️ Failed loading pickled model:", e)
        # find scaler
        scaler_candidate = _find_latest(["*scaler*.pkl", "scaler_*.pkl", "scaler.pkl"], dirs=["models", "."])
        if scaler_candidate:
            try:
                if joblib is not None:
                    _ai_scaler = joblib.load(scaler_candidate)
                else:
                    with open(scaler_candidate, "rb") as f:
                        _ai_scaler = pickle.load(f)
                print(f"📏 Loaded scaler: {scaler_candidate}")
            except Exception as e:
                _ai_scaler = None
                print("⚠️ Failed loading scaler:", e)
    except Exception as e:
        print("⚠️ Error during AI model discovery:", e)

    if _ai_model is None:
        print("⚠️ No AI model found — running rule-based only (AI optional).")
    else:
        print(f"✅ AI ready: type={_ai_model_type}")

def ai_predict_simple(row):
    """
    Simple AI decision using core indicators from the latest realtime row.
    Returns "BUY", "SELL" or None and confidence (if available).
    Uses: ema50, ema200, adx, rsi, atr, bb_width
    """
    if _ai_model is None:
        return None, None
    try:
        features = ["ema50","ema200","adx","rsi","atr","bb_width"]
        X = np.array([[row.get(f, np.nan) for f in features]], dtype=np.float64)
        # apply scaler if available
        try:
            if _ai_scaler is not None:
                Xs = _ai_scaler.transform(X)
            else:
                Xs = X
        except Exception as e:
            print("⚠️ Scaler transform failed:", e)
            Xs = X

        # Keras H5 model
        if _ai_model_type == "h5" and keras is not None:
            pred = _ai_model.predict(Xs, verbose=0)
            # if single-probability output (sigmoid)
            if pred.shape[-1] == 1:
                prob = float(pred[0][0])
                if prob >= AI_THRESHOLD:
                    return "BUY", prob
                elif prob <= (1 - AI_THRESHOLD):
                    return "SELL", 1 - prob  # approximate
                else:
                    return None, prob
            else:
                # multiclass softmax
                idx = int(np.argmax(pred, axis=1)[0])
                prob = float(np.max(pred[0]))
                if pred.shape[-1] == 3:
                    mapping = {0: "SELL", 1: None, 2: "BUY"}
                    return mapping.get(idx, None), prob
                else:
                    # fallback mapping
                    return ("BUY" if idx == 1 else "SELL"), prob

        # Pickled sklearn-like model
        else:
            if hasattr(_ai_model, "predict_proba"):
                probs = _ai_model.predict_proba(Xs)
                if probs.shape[1] == 2:
                    buy_prob = float(probs[0][1])
                    sell_prob = float(probs[0][0])
                    if buy_prob >= AI_THRESHOLD:
                        return "BUY", buy_prob
                    if sell_prob >= AI_THRESHOLD:
                        return "SELL", sell_prob
                    return None, max(buy_prob, sell_prob)
                else:
                    idx = int(np.argmax(probs, axis=1)[0])
                    prob = float(np.max(probs[0]))
                    if probs.shape[1] == 3:
                        mapping = {0: "SELL", 1: None, 2: "BUY"}
                        return mapping.get(idx, None), prob
                    return ("BUY" if idx == 1 else "SELL"), prob
            elif hasattr(_ai_model, "predict"):
                lab = _ai_model.predict(Xs)
                if isinstance(lab, (list, np.ndarray)):
                    lab = lab[0]
                try:
                    val = float(lab)
                    if val == 1.0:
                        return "BUY", 1.0
                    if val == -1.0:
                        return "SELL", 1.0
                    if val == 0.0:
                        return None, 1.0
                    return ("BUY" if val >= AI_THRESHOLD else None), val
                except Exception:
                    return None, None
            else:
                return None, None
    except Exception as e:
        print("⚠️ AI prediction error:", e)
        return None, None

# =============================================
# MAIN LOOP + LOGGING
# =============================================

def main_loop():
    print("AutoTrader started... Logging enabled.")
    ensure_csv(TRADE_CSV, TRADE_FIELDS)
    ensure_csv(MARKET_CSV, MARKET_FIELDS)

    last_logged_candle = None     # track last closed candle time for market_signals logging
    last_trade_order = None       # remember last order ticket to detect closes

    while True:
        try:
            df = get_data()
            df = calculate_indicators(df)
            signal, conf = weighted_signal(df)
            # use last closed candle for logging (index -2) to capture complete candle
            if len(df) < 3:
                time.sleep(5)
                continue
            closed_candle = df.iloc[-2]
            closed_time = pd.to_datetime(closed_candle['time'])

            # Market signals logging — once per closed candle
            if last_logged_candle is None or closed_time > last_logged_candle:
                pattern = detect_pattern(df)
                append_csv(MARKET_CSV, {
                    "timestamp": closed_time.isoformat(),
                    "symbol": SYMBOL,
                    "close": closed_candle["close"],
                    "ema50": closed_candle.get("ema50", ""),
                    "ema200": closed_candle.get("ema200", ""),
                    "rsi": closed_candle.get("rsi", ""),
                    "adx": closed_candle.get("adx", ""),
                    "atr": closed_candle.get("atr", ""),
                    "bb_width": closed_candle.get("bb_width", ""),
                    "signal": signal or "",
                    "confidence": conf,
                    "pattern": pattern
                }, MARKET_FIELDS)
                last_logged_candle = closed_time

            # Trading logic (uses last realtime row df.iloc[-1])
            row = df.iloc[-1]
            atr = row["atr"]
            position = get_open_position()

            # Open trade if none and signal
            if position is None and signal:
                # AI check: if AI model loaded, require agreement. If no model, proceed rule-based.
                ai_decision, ai_conf = ai_predict_simple(row)  # returns "BUY"/"SELL"/None
                if _ai_model is not None:
                    if ai_decision is None:
                        print(f"🤖 AI returned None (ai_conf={ai_conf}) — no consensus, skipping trade.")
                        time.sleep(60)
                        continue
                    if ai_decision != signal:
                        print(f"🤖 AI disagrees (AI={ai_decision}, rule={signal}, ai_conf={ai_conf}) — skipping trade.")
                        time.sleep(60)
                        continue
                    # else both agree -> proceed
                    print(f"✅ AI and rule agree on {signal} (ai_conf={ai_conf}) — executing trade.")
                else:
                    # No AI model: proceed in rule-only mode (behaviour preserved)
                    print("⚙️ No AI model found — executing rule-based trade.")

                tick = mt5.symbol_info_tick(SYMBOL)
                price = tick.ask if signal == "BUY" else tick.bid
                indicators = {
                    "ema50": row["ema50"],
                    "ema200": row["ema200"],
                    "rsi": row["rsi"],
                    "adx": row["adx"],
                    "atr": atr,
                    "close": row["close"],
                    "confidence": conf,
                }
                res = send_order(signal, price, atr, indicators)
                # try to capture the order ticket returned (if present)
                try:
                    if res and hasattr(res, "order") and res.order:
                        last_trade_order = int(res.order)
                except Exception:
                    last_trade_order = None

            # Manage any open trade
            elif position:
                manage_trailing_stop(position, atr)

                # try detect if the last_trade_order has closed via history (log profit)
                if last_trade_order is not None:
                    # get deals in recent timeframe (last 2 days safe)
                    to_time = datetime.now()
                    from_time = to_time - timedelta(days=2)
                    deals = mt5.history_deals_get(from_time, to_time)
                    if deals:
                        for deal in deals:
                            # match by order or position id (best-effort)
                            try:
                                # some brokers provide deal.order, some provide deal.position_id or deal.position
                                order_id = getattr(deal, "order", None)
                                pos_id = getattr(deal, "position_id", None) or getattr(deal, "position", None)
                                if order_id == last_trade_order or pos_id == last_trade_order:
                                    # log closed deal
                                    append_csv(TRADE_CSV, {
                                        "timestamp": datetime.now().isoformat(),
                                        "symbol": SYMBOL,
                                        "direction": "BUY" if position.type == 0 else "SELL",
                                        "confidence": conf,
                                        "ema50": row["ema50"],
                                        "ema200": row["ema200"],
                                        "rsi": row["rsi"],
                                        "adx": row["adx"],
                                        "atr": atr,
                                        "close": row["close"],
                                        "profit": getattr(deal, "profit", ""),
                                        "status": "closed"
                                    }, TRADE_FIELDS)
                                    last_trade_order = None
                                    break
                            except Exception:
                                continue

            print(f"{datetime.now()} | Signal={signal} | Confidence={conf:.2f}")
            time.sleep(60)

        except KeyboardInterrupt:
            print("Stopped manually.")
            break
        except Exception as e:
            # keep running on transient errors but print them for debugging
            print("Error in main loop:", e)
            time.sleep(5)

    mt5.shutdown()

# =============================================
# START
# =============================================

if __name__ == "__main__":
    # attempt to load AI at startup (optional)
    try:
        load_ai_model()
    except Exception as e:
        print("⚠️ AI loader threw an exception on startup:", e)
    main_loop()
