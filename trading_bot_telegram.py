#!/usr/bin/env python3
"""
Bot de señales de trading + Telegram.

Qué hace:
- Consulta velas de Binance mediante API pública.
- Calcula EMA 9/21, RSI y ATR.
- Genera señales LONG/SHORT cuando se cumplen las condiciones.
- Calcula precio de entrada, stop-loss y 2 take-profits.
- Envía la señal por Telegram.
- NO ejecuta órdenes reales. Para operar en Fomo hace falta la API oficial
  de Fomo y sus endpoints/autorización; no conviene inventarlos.

Instalación:
    pip install requests pandas python-dotenv

Crea un archivo .env:
    TELEGRAM_BOT_TOKEN=123456:ABC...
    TELEGRAM_CHAT_ID=123456789
    SYMBOLS=BTCUSDT,ETHUSDT,SOLUSDT
    INTERVAL=5m
    RISK_REWARD=2.0
    ATR_MULTIPLIER=1.5
    CHECK_SECONDS=60

Ejecuta:
    python trading_bot_telegram.py
"""

import os
import time
import logging
from datetime import datetime, timezone

import requests
import pandas as pd
from dotenv import load_dotenv


load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

SYMBOLS = [
    s.strip().upper()
    for s in os.getenv("SYMBOLS", "BTCUSDT,ETHUSDT,SOLUSDT").split(",")
    if s.strip()
]

INTERVAL = os.getenv("INTERVAL", "5m")
CHECK_SECONDS = int(os.getenv("CHECK_SECONDS", "60"))
RISK_REWARD = float(os.getenv("RISK_REWARD", "2.0"))
ATR_MULTIPLIER = float(os.getenv("ATR_MULTIPLIER", "1.5"))

BINANCE_URL = "https://api.binance.com/api/v3/klines"
TELEGRAM_URL = (
    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def get_klines(symbol: str, interval: str, limit: int = 200) -> pd.DataFrame:
    """Descarga velas públicas de Binance."""
    response = requests.get(
        BINANCE_URL,
        params={"symbol": symbol, "interval": interval, "limit": limit},
        timeout=15,
    )
    response.raise_for_status()
    raw = response.json()

    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_base", "taker_quote", "ignore",
    ]

    df = pd.DataFrame(raw, columns=columns)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Añade EMA, RSI y ATR."""
    df = df.copy()

    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, pd.NA)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi"] = df["rsi"].fillna(50)

    previous_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - previous_close).abs()
    tr3 = (df["low"] - previous_close).abs()

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["atr"] = true_range.rolling(14).mean()

    return df


def create_signal(df: pd.DataFrame):
    """
    Estrategia sencilla de confirmación:
    LONG:
      - EMA9 > EMA21
      - RSI entre 50 y 70
      - cierre > EMA9
    SHORT:
      - EMA9 < EMA21
      - RSI entre 30 y 50
      - cierre < EMA9

    El stop se calcula usando ATR.
    """
    if len(df) < 50:
        return None

    # Usamos la última vela cerrada, no la que todavía está formándose.
    row = df.iloc[-2]

    price = float(row["close"])
    ema9 = float(row["ema9"])
    ema21 = float(row["ema21"])
    rsi = float(row["rsi"])
    atr = float(row["atr"])

    if atr <= 0:
        return None

    if ema9 > ema21 and 50 <= rsi <= 70 and price > ema9:
        side = "LONG"
        entry = price
        stop = entry - ATR_MULTIPLIER * atr
        risk = entry - stop
        tp1 = entry + risk
        tp2 = entry + risk * RISK_REWARD

    elif ema9 < ema21 and 30 <= rsi <= 50 and price < ema9:
        side = "SHORT"
        entry = price
        stop = entry + ATR_MULTIPLIER * atr
        risk = stop - entry
        tp1 = entry - risk
        tp2 = entry - risk * RISK_REWARD

    else:
        return None

    if risk <= 0:
        return None

    return {
        "side": side,
        "entry": entry,
        "stop": stop,
        "tp1": tp1,
        "tp2": tp2,
        "rsi": rsi,
        "ema9": ema9,
        "ema21": ema21,
        "atr": atr,
        "candle_time": row["open_time"],
    }


def fmt_price(price: float) -> str:
    if price >= 1000:
        return f"{price:,.2f}"
    if price >= 1:
        return f"{price:,.4f}"
    return f"{price:.8f}"


def format_signal(symbol: str, signal: dict) -> str:
    side_emoji = "🟢" if signal["side"] == "LONG" else "🔴"

    return (
        f"{side_emoji} <b>SEÑAL {signal['side']}</b>\n\n"
        f"📌 <b>Par:</b> {symbol}\n"
        f"💰 <b>Entrada:</b> {fmt_price(signal['entry'])}\n"
        f"🛑 <b>Stop-loss:</b> {fmt_price(signal['stop'])}\n"
        f"🎯 <b>TP1:</b> {fmt_price(signal['tp1'])}\n"
        f"🎯 <b>TP2:</b> {fmt_price(signal['tp2'])}\n\n"
        f"📊 RSI: {signal['rsi']:.1f}\n"
        f"EMA9: {fmt_price(signal['ema9'])}\n"
        f"EMA21: {fmt_price(signal['ema21'])}\n"
        f"ATR: {fmt_price(signal['atr'])}\n\n"
        f"⚠️ Señal automática. No garantiza beneficios."
    )


def send_telegram(message: str) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        raise RuntimeError(
            "Faltan TELEGRAM_BOT_TOKEN y/o TELEGRAM_CHAT_ID en .env"
        )

    response = requests.post(
        TELEGRAM_URL,
        json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=15,
    )
    response.raise_for_status()


def validate_config():
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        raise SystemExit(
            "Configura TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID en .env"
        )

    if not SYMBOLS:
        raise SystemExit("No hay símbolos configurados.")

    if CHECK_SECONDS < 10:
        raise SystemExit("CHECK_SECONDS debe ser >= 10.")


def main():
    validate_config()

    logging.info("Bot iniciado.")
    logging.info("Símbolos: %s", ", ".join(SYMBOLS))
    logging.info("Intervalo: %s", INTERVAL)

    # Evita mandar repetidamente la misma señal en cada comprobación.
    last_signal_key = {}

    while True:
        for symbol in SYMBOLS:
            try:
                df = get_klines(symbol, INTERVAL)
                df = add_indicators(df)
                signal = create_signal(df)

                if signal is None:
                    logging.info("%s | sin señal", symbol)
                    continue

                candle_time = str(signal["candle_time"])
                signal_key = (
                    candle_time,
                    signal["side"],
                    round(signal["entry"], 8),
                )

                if last_signal_key.get(symbol) == signal_key:
                    logging.info("%s | señal ya enviada", symbol)
                    continue

                message = format_signal(symbol, signal)
                send_telegram(message)

                last_signal_key[symbol] = signal_key
                logging.info("%s | señal enviada", symbol)

            except requests.RequestException as exc:
                logging.error("%s | error de red/API: %s", symbol, exc)
            except Exception as exc:
                logging.exception("%s | error: %s", symbol, exc)

        time.sleep(CHECK_SECONDS)


if __name__ == "__main__":
    main()
