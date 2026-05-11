import yfinance as yf
import pandas as pd
import numpy as np
import ta
import streamlit as st

NIFTY50 = "^NSEI"

POPULAR = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "WIPRO.NS",
    "ICICIBANK.NS", "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS",
    "KOTAKBANK.NS", "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS",
    "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS", "BAJFINANCE.NS",
    "NESTLEIND.NS", "TECHM.NS", "HCLTECH.NS", "ULTRACEMCO.NS",
    "POWERGRID.NS", "NTPC.NS", "ONGC.NS", "TATAMOTORS.NS",
    "TATASTEEL.NS", "JSWSTEEL.NS", "ADANIENT.NS", "ADANIPORTS.NS",
    "COALINDIA.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS",
    "BAJAJFINSV.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS", "HEROMOTOCO.NS",
    "BRITANNIA.NS", "DABUR.NS", "MARICO.NS", "PIDILITIND.NS",
    "HAVELLS.NS", "VOLTAS.NS", "INDIGO.NS", "IRCTC.NS",
    "ZOMATO.NS", "NYKAA.NS", "DMART.NS", "TRENT.NS",
    "PERSISTENT.NS", "MPHASIS.NS", "LTIM.NS", "COFORGE.NS"
]

@st.cache_data(ttl=3600)
def get_stock_data(ticker, period="2y"):
    df = yf.Ticker(ticker).history(period=period)
    df.dropna(inplace=True)
    return df

@st.cache_data(ttl=3600)
def get_nifty_data(period="2y"):
    df = yf.Ticker(NIFTY50).history(period=period)
    df.dropna(inplace=True)
    return df

@st.cache_data(ttl=3600)
def get_fundamentals(ticker):
    try:
        info = yf.Ticker(ticker).info
        return {
            "PE Ratio": info.get("trailingPE", "N/A"),
            "Market Cap": info.get("marketCap", "N/A"),
            "52W High": info.get("fiftyTwoWeekHigh", "N/A"),
            "52W Low": info.get("fiftyTwoWeekLow", "N/A"),
            "Dividend Yield": info.get("dividendYield", "N/A"),
            "Beta": info.get("beta", "N/A"),
            "Sector": info.get("sector", "N/A"),
            "Industry": info.get("industry", "N/A"),
        }
    except:
        return {}

def add_indicators(df):
    df = df.copy()
    df["RSI"] = ta.momentum.RSIIndicator(df["Close"]).rsi()
    macd = ta.trend.MACD(df["Close"])
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_hist"] = macd.macd_diff()
    df["SMA_20"] = ta.trend.SMAIndicator(df["Close"], window=20).sma_indicator()
    df["SMA_50"] = ta.trend.SMAIndicator(df["Close"], window=50).sma_indicator()
    df["SMA_200"] = ta.trend.SMAIndicator(df["Close"], window=200).sma_indicator()
    df["EMA_12"] = ta.trend.EMAIndicator(df["Close"], window=12).ema_indicator()
    df["EMA_26"] = ta.trend.EMAIndicator(df["Close"], window=26).ema_indicator()
    bb = ta.volatility.BollingerBands(df["Close"])
    df["BB_upper"] = bb.bollinger_hband()
    df["BB_lower"] = bb.bollinger_lband()
    df["BB_mid"] = bb.bollinger_mavg()
    df["BB_width"] = bb.bollinger_wband()
    df["ATR"] = ta.volatility.AverageTrueRange(
        df["High"], df["Low"], df["Close"]).average_true_range()
    df["Volume_SMA"] = df["Volume"].rolling(window=20).mean()
    df["Volume_ratio"] = df["Volume"] / df["Volume_SMA"]
    df["ROC"] = ta.momentum.ROCIndicator(df["Close"]).roc()
    df["Stoch"] = ta.momentum.StochasticOscillator(
        df["High"], df["Low"], df["Close"]).stoch()
    df["Williams_R"] = ta.momentum.WilliamsRIndicator(
        df["High"], df["Low"], df["Close"]).williams_r()
    df["CCI"] = ta.trend.CCIIndicator(
        df["High"], df["Low"], df["Close"]).cci()
    df["Return"] = df["Close"].pct_change()
    df["SMA_cross"] = (df["SMA_20"] - df["SMA_50"]) / df["SMA_50"]
    df["Price_to_SMA20"] = (df["Close"] - df["SMA_20"]) / df["SMA_20"]
    df["Price_to_SMA200"] = (df["Close"] - df["SMA_200"]) / df["SMA_200"]
    df["Volatility"] = df["Return"].rolling(window=20).std()
    df.dropna(inplace=True)
    return df

def get_support_resistance(df, window=20):
    highs = df["High"].rolling(window=window, center=True).max()
    lows = df["Low"].rolling(window=window, center=True).min()
    resistance = df["High"][df["High"] == highs].dropna()
    support = df["Low"][df["Low"] == lows].dropna()
    current_price = df["Close"].iloc[-1]
    resistance_levels = sorted(
        [r for r in resistance.values if r > current_price])[:3]
    support_levels = sorted(
        [s for s in support.values if s < current_price], reverse=True)[:3]
    return support_levels, resistance_levels

def get_nifty_correlation(stock_df, nifty_df):
    try:
        stock_returns = stock_df["Close"].pct_change().dropna()
        nifty_returns = nifty_df["Close"].pct_change().dropna()
        aligned = pd.concat(
            [stock_returns, nifty_returns], axis=1).dropna()
        aligned.columns = ["stock", "nifty"]
        correlation = aligned["stock"].corr(aligned["nifty"])
        return round(correlation, 3)
    except:
        return None

@st.cache_data(ttl=86400)
def validate_ticker(ticker):
    try:
        ticker = ticker.upper().strip()
        if not ticker.endswith(".NS"):
            ticker = ticker + ".NS"
        df = yf.Ticker(ticker).history(period="5d")
        return ticker if not df.empty else None
    except:
        return None