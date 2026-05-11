import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import streamlit as st
from data import get_stock_data, add_indicators

FEATURE_COLS = [
    "RSI", "MACD", "MACD_signal", "MACD_hist",
    "SMA_20", "SMA_50", "EMA_12", "EMA_26",
    "BB_upper", "BB_lower", "BB_width", "ATR",
    "Volume_ratio", "ROC", "Stoch", "Williams_R", "CCI",
    "Return", "SMA_cross", "Price_to_SMA20",
    "Price_to_SMA200", "Volatility"
]

def build_features(df):
    df = df.copy()
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    df.dropna(inplace=True)
    available = [f for f in FEATURE_COLS if f in df.columns]
    return df[available], df["Target"], available

def get_risk_metrics(df):
    returns = df["Close"].pct_change().dropna()
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
    rolling_max = df["Close"].cummax()
    drawdown = (df["Close"] - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    volatility = returns.std() * np.sqrt(252)
    win_rate = (returns > 0).sum() / len(returns)
    return {
        "Sharpe Ratio": round(sharpe, 2),
        "Max Drawdown": f"{max_drawdown:.1%}",
        "Annual Volatility": f"{volatility:.1%}",
        "Win Rate": f"{win_rate:.1%}"
    }

@st.cache_resource
def train_model(ticker):
    df = get_stock_data(ticker, period="2y")
    df = add_indicators(df)
    X, y, features = build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    xgb = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, eval_metric="logloss", verbosity=0
    )
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=6,
        random_state=42, n_jobs=-1
    )
    ensemble = VotingClassifier(
        estimators=[("xgb", xgb), ("rf", rf)],
        voting="soft"
    )
    ensemble.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, ensemble.predict(X_test_scaled))
    return ensemble, scaler, features, round(acc, 3)

def get_signal(model, scaler, df, feature_cols):
    available = [f for f in feature_cols if f in df.columns]
    latest = df[available].dropna().iloc[-1:]
    latest_scaled = scaler.transform(latest)
    pred = model.predict(latest_scaled)[0]
    proba = model.predict_proba(latest_scaled)[0]
    confidence = proba[pred]
    signal = "BUY" if pred == 1 else "SELL"
    buy_prob = proba[1]
    sell_prob = proba[0]
    return signal, confidence, buy_prob, sell_prob