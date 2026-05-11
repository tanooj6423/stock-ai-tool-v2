---
title: Stock AI Tool V2
emoji: 📈
colorFrom: green
colorTo: blue
sdk: streamlit
sdk_version: "1.57.0"
python_version: "3.11"
app_file: app.py
pinned: false
---

<div align="center">

<img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Streamlit-1.57-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
<img src="https://img.shields.io/badge/XGBoost-ML%20Engine-006400?style=for-the-badge"/>
<img src="https://img.shields.io/badge/NSE-Live%20Data-blue?style=for-the-badge"/>
<img src="https://img.shields.io/badge/AI-Llama%203-8A2BE2?style=for-the-badge"/>

# NSE Stock Intelligence Platform v2

### Professional-grade AI equity analysis for Indian markets

</div>

---

## Overview

A full-stack quantitative research platform combining machine learning, natural language processing, and real-time market data — built for traders and investors who demand more than a chart.

---

## Core modules

| Module | Technology | Function |
|---|---|---|
| Signal engine | XGBoost + RandomForest Ensemble | Buy/sell signal with confidence score |
| Price forecast | Facebook Prophet | 30-day trend projection with confidence bands |
| Sentiment layer | finBERT NLP | Real-time news sentiment scoring |
| AI analyst | Llama 3.3 via Groq | Structured plain-English trade thesis |
| Screener | Multi-model voting | Full watchlist ranked by signal strength |
| Portfolio tracker | Live P&L | Holdings analysis with allocation chart |
| Fundamentals | yfinance API | P/E, market cap, beta, 52-week range |

---

## Signal methodology
Live NSE price data (yfinance)
↓
Feature engineering — RSI, MACD, Bollinger Bands,
EMA, SMA cross, ATR, volume ratio, momentum, stochastic,
Williams %R, CCI, volatility, Nifty correlation
↓
XGBoost + RandomForest ensemble trained on 2 years of history
↓
Ensemble signal — BUY / SELL + confidence %
↓
finBERT news sentiment overlay
↓
Llama 3.3 70B trade thesis generation

---

## Technical indicators

`RSI` `MACD` `MACD Signal` `MACD Histogram` `SMA 20` `SMA 50` `SMA 200` `EMA 12` `EMA 26` `Bollinger Bands` `ATR` `Stochastic` `Williams %R` `CCI` `Volume Ratio` `Rate of Change` `SMA Cross` `Price to SMA20` `Price to SMA200` `Daily Return` `BB Width` `Volatility`

---

## Risk metrics

`Sharpe Ratio` `Max Drawdown` `Annual Volatility` `Win Rate` `Nifty 50 Correlation`

---

## Stack

| Layer | Tools |
|---|---|
| Data | yfinance · NSE API |
| Models | XGBoost · RandomForest · scikit-learn · Facebook Prophet |
| NLP | ProsusAI/finBERT · HuggingFace Transformers |
| AI | Llama 3.3 70B via Groq API |
| Frontend | Streamlit · Plotly |
| Hosting | HuggingFace Spaces |

---

## Disclaimer

> This platform is for **informational and educational purposes only**. Nothing presented here constitutes financial advice, investment recommendations, or solicitation to buy or sell securities. Past model performance does not guarantee future results. Always conduct independent research and consult a SEBI-registered advisor before making investment decisions.