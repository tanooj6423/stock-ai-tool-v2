from groq import Groq
from dotenv import load_dotenv
import os
import streamlit as st

load_dotenv()

def get_client():
    key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", "")
    return Groq(api_key=key)

@st.cache_data(ttl=3600)
def explain_signal(ticker, signal, confidence, sentiment,
                   rsi, macd, accuracy, buy_prob, sell_prob,
                   sharpe=None, max_drawdown=None,
                   pe_ratio=None, week52_high=None,
                   week52_low=None, current_price=None,
                   correlation=None, sector=None):

    technicals = f"""
- Signal: {signal} (confidence: {confidence:.1%}, model accuracy: {accuracy:.1%})
- Buy probability: {buy_prob:.1%} | Sell probability: {sell_prob:.1%}
- RSI: {rsi:.1f} ({'overbought' if rsi > 70 else 'oversold' if rsi < 30 else 'neutral'})
- MACD: {macd:.2f}
- News sentiment: {sentiment}"""

    risk = ""
    if sharpe:
        risk += f"\n- Sharpe Ratio: {sharpe}"
    if max_drawdown:
        risk += f"\n- Max Drawdown: {max_drawdown}"

    fundamentals = ""
    if pe_ratio and pe_ratio != "N/A":
        fundamentals += f"\n- P/E Ratio: {round(pe_ratio, 1)}"
    if week52_high and week52_high != "N/A":
        fundamentals += f"\n- 52W Range: ₹{week52_low} — ₹{week52_high}"
    if current_price and week52_high and week52_high != "N/A":
        pct = ((current_price - week52_high) / week52_high) * 100
        fundamentals += f"\n- vs 52W High: {pct:.1f}%"
    if correlation:
        fundamentals += f"\n- Nifty 50 correlation: {correlation}"
    if sector and sector != "N/A":
        fundamentals += f"\n- Sector: {sector}"

    prompt = f"""You are a senior equity analyst at a top-tier Indian investment bank specialising in NSE-listed stocks.

Analyse {ticker} based on the following data and produce a structured investment brief.

TECHNICAL DATA:{technicals}

{f'RISK METRICS:{risk}' if risk else ''}
{f'FUNDAMENTAL DATA:{fundamentals}' if fundamentals else ''}

Write a professional 5-point analysis:
1. Technical outlook — what the indicators collectively suggest
2. Momentum & sentiment — strength of the move and news context
3. Risk assessment — key risks, volatility, drawdown context
4. Fundamental context — valuation and positioning
5. Summary verdict — one decisive sentence

Use precise financial language appropriate for both professional traders and informed retail investors.
End with: "This is not financial advice."
"""
    response = get_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=800
    )
    return response.choices[0].message.content