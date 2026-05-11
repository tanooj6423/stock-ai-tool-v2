import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from data import (get_stock_data, add_indicators, get_fundamentals,
                  get_support_resistance, get_nifty_data,
                  get_nifty_correlation, validate_ticker, POPULAR)
from model import train_model, get_signal, get_risk_metrics
from sentiment import get_news_sentiment
from ai_explain import explain_signal

st.set_page_config(
    page_title="NSE Stock Intelligence",
    layout="wide",
    page_icon="📈"
)

st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.4rem; }
[data-testid="stMetricLabel"] { font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)

st.title("📈 NSE Stock Intelligence Platform")
st.caption("Professional-grade AI equity analysis for Indian markets. For informational purposes only. Not financial advice.")

st.sidebar.markdown("## Stock selection")
mode = st.sidebar.radio("", ["Popular stocks", "Search any NSE stock"], label_visibility="collapsed")
if mode == "Popular stocks":
    ticker = st.sidebar.selectbox("Select stock", POPULAR)
else:
    raw = st.sidebar.text_input("Enter NSE symbol", placeholder="e.g. ZOMATO, IRFC, MOTHERSON")
    if raw:
        with st.sidebar:
            with st.spinner("Validating..."):
                result = validate_ticker(raw)
        if result:
            st.sidebar.success(f"Found: {result}")
            ticker = result
        else:
            st.sidebar.error("Symbol not found. Check spelling.")
            ticker = POPULAR[0]
    else:
        ticker = POPULAR[0]

tab1, tab2, tab3, tab4 = st.tabs(["📊 Analysis", "🔮 Price Forecast", "🔍 Screener", "📁 Portfolio"])

with tab1:
    with st.spinner("Loading market data..."):
        df = get_stock_data(ticker, period="2y")
        df = add_indicators(df)
        df.dropna(inplace=True)
        fundamentals = get_fundamentals(ticker)
        nifty_df = get_nifty_data()
        correlation = get_nifty_correlation(df, nifty_df)
        support_levels, resistance_levels = get_support_resistance(df)

    price = df["Close"].iloc[-1]
    prev = df["Close"].iloc[-2]
    change = ((price - prev) / prev) * 100

    st.markdown(f"### {ticker.replace('.NS', '')} — ₹{price:,.2f}")
    st.caption(f"Sector: {fundamentals.get('Sector', 'N/A')} | Industry: {fundamentals.get('Industry', 'N/A')}")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Price", f"₹{price:,.2f}", f"{change:+.2f}%")
    c2.metric("RSI", f"{df['RSI'].iloc[-1]:.1f}")
    c3.metric("MACD", f"{df['MACD'].iloc[-1]:.2f}")
    c4.metric("52W High", f"₹{fundamentals.get('52W High', 'N/A')}")
    c5.metric("52W Low", f"₹{fundamentals.get('52W Low', 'N/A')}")
    c6.metric("Nifty Corr.", f"{correlation}" if correlation else "N/A")

    st.markdown("---")

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price"
    ))
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20",
                             line=dict(color="orange", width=1)))
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50",
                             line=dict(color="blue", width=1)))
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_200"], name="SMA 200",
                             line=dict(color="purple", width=1)))
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], name="BB Upper",
                             line=dict(color="gray", width=1, dash="dash")))
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], name="BB Lower",
                             line=dict(color="gray", width=1, dash="dash"),
                             fill="tonexty", fillcolor="rgba(128,128,128,0.1)"))
    for r in resistance_levels:
        fig.add_hline(y=r, line_dash="dot", line_color="red",
                      annotation_text=f"R: ₹{r:,.0f}", annotation_position="right")
    for s in support_levels:
        fig.add_hline(y=s, line_dash="dot", line_color="green",
                      annotation_text=f"S: ₹{s:,.0f}", annotation_position="right")
    fig.update_layout(title=f"{ticker} — Price chart with support & resistance",
                      xaxis_rangeslider_visible=False, height=550)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df.index, y=df["RSI"],
                                     line=dict(color="purple"), name="RSI"))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red",
                          annotation_text="Overbought (70)")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green",
                          annotation_text="Oversold (30)")
        fig_rsi.update_layout(title="RSI", height=250, showlegend=False)
        st.plotly_chart(fig_rsi, use_container_width=True)

    with col2:
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=df.index, y=df["MACD"],
                                      name="MACD", line=dict(color="blue")))
        fig_macd.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"],
                                      name="Signal", line=dict(color="orange")))
        fig_macd.add_trace(go.Bar(x=df.index, y=df["MACD_hist"],
                                  name="Histogram",
                                  marker_color=["green" if v >= 0 else "red"
                                                for v in df["MACD_hist"]]))
        fig_macd.update_layout(title="MACD", height=250)
        st.plotly_chart(fig_macd, use_container_width=True)

    fig_vol = go.Figure()
    fig_vol.add_trace(go.Bar(
        x=df.index, y=df["Volume"],
        marker_color=["green" if df["Close"].iloc[i] >= df["Open"].iloc[i]
                      else "red" for i in range(len(df))],
        name="Volume"
    ))
    fig_vol.add_trace(go.Scatter(x=df.index, y=df["Volume_SMA"],
                                 name="Vol SMA 20", line=dict(color="white")))
    fig_vol.update_layout(title="Volume", height=200, showlegend=False)
    st.plotly_chart(fig_vol, use_container_width=True)

    st.markdown("---")
    st.subheader("Model signal")
    with st.spinner("Running ensemble model..."):
        model, scaler, features, accuracy = train_model(ticker)
        signal, confidence, buy_prob, sell_prob = get_signal(model, scaler, df, features)
        risk_metrics = get_risk_metrics(df)

    color = "green" if signal == "BUY" else "red"
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(f"### :{color}[{signal}]")
    c2.metric("Confidence", f"{confidence:.1%}")
    c3.metric("Buy probability", f"{buy_prob:.1%}")
    c4.metric("Sell probability", f"{sell_prob:.1%}")
    c5.metric("Model accuracy", f"{accuracy:.1%}")
    c6.metric("Sharpe ratio", risk_metrics["Sharpe Ratio"])

    r1, r2, r3 = st.columns(3)
    r1.metric("Max drawdown", risk_metrics["Max Drawdown"])
    r2.metric("Annual volatility", risk_metrics["Annual Volatility"])
    r3.metric("Win rate", risk_metrics["Win Rate"])

    st.markdown("---")
    if fundamentals:
        st.subheader("Fundamentals")
        fcols = st.columns(4)
        items = [(k, v) for k, v in fundamentals.items()
                 if k not in ["Sector", "Industry"]]
        for i, (k, v) in enumerate(items):
            if k == "Market Cap" and isinstance(v, (int, float)):
                fcols[i % 4].metric(k, f"₹{v/1e9:.0f}B")
            elif k == "Dividend Yield" and isinstance(v, float):
                fcols[i % 4].metric(k, f"{v:.1%}")
            else:
                fcols[i % 4].metric(k, f"{round(v,2)}" if isinstance(v, float) else str(v))

    st.markdown("---")
    st.subheader("News sentiment")
    with st.spinner("Analysing news..."):
        sentiment, sent_conf, distribution, headlines = get_news_sentiment(ticker)

    color_s = "green" if sentiment == "positive" else "red" if sentiment == "negative" else "gray"
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Sentiment", sentiment.capitalize())
    sc2.metric("Confidence", f"{sent_conf:.1%}")
    sc3.metric("Positive score", f"{distribution.get('positive', 0):.1%}")

    for h in headlines:
        st.write(f"- {h}")

    st.markdown("---")
    st.subheader("AI analysis")
    with st.spinner("Generating investment brief..."):
        explanation = explain_signal(
            ticker, signal, confidence, sentiment,
            df["RSI"].iloc[-1], df["MACD"].iloc[-1],
            accuracy, buy_prob, sell_prob,
            sharpe=risk_metrics["Sharpe Ratio"],
            max_drawdown=risk_metrics["Max Drawdown"],
            pe_ratio=fundamentals.get("PE Ratio"),
            week52_high=fundamentals.get("52W High"),
            week52_low=fundamentals.get("52W Low"),
            current_price=price,
            correlation=correlation,
            sector=fundamentals.get("Sector")
        )
    st.info(explanation)

with tab2:
    st.subheader("30-day price forecast")
    try:
        from prophet import Prophet
        ticker_f = st.selectbox("Select stock", POPULAR, key="fc")
        with st.spinner("Running forecast model..."):
            df_f = get_stock_data(ticker_f, period="2y")
            pf = df_f.reset_index()[["Date", "Close"]].copy()
            pf.columns = ["ds", "y"]
            pf["ds"] = pf["ds"].dt.tz_localize(None)
            m = Prophet(weekly_seasonality=True,
                        yearly_seasonality=True,
                        daily_seasonality=False)
            m.fit(pf)
            future = m.make_future_dataframe(periods=30)
            forecast = m.predict(future)

        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=pf["ds"], y=pf["y"],
                                   name="Actual", line=dict(color="white")))
        fig_f.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"],
                                   name="Forecast", line=dict(color="orange")))
        fig_f.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat_upper"],
                                   line=dict(color="rgba(255,165,0,0.2)"),
                                   showlegend=False))
        fig_f.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat_lower"],
                                   line=dict(color="rgba(255,165,0,0.2)"),
                                   fill="tonexty",
                                   fillcolor="rgba(255,165,0,0.1)",
                                   showlegend=False))
        fig_f.update_layout(title=f"{ticker_f} — 30-day forecast", height=500)
        st.plotly_chart(fig_f, use_container_width=True)

        last_forecast = forecast["yhat"].iloc[-1]
        last_actual = pf["y"].iloc[-1]
        change_f = ((last_forecast - last_actual) / last_actual) * 100
        c1, c2, c3 = st.columns(3)
        c1.metric("Current price", f"₹{last_actual:,.2f}")
        c2.metric("Forecast (30 days)", f"₹{last_forecast:,.2f}")
        c3.metric("Expected change", f"{change_f:+.1f}%")
        st.caption("Prophet forecast based on trend and seasonality only. Not financial advice.")
    except ImportError:
        st.warning("Run `pip install prophet` to enable forecasting.")

with tab3:
    st.subheader("Stock screener — NSE watchlist ranked by signal")
    selected = st.multiselect("Select stocks to screen", POPULAR,
                               default=POPULAR[:8])
    if st.button("Run screener", type="primary"):
        results = []
        bar = st.progress(0)
        status = st.empty()
        for i, t in enumerate(selected):
            status.text(f"Analysing {t}...")
            try:
                df_s = get_stock_data(t, period="2y")
                df_s = add_indicators(df_s)
                df_s.dropna(inplace=True)
                m_s, sc_s, f_s, acc_s = train_model(t)
                sig_s, conf_s, buy_p, sell_p = get_signal(m_s, sc_s, df_s, f_s)
                risk_s = get_risk_metrics(df_s)
                price_s = df_s["Close"].iloc[-1]
                prev_s = df_s["Close"].iloc[-2]
                chg_s = ((price_s - prev_s) / prev_s) * 100
                results.append({
                    "Ticker": t.replace(".NS", ""),
                    "Price": f"₹{price_s:,.2f}",
                    "Change": f"{chg_s:+.2f}%",
                    "Signal": sig_s,
                    "Confidence": f"{conf_s:.1%}",
                    "Buy prob": f"{buy_p:.1%}",
                    "RSI": f"{df_s['RSI'].iloc[-1]:.1f}",
                    "Sharpe": risk_s["Sharpe Ratio"],
                    "Accuracy": f"{acc_s:.1%}"
                })
            except Exception as e:
                results.append({"Ticker": t.replace(".NS", ""),
                                 "Signal": "Error", "Confidence": "-"})
            bar.progress((i + 1) / len(selected))
        status.empty()
        df_r = pd.DataFrame(results)
        buys = df_r[df_r["Signal"] == "BUY"].sort_values("Confidence", ascending=False)
        sells = df_r[df_r["Signal"] == "SELL"].sort_values("Confidence", ascending=False)
        st.markdown("#### Buy signals")
        st.dataframe(buys, use_container_width=True)
        st.markdown("#### Sell signals")
        st.dataframe(sells, use_container_width=True)

with tab4:
    st.subheader("Portfolio tracker")
    st.markdown("Enter your holdings to see combined analysis.")
    with st.form("portfolio_form"):
        col1, col2, col3 = st.columns(3)
        t1 = col1.selectbox("Stock 1", POPULAR, key="p1")
        q1 = col2.number_input("Quantity", min_value=0, value=10, key="q1")
        p1 = col3.number_input("Avg buy price ₹", min_value=0.0, value=0.0, key="p1p")
        col4, col5, col6 = st.columns(3)
        t2 = col4.selectbox("Stock 2", POPULAR, index=1, key="p2")
        q2 = col5.number_input("Quantity", min_value=0, value=10, key="q2")
        p2 = col6.number_input("Avg buy price ₹", min_value=0.0, value=0.0, key="p2p")
        col7, col8, col9 = st.columns(3)
        t3 = col7.selectbox("Stock 3", POPULAR, index=2, key="p3")
        q3 = col8.number_input("Quantity", min_value=0, value=10, key="q3")
        p3 = col9.number_input("Avg buy price ₹", min_value=0.0, value=0.0, key="p3p")
        submitted = st.form_submit_button("Analyse portfolio", type="primary")

    if submitted:
        holdings = [(t1, q1, p1), (t2, q2, p2), (t3, q3, p3)]
        holdings = [(t, q, p) for t, q, p in holdings if q > 0]
        total_invested = 0
        total_current = 0
        portfolio_data = []
        for ticker_p, qty, avg_price in holdings:
            try:
                df_p = get_stock_data(ticker_p, period="2y")
                df_p = add_indicators(df_p)
                df_p.dropna(inplace=True)
                current_p = df_p["Close"].iloc[-1]
                invested = qty * avg_price if avg_price > 0 else qty * current_p
                current_val = qty * current_p
                pnl = current_val - invested
                pnl_pct = (pnl / invested * 100) if invested > 0 else 0
                m_p, sc_p, f_p, acc_p = train_model(ticker_p)
                sig_p, conf_p, _, _ = get_signal(m_p, sc_p, df_p, f_p)
                total_invested += invested
                total_current += current_val
                portfolio_data.append({
                    "Stock": ticker_p.replace(".NS", ""),
                    "Qty": qty,
                    "Avg price": f"₹{avg_price:,.2f}" if avg_price > 0 else "N/A",
                    "Current": f"₹{current_p:,.2f}",
                    "Value": f"₹{current_val:,.2f}",
                    "P&L": f"₹{pnl:+,.2f}" if avg_price > 0 else "N/A",
                    "Return": f"{pnl_pct:+.1f}%" if avg_price > 0 else "N/A",
                    "Signal": sig_p,
                    "Confidence": f"{conf_p:.1%}"
                })
            except Exception as e:
                continue

        total_pnl = total_current - total_invested
        total_pnl_pct = (total_pnl / total_invested * 100) if total_invested > 0 else 0
        pc1, pc2, pc3 = st.columns(3)
        pc1.metric("Total invested", f"₹{total_invested:,.2f}")
        pc2.metric("Current value", f"₹{total_current:,.2f}")
        pc3.metric("Total P&L", f"₹{total_pnl:+,.2f}", f"{total_pnl_pct:+.1f}%")
        st.dataframe(pd.DataFrame(portfolio_data), use_container_width=True)

        fig_pie = px.pie(
            values=[d["Qty"] for d in portfolio_data],
            names=[d["Stock"] for d in portfolio_data],
            title="Portfolio allocation"
        )
        st.plotly_chart(fig_pie, use_container_width=True)