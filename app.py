import streamlit as st
import pandas as pd
import datetime
import re
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import os
import google.generativeai as genai

API_KEY = "AIzaSyAHCaa1BMdgnaucoSD5_kK2HTzSd4JikhE"

genai.configure(api_key=API_KEY)

from final_code import (
    download_crypto_prices, process_and_save_single_coin,
    download_crypto_news, filter_news_by_symbols, run_sentiment_pipeline,
    sentiment_signal_study_from_csv, optimisation, make_news_dir, make_fig_dir,
    save_portfolio_weights_plot, signal_study
)

st.set_page_config(page_title="Crypto Market Sentiment Dashboard", page_icon="🪙", layout="wide")

# ======= 重置函数 ==========
def reset_all():
    for key in [
        "symbols", "start_date", "end_date", "price_data",
        "df_news", "weights", "analysis_finished", "ai_advice"
    ]:
        if key in st.session_state:
            del st.session_state[key]

# ========== 页面顶部的重置按钮 ==========
if st.button("🔄 Reset and Start New Analysis"):
    reset_all()
    st.rerun()

# ================== 页面主内容 ==================
st.title("🪙 Crypto Multi-Asset Sentiment & Strategy Dashboard")
st.markdown("""
Enter **one or more crypto symbols** (e.g. BTC,ETH,SOL), choose the time window,  
and the app will automatically fetch price/news, run sentiment and signal analysis, and visualize all results.
""")

def generate_ai_advice(symbols, start_date, end_date, price_data, df_news, weights):
    advice_lines = []
    for symbol in symbols:
        price = price_data.get(symbol)
        if price is not None:
            price_trend = "rose" if price["close"].iloc[-1] > price["close"].iloc[0] else "fell"
            last_return = price["daily_return"].iloc[-1]
        else:
            price_trend = "N/A"
            last_return = "N/A"
        news = df_news[df_news['title'].str.contains(symbol, case=False, na=False)] if not df_news.empty else pd.DataFrame()
        mean_sent = news["compound"].mean() if not news.empty else (df_news["compound"].mean() if not df_news.empty else 0)
        weight_info = weights.loc[symbol].to_dict() if (not weights.empty and symbol in weights.index) else {}

        line = (
            f"Symbol: {symbol}\n"
            f"Price trend: {price_trend}, Last daily return: {last_return}\n"
            f"Mean sentiment score: {mean_sent:.2f}\n"
            f"Portfolio weights: {weight_info}\n"
        )
        advice_lines.append(line)

    summary = "\n".join(advice_lines)
    prompt = (
        f"You are a crypto investment advisor. Based on the following multi-asset analysis including price trend, sentiment, and portfolio allocation from {start_date} to {end_date}, "
        f"please provide a concise market analysis and investment advice for a user with medium risk preference:\n\n{summary}\n"
        f"Advice format: 1) Market overview 2) Key risks/opportunities 3) Investment suggestions."
    )
    return prompt

# Session State初始化
if "symbols" not in st.session_state:
    st.session_state.symbols = []
if "start_date" not in st.session_state:
    st.session_state.start_date = None
if "end_date" not in st.session_state:
    st.session_state.end_date = None
if "price_data" not in st.session_state:
    st.session_state.price_data = {}
if "df_news" not in st.session_state:
    st.session_state.df_news = pd.DataFrame()
if "weights" not in st.session_state:
    st.session_state.weights = pd.DataFrame()
if "analysis_finished" not in st.session_state:
    st.session_state.analysis_finished = False
if "ai_advice" not in st.session_state:
    st.session_state.ai_advice = None

# ------------- 输入表单 -------------
with st.form("input_form"):
    symbol_input = st.text_input("Enter crypto symbols (comma separated, e.g. BTC,ETH,SOL):", value="BTC,ETH")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start date", value=datetime.date.today() - datetime.timedelta(days=30))
    with col2:
        end_date = st.date_input("End date", value=datetime.date.today())
    submitted = st.form_submit_button("Start Analysis")

# ------------- 主分析流程 -------------
if submitted:
    raw_symbols = [sym.strip().upper() for sym in symbol_input.split(",") if sym.strip()]
    symbols = [sym for sym in raw_symbols if re.match(r"^[A-Z0-9]{2,10}$", sym)]
    if not symbols:
        st.error("Invalid symbol format! Use uppercase, e.g. BTC,ETH,SOL")
        st.stop()
    if end_date < start_date:
        st.error("Invalid date range!")
        st.stop()

    st.info(f"Start pipeline for: {', '.join(symbols)}. Please wait while the analysis runs...")

    try:
        st.session_state.symbols = symbols
        st.session_state.start_date = start_date
        st.session_state.end_date = end_date

        with st.spinner("Fetching and cleaning price data..."):
            download_crypto_prices(symbols)
            for symbol in symbols:
                process_and_save_single_coin(symbol)

        with st.spinner("Fetching and analyzing news..."):
            download_crypto_news(str(start_date), str(end_date), api_key=None)
            filter_news_by_symbols(symbols, news_file=str(make_news_dir() / "news_data.csv"))
            run_sentiment_pipeline()

        price_data = {}
        for symbol in symbols:
            price_csv = f"crypto_data/{symbol.lower()}_clean_data.csv"
            if not os.path.exists(price_csv):
                continue
            df_price = pd.read_csv(price_csv, parse_dates=["date"])
            price_data[symbol] = df_price
        st.session_state.price_data = price_data

        news_csv = Path(make_news_dir()) / "feature_news_text.csv"
        if news_csv.exists():
            df_news = pd.read_csv(news_csv, parse_dates=["published_on"])
            st.session_state.df_news = df_news
        else:
            st.session_state.df_news = pd.DataFrame()

        rets_list = []
        for symbol in symbols:
            rets_csv = f"crypto_data/{symbol.lower()}_clean_data.csv"
            if not os.path.exists(rets_csv):
                continue
            df_r = pd.read_csv(rets_csv, parse_dates=["date"])
            rets_list.append(df_r.set_index("date")["daily_return"].rename(symbol))
        if rets_list:
            df_rets = pd.concat(rets_list, axis=1).dropna()
            weights = optimisation(df_rets)
            st.session_state.weights = weights
        else:
            st.session_state.weights = pd.DataFrame()

        st.session_state.analysis_finished = True
        st.session_state.ai_advice = None
        st.success("Full pipeline finished! You can now view all results and get AI advice below.")

    except Exception as e:
        st.error(f"Pipeline failed: {e}")
        st.session_state.analysis_finished = False

# --------- 结果展示区 -----------
symbols = st.session_state.symbols
if st.session_state.analysis_finished and symbols:
    st.header("📈 Price & Return Distribution")
    price_data = st.session_state.price_data
    for symbol in symbols:
        if symbol not in price_data:
            continue
        df_price = price_data[symbol]
        st.subheader(f"{symbol} Price")
        st.line_chart(df_price.set_index("date")["close"])
        fig, ax = plt.subplots()
        df_price["daily_return"].hist(ax=ax, bins=40, alpha=0.6)
        ax.set_title(f"{symbol} Daily Return Distribution")
        st.pyplot(fig)

    st.header("📰 News Sentiment Analysis")
    df_news = st.session_state.df_news
    if not df_news.empty:
        st.write("Sample of news sentiment analysis (last 10 rows):")
        st.dataframe(df_news[["published_on", "title", "compound", "sentiment_label"]].tail(10))
        st.write("**Sentiment score mean (all news):**", round(df_news["compound"].mean(), 3))
        fig, ax = plt.subplots()
        df_news["compound"].hist(ax=ax, bins=30, alpha=0.7)
        ax.set_title("All News Sentiment Score Distribution")
        st.pyplot(fig)
    else:
        st.warning("No news sentiment file found!")

    st.header("📊 Signal and Backtest Study")
    fig_dir = make_fig_dir()
    for symbol in symbols:
        try:
            sentiment_signal_study_from_csv(symbol=symbol, fig_dir=fig_dir)
            signal_study(symbol=symbol)
            plot_path = fig_dir / f"signal_study_{symbol}.png"
            if plot_path.exists():
                st.image(str(plot_path), caption=f"{symbol} signal analysis")
        except Exception as ex:
            st.warning(f"{symbol}: Signal/backtest failed: {ex}")

    st.header("📈 Portfolio Optimization Weights (Multi-Asset)")
    weights = st.session_state.weights
    if not weights.empty:
        st.write("Optimal weights for each method:")
        st.dataframe(weights)
        save_portfolio_weights_plot(weights, filename="weights_dashboard.png")
        plot_path = "crypto_plots/weights_dashboard.png"
        if os.path.exists(plot_path):
            st.image(plot_path, caption="Portfolio weights")
    else:
        st.warning("No return data for optimization.")

    st.header("🤖 AI Investment Advice (Google Gemini)")
    if st.button("Generate AI Investment Advice"):
        with st.spinner("AI is analyzing the latest results..."):
            try:
                ai_prompt = generate_ai_advice(
                    symbols, st.session_state.start_date, st.session_state.end_date,
                    st.session_state.price_data, st.session_state.df_news, st.session_state.weights
                )
                model = genai.GenerativeModel("gemini-1.5-pro")
                response = model.generate_content(
                    ai_prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.7,
                        max_output_tokens=512,
                    )
                )
                ai_advice = response.text
            except Exception as e:
                ai_advice = f"Gemini API 调用失败: {e}"
            st.session_state.ai_advice = ai_advice

    if st.session_state.ai_advice:
        st.subheader("AI Advice")
        st.markdown(
            f"<div style='background:#f6f6f6;padding:1em;border-radius:10px'>{st.session_state.ai_advice}</div>",
            unsafe_allow_html=True
        )
else:
    st.info("input coins first")