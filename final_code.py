import os

import time
import random

import numpy as np
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
import re
from typing import List, Optional

from numpy import rec
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
from datetime import datetime, timezone, timedelta

from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

from scipy.optimize import minimize


nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

BASE_URL = "https://min-api.cryptocompare.com"

# station 1
CURRENCY = "USD"

# Create folder to save data
def make_data_dir(folder="crypto_data"):
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    return path

# Create folder to save plot
def make_plot_dir(folder="crypto_plots"):
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    return path

# Create folder to save txt news
def make_news_dir(folder="news"):
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    return path

def make_fig_dir():
    path = Path("news/figures")
    path.mkdir(parents=True, exist_ok=True)
    return path

def make_news_clean_dir():
    path = Path("news/clean")
    path.mkdir(parents=True, exist_ok=True)
    return path

# --------------------------------------------------
# Remove stable coin
# --------------------------------------------------
def is_stablecoin_by_volatility(symbol: str, limit: int = 90, currency: str = "USD", threshold: float = 0.005) -> bool:
    """
    Identify if a coin is likely a stablecoin based on its price volatility.
    """
    try:
        url = f"{BASE_URL}/data/v2/histoday?fsym={symbol}&tsym={currency}&limit={limit}"
        resp = requests.get(url)
        data = resp.json().get("Data", {}).get("Data", [])
        if not data or len(data) < 30:
            return True

        df = pd.DataFrame(data)
        df["return"] = df["close"].pct_change()
        df = df[np.isfinite(df["return"])]
        df = df.dropna(subset=["return"])
        volatility = df["return"].std()
        return volatility < threshold
    except:
        return True

# --------------------------------------------------
# Get top coin
# --------------------------------------------------
def get_top_coins(currency="USD") -> List[str]:
    """
    Get top 100 coins and exclude stablecoins using volatility filter.
    """
    url = f"{BASE_URL}/data/top/mktcapfull?limit=100&tsym={currency}"
    try:
        resp = requests.get(url)
        data = resp.json().get("Data", [])
        all_symbols = [item["CoinInfo"]["Name"] for item in data if "CoinInfo" in item]
        filtered = [sym for sym in all_symbols if not is_stablecoin_by_volatility(sym)]
        return filtered
    except:
        return ["BTC", "ETH", "SOL", "DOGE", "AVAX", "LINK"]

# ----------------------------------------------------------------------------
# Download OHLCV data for each coin
# ----------------------------------------------------------------------------
def download_crypto_prices(coins, currency=CURRENCY, limit=2000, out_dir="crypto_data", plot_dir="crypto_plots"):
    # Create output directories for price CSVs and plots
    out_path = make_data_dir(out_dir)
    plot_path = make_plot_dir(plot_dir)

    # Loop through each cryptocurrency
    for coin in coins:
        print(f"Downloading {coin}/{currency} ...")

        # Construct the API URL for daily historical price data
        url = f"{BASE_URL}/data/v2/histoday?fsym={coin}&tsym={currency}&limit={limit}"
        resp = requests.get(url)
        data = resp.json()["Data"]["Data"]

        # Convert response into a DataFrame
        df = pd.DataFrame(data)
        df["date"] = pd.to_datetime(df["time"], unit="s")

        # Rename and select relevant columns
        df = df.rename(columns={
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volumefrom": "volume_coin",
            "volumeto": "volume_currency"
        })
        df = df[["date", "open", "high", "low", "close", "volume_coin", "volume_currency"]].copy()
        df.dropna(inplace=True)
        df["symbol"] = coin

        # Skip if data is insufficient (less than 60 days)
        if df.shape[0] < 60:
            print(f"[SKIP] Not enough data for {coin}, skipping.")
            continue

        # Calculate daily return and remove outliers
        df = compute_daily_return(df)
        df = remove_outliers(df, "daily_return")

        # Compute monthly returns
        df_monthly = compute_monthly_return(df)

        # Skip if all monthly returns are missing
        if df_monthly["monthly_return"].dropna().empty:
            print(f"[SKIP] No valid monthly returns for {coin}, skipping.")
            continue

        # Merge monthly return back to daily data using 'month' key
        df["month"] = df["date"].dt.to_period("M")
        df_monthly["month"] = df_monthly["date"].dt.to_period("M")
        df = pd.merge(df, df_monthly[["month", "symbol", "monthly_return"]], on=["month", "symbol"], how="left")
        df.drop(columns=["month"], inplace=True)

        # Save cleaned and merged data as CSV
        df.to_csv(out_path / f"{coin}_price.csv", index=False)

        # Generate and save return plots
        save_return_plot(df, coin, plot_path)

        # Sleep randomly to avoid rate limits
        time.sleep(random.uniform(0.5, 1.0))

def clean_prices(df):
    """
    Clean the price data:
    - Remove rows where 'close' price is zero, negative or missing.
    """
    df = df[df['close'] > 0]
    df = df.dropna(subset=['close'])
    return df

# ----------------------------------------------------------------------------
# Compute daily returns
# ----------------------------------------------------------------------------
def compute_daily_return(df: pd.DataFrame) -> pd.DataFrame:
    df['daily_return'] = df['close'].pct_change()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[(df['daily_return'] > -1) & (df['daily_return'] < 1)]
    df = df.dropna(subset=['daily_return'])
    return df

def process_and_save_single_coin(symbol):
    """
    Complete ETL for a single coin: read, clean, calculate returns, and save.
    """
    input_path = f'crypto_data/{symbol.lower()}_price.csv'
    output_path = f'crypto_data/{symbol.lower()}_clean_data.csv'

    df = pd.read_csv(input_path)
    df = clean_prices(df)
    df = compute_daily_return(df)
    df.to_csv(output_path, index=False)
    print(f"Saved cleaned data for {symbol} to {output_path}")

def batch_process_all_coins(coin_list):
    """
    Batch process all selected coins.
    """
    for coin in coin_list:
        process_and_save_single_coin(coin)

# ----------------------------------------------------------------------------
# Compute monthly returns
# ----------------------------------------------------------------------------
def compute_monthly_return(df: pd.DataFrame) -> pd.DataFrame:
    df_monthly = df.set_index("date").resample("ME").agg({"close": "last", "symbol": "first"})
    df_monthly["monthly_return"] = df_monthly["close"].pct_change()
    df_monthly.reset_index(inplace=True)
    return df_monthly[["date", "symbol", "monthly_return"]]

# ----------------------------------------------------------------------------
# Remove outliers based on z-score threshold
# ----------------------------------------------------------------------------
def remove_outliers(df: pd.DataFrame, column: str, z_thresh: float = 3.0) -> pd.DataFrame:
    # Check if the specified column exists
    if column not in df.columns:
        return df

    # Remove rows with non-finite values (NaN, inf, -inf)
    df = df[np.isfinite(df[column])]

    # If too few data points remain, skip outlier removal
    if df[column].shape[0] < 5:
        return df

    # Compute mean and standard deviation
    mean = df[column].mean()
    std = df[column].std()

    # Avoid division by zero or NaN std deviation
    if std == 0 or pd.isna(std):
        return df

    # Calculate Z-score for each value in the column
    z_score = (df[column] - mean) / std

    # Keep rows where Z-score is within threshold or value is NaN (safeguard)
    return df[(z_score.abs() < z_thresh) | (z_score.isna())]

# ----------------------------------------------------------------------------
# Plot and save return charts (separate figures)
# ----------------------------------------------------------------------------
def save_return_plot(df: pd.DataFrame, symbol: str, plot_dir: Path):
    # Skip plotting if both return series are empty
    if df["daily_return"].dropna().empty and df["monthly_return"].dropna().empty:
        print(f"[SKIP] No valid return data for {symbol}, skipping plot.")
        return

    # --- Plot Daily Returns ---
    if not df['daily_return'].dropna().empty:
        plt.figure(figsize=(10, 4))  # Set figure size
        plt.plot(df['date'], df['daily_return'], label='Daily Return')
        plt.title(f"{symbol} Daily Returns")  # Set plot title
        plt.ylabel("Daily Return")            # Y-axis label
        plt.xlabel("Date")                    # X-axis label
        plt.tight_layout()                    # Optimize spacing
        plt.savefig(plot_dir / f"{symbol}_daily_returns.png")  # Save figure
        plt.close()                           # Close the plot

    # --- Plot Monthly Returns ---
    if not df['monthly_return'].dropna().empty:
        plt.figure(figsize=(10, 4))
        plt.plot(df['date'], df['monthly_return'], color='orange', label='Monthly Return')
        plt.title(f"{symbol} Monthly Returns")
        plt.ylabel("Monthly Return")
        plt.xlabel("Date")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{symbol}_monthly_returns.png")
        plt.close()

    # Log confirmation
    print(f"Saved return plots to {plot_dir}")

# -------------------------------------------------------------------
# Clean and normalize news text
# -------------------------------------------------------------------
def clean_text(text: str) -> str:
    # Convert text to lowercase
    text = text.lower()

    # Remove HTML tags (e.g., <div>, <br>)
    text = re.sub(r"<[^>]+>", "", text)

    # Remove special characters and punctuation, keep only alphanumerics and spaces
    text = re.sub(r"[^a-z0-9\s]", "", text)

    # Normalize whitespace (e.g., remove multiple spaces)
    text = re.sub(r"\s+", " ", text).strip()

    return text
# -------------------------------------------------------------------
# Download and clean news
# -------------------------------------------------------------------
# -------------------------------------------------------------------
# 分页按区间拉取新闻列表（每小时一批，limit=500）
# -------------------------------------------------------------------

def fetch_news_range(start_dt: datetime, end_dt:   datetime, api_key:  str | None = None) -> pd.DataFrame:
    """
    倒序分页拉取 [start_dt, end_dt] 区间内的所有新闻（UTC 时区）。

    参数:
      start_dt, end_dt: 带 UTC 时区的 datetime，否则会报“offset-naive vs offset-aware”错误。
      api_key: Coindesk API Key，如果没有可传 None

    返回:
      DataFrame，包含所有原始字段；如果区间内没有新闻，返回空 DataFrame。
    """
    url     = "https://data-api.coindesk.com/news/v1/article/list"
    headers = {"authorization": f"Apikey {api_key}"} if api_key else {}
    pages: list[pd.DataFrame] = []

    # 确保都是带 UTC 的 datetime
    if start_dt.tzinfo is None or end_dt.tzinfo is None:
        raise ValueError("start_dt/end_dt 必须带 tzinfo=timezone.utc")

    cursor = end_dt
    while True:
        ts = int(cursor.timestamp())
        print(f"Fetching: {url}?lang=EN&to_ts={ts}&limit=100")
        r = requests.get(f"{url}?lang=EN&to_ts={ts}&limit=100", headers=headers, timeout=10)
        if not r.ok:
            print("⚠️ HTTP 请求失败：", r.status_code)
            break

        batch = pd.DataFrame(r.json().get("Data", []))
        if batch.empty:
            break

        # 把原始时间戳转成 datetime
        batch["date"] = pd.to_datetime(batch["PUBLISHED_ON"], unit="s", utc=True)
        pages.append(batch)

        # 计算最早一条文章的时间，往前挪 1 秒
        earliest = batch["date"].min()
        if earliest <= start_dt:
            break  # 再往前也只会拿到 start_dt 之前的数据，没必要继续
        cursor = earliest - timedelta(seconds=1)

    # 合并所有页，再统一截取我们关心的区间
    df_all = pd.concat(pages, ignore_index=True)
    # 最后做一次过滤，保留 [start_dt, end_dt] 内的记录
    mask = (df_all["date"] >= start_dt) & (df_all["date"] <= end_dt)
    return df_all.loc[mask].reset_index(drop=True)

def save_raw_data(df_raw:   pd.DataFrame, base_dir: Path = None) -> Path:
    """
    将 fetch_news_range 返回的原始新闻 DataFrame 保存到 news/news_data/raw_data.csv。
    如果 news/news_data 不存在，会自动创建目录。
    """
    # 如果没有传入 base_dir，就用 make_news_dir() 创建的 news 目录
    if base_dir is None:
        base_dir = make_news_dir()
    # 在 news 目录下创建 news_data 子目录
    raw_data_dir = base_dir
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    # 写入 raw_data.csv
    out_file = raw_data_dir / "raw_data.csv"
    df_raw.to_csv(out_file, index=False)
    print(f"✅ Raw news data saved to: {out_file}")
    return out_file

# -------------------------------------------------------------------
# 按时间区间下载 + 筛选指定币种 + 增量写 CSV + 同步写 TXT
# -------------------------------------------------------------------
def download_crypto_news(start_date, end_date, out_file="news/news_data.csv", api_key: Optional[str] = None):
    """
    Download and filter news articles by time from Coindesk News API.
    """
    # 1) 确保输出目录存在
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 2) 解析输入日期，并加上 UTC 时区
    sd = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    ed = datetime.fromisoformat(end_date)  .replace(tzinfo=timezone.utc)

    # 3) 调用已有的 fetch_news_range 拉取原始批次数据
    df_raw = fetch_news_range(start_dt=sd, end_dt=ed, api_key=api_key)
    if df_raw.empty:
        print("⚠️ No news fetched in this interval.")
        return

    # 4) 只保留核心字段，并统一列名
    df = (
        df_raw.loc[:, ["ID", "PUBLISHED_ON", "TITLE", "URL", "BODY", "KEYWORDS", "SENTIMENT"]]
        .assign(published_on=lambda d: pd.to_datetime(d["PUBLISHED_ON"], unit="s", utc=True))
        .drop(columns=["PUBLISHED_ON"])
        .rename(columns={
            "ID":       "id",
            "TITLE":    "title",
            "URL":      "url",
            "BODY":     "body",
            "KEYWORDS": "keywords",
            "SENTIMENT": "sentiment"
        })
    )

    # 5) 全量去重 + 按 published_on 排序
    df = (
        df.drop_duplicates(subset="id", keep="first")
          .sort_values("published_on")
          .reset_index(drop=True)
    )

    # 6) 覆盖写回 CSV
    df.to_csv(out_path, index=False)
    print(f"✅ Fetched {len(df)} articles, saved to {out_path}")

    # 7) 为每篇文章生成 TXT 文件
    clean_dir = out_path.parent / "news_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    for rec in df.itertuples(index=False):
        txt_path = clean_dir / f"article_{rec.id}.txt"
        with open(txt_path, "w", encoding="utf-8") as fw:
            fw.write(f"{rec.title}\n\n{rec.body}")
    print(f"✅ Generated {len(df)} text files under {clean_dir}/")

    # 8) 再次读取确认总条数
    df_all = pd.read_csv(out_path, dtype={"id": str})
    print(f">>> {out_path.name} now contains {len(df_all)} total news articles.")


CRYPTO_MAP = {
        'btc': 'bitcoin',
        'eth': 'ethereum',
        'sol': 'solana',
        'ada': 'cardano',
        'xrp': 'ripple',
        # 可继续扩充
    }

def filter_news_by_symbols(symbols: list[str], news_file: str = "news/news_data.csv") -> None:
    """
    按币种列表筛选 news_data.csv 中的新闻，仅保留提到这些币种的文章。

    symbols   : 币种符号列表，如 ["BTC","ETH"]
    news_file : 要筛选的 CSV 文件路径（会被覆盖）
    """
    path = Path(news_file)
    if not path.exists():
        print(f"⚠️ 文件不存在：{news_file}")
        return

    # 1) 读取 CSV
    df = pd.read_csv(path, dtype=str, parse_dates=["published_on"])

    # 2) 构建正则：符号 + 全称
    patterns = []
    for sym in symbols:
        patterns.append(rf"\b{sym}\b")
        low = sym.lower()
        if low in CRYPTO_MAP:
            patterns.append(rf"\b{CRYPTO_MAP[low]}\b")
    regex = re.compile("|".join(patterns), flags=re.IGNORECASE)

    # 3) 按标题或正文匹配
    mask = (
            df["title"].fillna("").str.contains(regex) |
            df["body"].fillna("").str.contains(regex)
    )
    df_filtered = df[mask].copy()

    # 4) 覆盖写回
    df_filtered.to_csv(path, index=False)
    print(f"✅ 筛选完成：共保留 {len(df_filtered)} 条提到 {symbols} 的新闻，已更新 {news_file}")

# -------------------------------------------------------------------
# Normalize news
# -------------------------------------------------------------------
def normalize_text(text: str) -> list:
    # 避免 float NaN、None 等无 .lower()
    if not isinstance(text, str):
        text = ""

    # 小写分词
    tokens = word_tokenize(text.lower())
    # 术语映射
    tokens = [CRYPTO_MAP.get(tok, tok) for tok in tokens]
    # 去停用词和非字母
    sw = set(stopwords.words('english'))
    tokens = [tok for tok in tokens if tok.isalpha() and tok not in sw]
    return tokens

# -------------------------------------------------------------------
# News features
# -------------------------------------------------------------------
def extract_text_features(df: pd.DataFrame) -> pd.DataFrame:
    df_feat = df.copy()
    # 基础特征
    df_feat['word_count'] = df_feat['body'].str.split().str.len()
    df_feat['char_count'] = df_feat['body'].str.len()
    df_feat['title_len'] = df_feat['title'].str.len()
    # 词汇标准化特征
    df_feat['tokens'] = df_feat['body'].apply(normalize_text)
    df_feat['token_count'] = df_feat['tokens'].str.len()
    df_feat['avg_token_len'] = df_feat['tokens'].apply(lambda toks: np.mean([len(t) for t in toks]) if toks else 0)
    # 日度新闻量
    df_feat['publish_date'] = pd.to_datetime(df_feat['published_on']).dt.date
    daily_count = df_feat.groupby('publish_date').size().rename('news_count_day')
    df_feat = df_feat.merge(daily_count, on='publish_date')
    # 币种维度新闻量（按正文中币种术语匹配）
    for sym in CRYPTO_MAP.values():
        flag = f'has_{sym}'
        df_feat[flag] = df_feat['body'].str.contains(rf'\b{sym}\b', case=False, regex=True).fillna(False).astype(int)
        daily_vol = df_feat.groupby('publish_date')[flag].sum().rename(f'news_vol_{sym}')
        df_feat = df_feat.merge(daily_vol, on='publish_date')
    return df_feat

# -------------------------------------------------------------------
# Sentiment analysis and sub-functions
# -------------------------------------------------------------------
# 1. 情感打分与标签
def sentiment_scoring(df, body_col="body", threshold=0.05):
    analyzer = SentimentIntensityAnalyzer()
    df["compound"] = df[body_col].apply(lambda txt: analyzer.polarity_scores(str(txt))["compound"])
    df["sentiment_label"] = df["compound"].apply(lambda x: "positive" if x > threshold else "negative")
    return df

# 2. 情感分数随时间散点图
def plot_sentiment_scatter(df, output_dir):
    plt.figure(figsize=(10, 5))
    plt.scatter(df['published_on'], df['compound'], c=df['compound'], cmap='coolwarm', edgecolor='k')
    plt.title('Sentiment Compound Scores Over Time')
    plt.xlabel('Published On')
    plt.ylabel('Compound Sentiment')
    plt.xticks(rotation=45)
    plt.tight_layout()
    out = Path(output_dir) / 'news_sentiment_scatter.png'
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved sentiment scatter plot: {out}")

# 3. 标签分布图
def plot_label_distribution(df, output_dir):
    counts = df['sentiment_label'].value_counts()
    plt.figure(figsize=(6,4))
    counts.plot(kind='bar', color=['#56C596','#F67280'])  # 柔和绿/红
    plt.title('Sentiment Label Distribution')
    plt.xlabel('Sentiment Label')
    plt.ylabel('Count')
    plt.tight_layout()
    out = Path(output_dir) / 'sentiment_label_distribution.png'
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved label distribution plot: {out}")

# 4. 词云生成
def plot_wordcloud(df, label, output_dir, colormap='Greens'):
    tokens_series = df[df['sentiment_label'] == label]['tokens']
    all_tokens = [tok for lst in tokens_series for tok in lst]
    if not all_tokens:
        print(f"No {label} tokens to generate word cloud.")
        return
    text = ' '.join(all_tokens)
    wc = WordCloud(width=1000, height=400, background_color='white', colormap=colormap, contour_width=2, contour_color='gray').generate(text)
    plt.figure(figsize=(12,6))
    plt.title(f'Word Cloud: {label.title()}', fontsize=22, weight='bold')
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout()
    out = Path(output_dir) / f'wordcloud_{label}.png'
    plt.savefig(out, dpi=160)
    plt.close()
    print(f"Saved {label} word cloud: {out}")

# 5. 混淆矩阵热力图生成
def add_confusion_metrics(df, output_dir, label_col='sentiment_label'):
    """
    Calculate and visualize confusion matrix and classification report
    """
    # If no 'Positive' column, create one using threshold (for demonstration)
    if 'Positive' not in df.columns:
        # Positive = 1 if compound > 0.05, else 0 (align with your threshold)
        df['Positive'] = (df['compound'] > 0.05).astype(int)
    # Convert sentiment_label to 1/0 for comparison
    df['sentiment_binary'] = (df[label_col] == 'positive').astype(int)

    # Compute confusion matrix
    cm = confusion_matrix(df['Positive'], df['sentiment_binary'])
    print("Confusion Matrix:\n", cm)

    # Print classification report
    print("Classification Report:\n", classification_report(df['Positive'], df['sentiment_binary']))

    # Plot confusion matrix heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('Confusion Matrix Heatmap', fontsize=16)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confusion_matrix_heatmap.png", dpi=150)
    plt.close()
    print(f"Saved confusion matrix heatmap to {output_dir}/confusion_matrix_heatmap.png")

# 6. sentiment打分图生成
def plot_sentiment_score_distribution(df, output_dir):
    """
    Plot sentiment score distributions for positive and negative samples
    """
    plt.figure(figsize=(10,6))
    plt.hist(df[df['sentiment_label']=='positive']['compound'], bins=25, alpha=0.7, color='#56C596', label='Positive', density=True, edgecolor='white')
    plt.hist(df[df['sentiment_label']=='negative']['compound'], bins=25, alpha=0.7, color='#F67280', label='Negative', density=True, edgecolor='white')
    plt.legend()
    plt.title('Distribution of Sentiment Scores')
    plt.xlabel('Sentiment Score')
    plt.ylabel('Density')
    plt.tight_layout()
    out = Path(output_dir) / 'sentiment_score_distribution.png'
    plt.savefig(out, dpi=160)
    plt.close()
    print(f"Saved sentiment score distribution: {out}")

# 7. pipeline 主入口
def run_sentiment_pipeline():
    df = pd.read_csv(Path(make_news_dir()) / "news_data.csv")
    df.dropna(subset=["published_on", "body"], inplace=True)
    df["published_on"] = pd.to_datetime(df["published_on"], errors="coerce")

    # 情感打分 & 标签
    df = sentiment_scoring(df)
    # 文本特征（如已实现的 extract_text_features）
    df_features = extract_text_features(df)
    df_features["sentiment_label"] = df["sentiment_label"].values
    df_features["compound"] = df["compound"].values
    feat_csv = make_news_dir() / 'feature_news_text.csv'
    df_features.to_csv(feat_csv, index=False)

    # 可视化
    output_dir = make_fig_dir()
    plot_sentiment_scatter(df_features, output_dir)
    plot_label_distribution(df_features, output_dir)
    plot_wordcloud(df_features, 'positive', output_dir, colormap='YlGn')
    plot_wordcloud(df_features, 'negative', output_dir, colormap='Reds')
    add_confusion_metrics(df_features, output_dir, label_col='sentiment_label')
    plot_sentiment_score_distribution(df_features, output_dir)



# -------------------------------------------------------------------
# Customer journey - customer input coin list
# -------------------------------------------------------------------
def load_data(coins):
    """
    Load close price data for all selected coins from local CSV files.
    Returns a DataFrame where columns are coin symbols and index is date.
    """
    prices = []
    for i in coins:
        path = os.path.join('crypto_data', f'{i.lower()}_clean_data.csv')
        df = pd.read_csv(path)
        ret = df[['date', 'daily_return']].copy()
        ret = ret.set_index('date')
        ret.columns = [i]
        prices.append(ret)
    res = pd.concat(prices, axis=1)
    return res

def plot_rets_dist(df):
    """
    Visualize return distribution of all selected assets.
    """
    df.plot(kind='hist', bins=70, density=True, alpha=0.5)
    plt.title("Daily Returns Distribution (Cleaned)")
    plt.xlabel("Return")
    plt.ylabel("Density")
    plt.legend(df.columns)
    plt.show()

def optimisation(df):
    """
    Portfolio optimization for multiple assets:
    - Markowitz mean-variance optimization (MVO)
    - Maximum Sharpe Ratio (MSR)
    - Minimum Variance (MV)
    Returns the optimal weights for each method.
    """
    # Calculate annualized mean returns and covariance matrix
    mu_annual = df.mean() * 365
    cov_annual = df.cov() * 365

    # Define objective functions for each optimization method
    def objective_mvo(w, mu, cov, risk_aversion=10):
        return -(w @ mu - risk_aversion / 2 * w.T @ cov @ w)

    def objective_msr(w, mu, cov):
        # Negative Sharpe ratio (for minimization)
        return -(w @ mu) / np.sqrt(w @ cov @ w)

    def objective_mv(w, cov):
        return w.T @ cov @ w

    # Constraints and bounds: weights sum to 1, each between 0 and 1
    # 没有杠杆，不许做空某个资产
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    bounds = [(0, 1)] * len(df.columns)
    initial = np.ones(len(df.columns)) / len(df.columns)

    # Solve each optimization problem
    result_mvo = minimize(objective_mvo, initial, args=(mu_annual, cov_annual), bounds=bounds, constraints=constraints)
    result_msr = minimize(objective_msr, initial, args=(mu_annual, cov_annual), bounds=bounds, constraints=constraints)
    result_mv = minimize(objective_mv, initial, args=(cov_annual,), bounds=bounds, constraints=constraints)

    # Collect results as DataFrame
    weights = pd.DataFrame({
        'MVO': result_mvo.x,
        'MSR': result_msr.x,
        'MV': result_mv.x
    }, index=df.columns)

    print("\nOptimized Portfolio Weights (rounded to 2 decimals):")
    print(weights.round(2))

    return weights.round(2)

def save_portfolio_weights_plot(weights, out_dir="crypto_plots", filename="portfolio_weights.png"):
    """
    Plot and save the optimized portfolio weights as bar charts for each method.
    :param weights: DataFrame, index=asset names, columns=method names (e.g., 'MVO','MSR','MV')
    :param out_dir: Directory to save the plot
    :param filename: Output file name (png)
    """
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, filename)

    fig, axes = plt.subplots(1, len(weights.columns), figsize=(5*len(weights.columns), 5))
    if len(weights.columns) == 1:
        axes = [axes]
    for i, method in enumerate(weights.columns):
        axes[i].bar(weights.index, weights[method].values)
        axes[i].set_title(f'Weight allocation: {method}')
        axes[i].set_ylabel('Weight')
        axes[i].set_ylim(0, 1)
        axes[i].set_xticklabels(weights.index, rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Portfolio weights plot saved to {save_path}")

# -------------------------------------------------------------------
# Start analysis from the cleaned data
# -------------------------------------------------------------------
# signal vs the next day price
def sentiment_signal_study_from_csv(symbol: str,
                                    price_dir: Path = Path("crypto_data"),
                                    news_csv: Path = Path("news/feature_news_text.csv"),
                                    fig_dir: Path = None):
    """
    基于清洗后的 CSV 做信号研究：
      - symbol: 币种符号，如 "BTC"
      - price_dir: 存放 {symbol}_clean_data.csv 的目录
      - news_csv : 已下载并清洗好的新闻 CSV（需有 published_on, compound 列）
      - fig_dir  : 输出图表目录
    """
    # 准备图表目录
    if fig_dir is None:
        fig_dir = make_fig_dir()

    # 1. 读取清洗后价格数据（直接包含 daily_return 列）
    price_path = price_dir / f"{symbol}_clean_data.csv"
    df_price = pd.read_csv(price_path, parse_dates=["date"])
    if "daily_return" not in df_price.columns:
        raise ValueError(f"{price_path} missing daily_return column")

    # 2. 读取情感数据
    df_news = pd.read_csv(make_news_dir() / "feature_news_text.csv", parse_dates=["published_on"])
    if "compound" not in df_news.columns:
        raise ValueError(f"{news_csv} missing compound column")

    # 3. 聚合每日平均情感
    df_news["date"] = df_news["published_on"].dt.date
    df_sent = (
        df_news
        .groupby("date")["compound"]
        .mean()
        .rename("avg_sentiment")
        .reset_index()
    )

    # 4. 准备每日收益并合并
    df_price["date"] = df_price["date"].dt.date
    df_merge = pd.merge(
        df_price[["date", "daily_return"]],
        df_sent,
        on="date",
        how="inner"
    )

    # 5. 按 avg_sentiment 分三档
    df_merge["sent_group"] = pd.qcut(
        df_merge["avg_sentiment"],
        3,
        labels=["low", "mid", "high"]
    )

    # 6. 计算次日收益（直接 shift daily_return）
    df_merge["next_return"] = df_merge["daily_return"].shift(-1)

    # 7. 分组统计
    stats = df_merge.groupby("sent_group", observed=True)["next_return"].agg(["mean", "std", "count"])
    print(f"--- {symbol} Next day returns by sentiment group ---")
    print(stats)

    # 8. 绘制带误差棒的柱状图
    plt.figure(figsize=(7, 4))
    stats["mean"].plot(
        kind="bar",
        yerr=stats["std"],
        capsize=6,
        color=["#F67280", "#56C596", "#3498db"]
    )
    plt.title(f"{symbol} Next-Day Average Return vs. Sentiment Groups")
    plt.xlabel("Sentiment Groups (low, mid, high)")
    plt.ylabel("Next-Day Average Return")
    plt.grid(axis="y", linestyle=":")
    plt.tight_layout()

    out_path = fig_dir / f"signal_study_{symbol}.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved signal study chart to：{out_path}")


# Calculate the news volume shock 抓住新闻爆发量信号
def compute_news_volume_shock(df_feat: Path = Path("news/feature_news_with_shock.csv"), window: int = 7) -> pd.DataFrame:
    """
    对按日聚合后的新闻量序列计算“新闻量冲击”，并保留更多中间指标。

    参数:
      df_feat: 包含 publish_date (日期) 和 news_count_day (当日新闻条数) 的 DataFrame
      window:  滚动窗口大小（天数）

    返回:
      DataFrame，包含以下列：
        - publish_date:       日期
        - news_count_day:     当日新闻数量
        - prev_count:         昨日新闻数量
        - rolling_mean:       前 window 天的新闻量均值（含当日）
        - rolling_std:        前 window 天的新闻量标准差（含当日）
        - rolling_min:        前 window 天的新闻量最小值（含当日）
        - rolling_max:        前 window 天的新闻量最大值（含当日）
        - rolling_median:     前 window 天的新闻量中位数（含当日）
        - diff_mean:          news_count_day - rolling_mean
        - pct_diff_mean:      diff_mean / rolling_mean
        - news_vol_z:         z-score = diff_mean / rolling_std
    """
    # 1) 按天聚合，保证每天只有一条记录
    df_daily = (
        df_feat
        .groupby("publish_date", as_index=False)["news_count_day"]
        .first()
    )

    # 2) 按日期排序
    df_daily = df_daily.sort_values("publish_date").reset_index(drop=True)

    # 3) 前一天新闻量
    df_daily["prev_count"] = df_daily["news_count_day"].shift(1)

    # 4) 滚动统计
    roll = df_daily["news_count_day"].rolling(window=window, min_periods=1)
    df_daily["rolling_mean"] = roll.mean()
    df_daily["rolling_std"] = roll.std().fillna(0)
    df_daily["rolling_min"] = roll.min()
    df_daily["rolling_max"] = roll.max()
    df_daily["rolling_median"] = roll.median()

    # 5) 差值与比率
    df_daily["diff_mean"] = df_daily["news_count_day"] - df_daily["rolling_mean"]
    df_daily["pct_diff_mean"] = df_daily["diff_mean"] / df_daily["rolling_mean"].replace(0, np.nan)

    # 6) z-score 冲击
    df_daily["news_vol_z"] = df_daily["diff_mean"] / df_daily["rolling_std"].replace(0, np.nan)

    # 7) 返回所有指标
    return df_daily[[
        "publish_date",
        "news_count_day",
        "prev_count",
        "rolling_min",
        "rolling_max",
        "rolling_median",
        "rolling_mean",
        "rolling_std",
        "diff_mean",
        "pct_diff_mean",
        "news_vol_z"
    ]].round(2)

# 准备信号对齐表：价格回报 + 平均舆情 + 新闻量冲击
def prepare_signal_df(symbol: str,
                      price_dir: Path = Path("crypto_data"),
                      news_sent_csv: Path = Path("news/feature_news_text.csv"),
                      news_shock_csv: Path = Path("news/feature_news_with_shock.csv")
                      ) -> pd.DataFrame:
    """
    构建一张包含
      - 日收益 daily_return
      - 日均舆情 avg_sentiment
      - 新闻量冲击 news_vol_z
    的 DataFrame，并按日期对齐。
    """
    # 1) 读价格
    price_path = price_dir / f"{symbol.lower()}_clean_data.csv"
    df_price = pd.read_csv(price_path, parse_dates=["date"])
    df_price["date"] = df_price["date"].dt.date
    if "daily_return" not in df_price:
        raise ValueError("缺少 daily_return 列")

    # 2) 日均舆情
    df_news = pd.read_csv(news_sent_csv, parse_dates=["published_on"])
    df_news["date"] = df_news["published_on"].dt.date
    df_sent = (
        df_news
        .groupby("date")["compound"]
        .mean()
        .rename("avg_sentiment")
        .reset_index()
    )

    # 3) 直接读新闻爆发表
    df_shock = pd.read_csv(news_shock_csv, parse_dates=["publish_date"])
    df_shock = (
        df_shock
        .rename(columns={"publish_date": "date"})
        .assign(date=lambda d: d["date"].dt.date)
        [["date", "news_vol_z"]]
    )

    # 4) 合并
    df = (
        df_price[["date", "daily_return"]]
        .merge(df_sent, on="date", how="inner")
        .merge(df_shock, on="date", how="inner")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return df.dropna()

# 简单的“情绪 × 新闻量”分层信号研究
def signal_study(symbol: str,
                 lookback: int = 30):
    """
    对单个币种做 3 档舆情 × 2 档新闻量交叉分组，
    并绘制次日收益的误差棒柱状图。
    """
    # 1) 准备数据
    df = prepare_signal_df(symbol)
    df["next_return"] = df["daily_return"].shift(-1)

    # 2) 舆情三分组（low/mid/high）
    df["sent_group"] = pd.qcut(df["avg_sentiment"], q=3, labels=["low","mid","high"])
    # 3) 新闻量二分组（z>0 high / z≤0 low）
    df["vol_group"]  = np.where(df["news_vol_z"] > 0, "vol_high", "vol_low")

    # 4) 只保留能计算次日收益的行
    df = df.dropna(subset=["next_return"])

    # 5) 分组统计
    stats = (
        df.groupby(["sent_group","vol_group"])["next_return"]
          .agg(mean="mean", std="std", count="count")
    )
    print(f"--- {symbol} 信号研究（情绪×新闻量）统计 ---")
    print(stats)

    # 6) 绘图：误差棒柱状图
    fig, ax = plt.subplots(figsize=(8,5))
    # Pivot 成 wide form，便于 plot
    pt = stats["mean"].unstack()
    err = stats["std"].unstack()
    pt.plot.bar(yerr=err, capsize=5, ax=ax)
    ax.set_title(f"{symbol} Next-Day Return by Sentiment × News Shock")
    ax.set_xlabel("Sentiment Group")
    ax.set_ylabel("Next-Day Mean Return")
    ax.legend(title="News Volume")
    ax.grid(axis="y", linestyle=":")
    plt.tight_layout()
    out = make_fig_dir() / f"signal_study_{symbol}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"已保存信号研究图表到：{out}")


# -------------------------------------------------------------------
# Final investment advise based on 舆情和optimization
# -------------------------------------------------------------------
def regime_portfolio_weights(df_signals: pd.DataFrame,
                             df_rets:     pd.DataFrame):
    """
    基于历史的“情绪×新闻量”信号，将每种 regime 下的样本期收益率
    输入到 optimization 模型，得到三种算法（MVO、MSR、MV）下的最优权重。
    并根据今天的 regime，给出当日的权重建议。

    参数:
      df_signals: DataFrame，索引为日期，包含列 ['sent_group','vol_group']
      df_rets:    DataFrame，索引为日期，列为各币种的 daily_return

    返回:
      regimes_dict: dict< regime_name, DataFrame(weights) >
      today_regime: str，当日 regime 名称
      today_weights: DataFrame，三种算法下的当日权重
    """
    # 1) 按日期合并信号和收益率
    df = df_rets.join(
        df_signals[['sent_group','vol_group']],
        how='inner'
    ).copy()
    # 2) 构造 regime 字段
    df['regime'] = df['sent_group'].astype(str) + "_" + df['vol_group'].astype(str)

    regimes_dict = {}
    # 3) 按 regime 分组，跑优化
    for regime_name, grp in df.groupby('regime'):
        # grp 里已经包含了各币种收益和 regime 列，取出纯收益矩阵
        rets_sub = grp[df_rets.columns]
        weights  = optimisation(rets_sub)  # 调用你现有的 optimisation()
        regimes_dict[regime_name] = weights

    # 4) 识别“今天”是哪一种 regime
    today = df_signals.index.max() if isinstance(df_signals.index, pd.DatetimeIndex) else df_signals.index[-1]
    today_rg = df_signals.loc[today, 'sent_group'] + "_" + df_signals.loc[today, 'vol_group']
    today_w  = regimes_dict.get(today_rg)

    print(f">>> Today's regime is “{today_rg}”")
    print(">>> Recommendation for today (weights):")
    print(today_w)

    return regimes_dict, today_rg, today_w


def save_all_regime_weights(regimes_dict, out_dir="crypto_plots", filename="all_regime_weights.csv",
                            plot_each_regime=False):
    """
    汇总所有 regime 下每种资产的三类最优权重，并保存为 csv，且可批量画图。

    :param regimes_dict: dict, key=regime名, value=DataFrame(index=asset, columns=[MVO, MSR, MV])
    :param out_dir: 输出目录
    :param filename: 输出csv文件名
    :param plot_each_regime: 是否每个 regime 画图（用 save_portfolio_weights_plot）
    """
    import pandas as pd
    from pathlib import Path

    all_weights = []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for regime, w_df in regimes_dict.items():
        w_df_cp = w_df.copy()
        w_df_cp['regime'] = regime
        w_df_cp['asset'] = w_df_cp.index
        all_weights.append(w_df_cp)
        # 只针对单 regime 画图，避免大表被误画
        if plot_each_regime:
            save_portfolio_weights_plot(w_df_cp.drop(['regime', 'asset'], axis=1),
                                       out_dir=out_dir,
                                       filename=f"weights_{regime}.png")

    # 合并所有 regime，双重索引：regime + asset
    df_all_weights = pd.concat(all_weights, axis=0)
    df_all_weights = df_all_weights.set_index(['regime', 'asset'])
    csv_path = out_dir / filename
    df_all_weights.to_csv(csv_path)
    print(f"✔️ 已保存所有 regime 下的权重表：{csv_path}")
    return df_all_weights

# -------------------------------------------------------------------
# Entry point for full ETL process
# -------------------------------------------------------------------
def main():
    # ========== 参数设置 ==========
    coins      = ["BTC", "ETH", "SOL", "ADA", "LTC"]
    start_date = "2025-07-01"
    end_date   = "2025-08-07"

    print(">>> 【Main】Pipeline 开始\n")

    # ========== Station 1: 市场数据 ETL ==========
    print(">>> 【Station1】开始：下载 & 清洗市场数据")
    download_crypto_prices(coins)
    batch_process_all_coins(coins)
    print(">>> 【Station1】完成：市场数据处理结束\n")

    # ========== Station 2: 新闻 ETL & 文本特征 & 情感分析 ==========
    print(">>> 【Station2】开始：拉取新闻 & 文本特征提取 & 新闻量冲击")
    download_crypto_news(start_date, end_date, api_key=None)
    filter_news_by_symbols(symbols=coins,
                           news_file = make_news_dir() / "news_data.csv")
    print("    · 调用 run_sentiment_pipeline() 进行情感分析")
    run_sentiment_pipeline()
    df_raw  = pd.read_csv(make_news_dir()/"news_data.csv", parse_dates=["published_on"])
    df_shock = compute_news_volume_shock(df_raw, window=7)
    df_shock.to_csv(make_news_dir()/"feature_news_with_shock.csv", index=False)
    print(">>> 【Station2】完成：新闻 ETL 与特征工程结束\n")

    # ========== Station 3: 示例投资组合优化 (MVO / MSR / MV) ==========
    print(">>> 【Station3】开始：示例投资组合优化 (MVO, MSR, MV)")
    rets_list = []
    for sym in coins:
        df_r = pd.read_csv(f"crypto_data/{sym.lower()}_clean_data.csv", parse_dates=["date"])
        rets_list.append(df_r.set_index("date")["daily_return"].rename(sym))
    df_rets = pd.concat(rets_list, axis=1).dropna()
    weights = optimisation(df_rets)
    save_portfolio_weights_plot(weights, out_dir="crypto_plots", filename="portfolio_weights.png")
    print(">>> 【Station3】完成：示例投资组合优化结束\n")

    # ========== Extras: 信号回测 & 分析 ==========
    print(">>> 【Extras】开始：信号回测 & 分析")
    fig_dir = make_fig_dir()
    for sym in coins:
        print(f"    · 分析 {sym}：sentiment_signal_study_from_csv()")
        sentiment_signal_study_from_csv(symbol=sym,
                                       price_dir=Path("crypto_data"),
                                       news_csv=make_news_dir()/"feature_news_with_shock.csv",
                                       fig_dir=fig_dir)
        print(f"    · 分析 {sym}：signal_study()")
        signal_study(symbol=sym)
    print(">>> 【Extras】完成：信号回测 & 分析结束\n")

    # ========== Station 4: Regime-based 分层组合优化 ==========
    print(">>> 【Station4】开始：Regime-based 分层组合优化")
    signals = {}
    rets_list = []
    for sym in coins:
        df_sig = prepare_signal_df(sym)
        df_sig.set_index("date", inplace=True)
        signals[sym] = df_sig[["avg_sentiment","news_vol_z","daily_return"]]
        df_r = pd.read_csv(f"crypto_data/{sym.lower()}_clean_data.csv", parse_dates=["date"])
        rets_list.append(df_r.set_index("date")["daily_return"].rename(sym))
    df_rets   = pd.concat(rets_list, axis=1).dropna()
    df_signals = signals["BTC"][["avg_sentiment","news_vol_z"]].copy()
    df_signals["sent_group"] = pd.qcut(df_signals["avg_sentiment"], 3, labels=["low","mid","high"])
    df_signals["vol_group"]  = np.where(df_signals["news_vol_z"] > 0, "vol_high", "vol_low")
    regimes_dict, today_regime, today_weights = regime_portfolio_weights(df_signals, df_rets)
    for regime, w in regimes_dict.items():
        print(f"-- Regime {regime} 权重：\n{w.round(2)}\n")
    print(f"Today's regime: {today_regime}")
    save_portfolio_weights_plot(today_weights,
                                out_dir="crypto_plots",
                                filename=f"weights_today_{today_regime}.png")

    # 汇总所有 regime 下的权重表，保存 CSV 并（可选）批量画图
    df_all_weights = save_all_regime_weights(
        regimes_dict,
        out_dir="crypto_plots",
        filename="all_regime_weights.csv",
        plot_each_regime=True  # 或 False，如果你只想要表不要图
    )

    print(">>> 【Station4】完成：Regime-based 分层组合优化结束\n")

    print(">>> 【Main】Pipeline 全部完成！")



if __name__ == "__main__":
    main()

