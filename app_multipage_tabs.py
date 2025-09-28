# app_multipage_tabs.py
# Brand Sentiment Analysis with 10 top navigation tabs
# Built from your original app.py, rebuilt with st.tabs()

import streamlit as st
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re

st.set_page_config(layout="wide", page_title="Brand Sentiment Dashboard")

# -----------------------
# Helper: Load & prepare
# -----------------------
@st.cache_data
def load_data(path_train, path_bigtech):
    try:
        df1 = pd.read_csv(path_train)
    except Exception as e:
        st.warning(f"Couldn't load train CSV: {e}")
        df1 = pd.DataFrame(columns=['tweet','Brands','sentiment'])
    try:
        df2 = pd.read_csv(path_bigtech)
    except Exception as e:
        st.warning(f"Couldn't load bigtech CSV: {e}")
        df2 = pd.DataFrame(columns=['text','partition_1','polarity','created_at'])
    
    df2_standard = pd.DataFrame()
    if not df2.empty:
        df2_standard['tweet'] = df2.get('text', pd.Series(dtype=str))
        df2_standard['Brands'] = df2.get('partition_1', pd.Series(dtype=str))
        df2_standard['sentiment'] = df2.get('polarity', pd.Series(dtype=float))
        def polarity_to_sentiment(p):
            try:
                p = float(p)
            except:
                return 'Neutral'
            if p > 0: return 'Positive'
            elif p < 0: return 'Negative'
            else: return 'Neutral'
        df2_standard['sentiment'] = df2_standard['sentiment'].apply(polarity_to_sentiment)
        if 'created_at' in df2.columns:
            df2_standard['created_at'] = df2['created_at']
    
    df_combined = pd.concat([df1, df2_standard], ignore_index=True, sort=False)
    df_combined['tweet'] = df_combined['tweet'].fillna('').astype(str)
    df_combined['sentiment'] = df_combined['sentiment'].fillna('Neutral')
    return df_combined

def clean_text(text):
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r"@\w+", '', text)
    text = re.sub(r"#", '', text)
    return text.strip()

def map_brands_extended(brand, tweet):
    brand_lower = str(brand).lower() if pd.notna(brand) else ''
    tweet_lower = str(tweet).lower()
    if 'apple' in brand_lower or 'ipad' in tweet_lower or 'iphone' in tweet_lower:
        return 'Apple'
    elif 'google' in brand_lower or 'android' in tweet_lower:
        return 'Google'
    elif 'microsoft' in brand_lower:
        return 'Microsoft'
    elif 'amazon' in brand_lower:
        return 'Amazon'
    elif 'netflix' in brand_lower:
        return 'Netflix'
    elif 'tesla' in brand_lower:
        return 'Tesla'
    elif 'coca' in brand_lower:
        return 'CocaCola'
    elif 'pepsi' in brand_lower:
        return 'Pepsi'
    else:
        return 'Other'

# -----------------------
# Paths (update as needed)
# -----------------------
TRAIN_CSV = r"C:\Users\kouse\Desktop\b.tech\7th sem\Agile\my\my\Dataset - Train.csv"
BIGTECH_CSV = r"C:\Users\kouse\Desktop\b.tech\7th sem\Agile\my\my\all data\Bigtech - 20-09-2020 till 13-10-2020.csv"

df = load_data(TRAIN_CSV, BIGTECH_CSV)
df['clean_tweet'] = df['tweet'].apply(lambda x: clean_text(str(x)))
df['Brands_clean'] = df.apply(lambda x: map_brands_extended(x.get('Brands',''), x.get('tweet','')), axis=1)
if 'created_at' in df.columns:
    df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')

# -----------------------
# Navigation Tabs (10 pages)
# -----------------------
PAGES = [
    "1. Overview",
    "2. Data Preview",
    "3. Data Cleaning",
    "4. Exploratory Analysis (EDA)",
    "5. Brand Comparison",
    "6. Sentiment Distribution",
    "7. Wordclouds",
    "8. Sentiment Trends",
    "9. Top Tweets & Export",
    "10. Brand Comparison Dashboard"
]
tabs = st.tabs(PAGES)

# Shared filter
brands_multi = sorted(df['Brands_clean'].dropna().unique().tolist())
if not brands_multi: brands_multi = ["Other"]
brands_selected = st.sidebar.multiselect("Select brands", options=brands_multi, default=brands_multi[:4])
df_filtered = df[df['Brands_clean'].isin(brands_selected)]

# -----------------------
# Page 1: Overview
# -----------------------
with tabs[0]:
    st.title("Overview — Sentiment Analysis")

    st.markdown("""
    **What is Sentiment Analysis?**

    Sentiment analysis is a process of using **Natural Language Processing (NLP) and text analytics**
    to detect whether a piece of text expresses a **positive, negative, or neutral opinion**.

    In this project, we apply sentiment analysis to **social media posts about brands**.  
    By analyzing tweets, we can discover:

    - How people feel about a brand (public opinion).
    - Which brands receive more positive or negative attention.
    - Trends over time that show rising or falling reputation.

    This kind of analysis is widely used by companies to understand
    **customer feedback, improve marketing strategies, and monitor brand reputation**.
    """)


# -----------------------
# Page 2: Data Preview
# -----------------------
with tabs[1]:
    st.title("Data Preview")
    st.dataframe(df.head(200))
    st.write("Total rows:", len(df))
    st.write("Unique brands:", df['Brands_clean'].nunique())

# -----------------------
# Page 3: Data Cleaning
# -----------------------
with tabs[2]:
    st.title("Data Cleaning")
    st.markdown("""
    - Removed URLs, mentions, hashtags  
    - Standardized brand names  
    - Filled missing sentiment → Neutral  
    - Parsed created_at → datetime  
    """)
    example_df = pd.DataFrame({
        "raw_tweet": df['tweet'].head(6),
        "clean_tweet": df['clean_tweet'].head(6),
        "brand_mapped": df['Brands_clean'].head(6),
        "sentiment": df['sentiment'].head(6)
    })
    st.table(example_df)

# -----------------------
# Page 4: EDA
# -----------------------
with tabs[3]:
    st.title("Exploratory Data Analysis (EDA)")
    st.subheader("Top brands by tweet count")
    top_brands = df['Brands_clean'].value_counts().reset_index()
    top_brands.columns = ['Brand','Count']
    fig = px.bar(top_brands.head(15), x='Brand', y='Count')
    st.plotly_chart(fig, use_container_width=True)

# -----------------------
# Page 5: Brand Comparison
# -----------------------
with tabs[4]:
    st.title("Brand Comparison")
    grouped = df_filtered.groupby(['Brands_clean','sentiment']).size().reset_index(name='count')
    if not grouped.empty:
        fig_bar = px.bar(grouped, x='Brands_clean', y='count', color='sentiment', barmode='group')
        st.plotly_chart(fig_bar, use_container_width=True)
    st.dataframe(grouped.pivot(index='Brands_clean', columns='sentiment', values='count').fillna(0))

# -----------------------
# Page 6: Sentiment Distribution
# -----------------------
with tabs[5]:
    st.title("Sentiment Distribution")
    overall_counts = df_filtered['sentiment'].value_counts()
    if not overall_counts.empty:
        fig_pie = px.pie(names=overall_counts.index, values=overall_counts.values)
        st.plotly_chart(fig_pie, use_container_width=True)
        st.table(overall_counts)

# -----------------------
# Page 7: Wordclouds
# -----------------------
with tabs[6]:
    st.title("Wordclouds")
    sentiments = ['Positive','Negative','Neutral']
    for s in sentiments:
        st.subheader(s)
        text = " ".join(df_filtered[df_filtered['sentiment']==s]['clean_tweet'])
        if text.strip():
            wc = WordCloud(width=600, height=300, background_color='white').generate(text)
            fig_wc, ax = plt.subplots(figsize=(6,3))
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig_wc)

# -----------------------
# Page 8: Sentiment Trends
# -----------------------
with tabs[7]:
    st.title("Sentiment Trends")
    if 'created_at' in df.columns and df['created_at'].notna().any():
        temp = df_filtered.dropna(subset=['created_at']).copy()
        temp['date'] = temp['created_at'].dt.date
        trend_df = temp.groupby(['date','sentiment']).size().unstack(fill_value=0)
        if not trend_df.empty:
            fig_trend = px.line(trend_df, x=trend_df.index, y=trend_df.columns.tolist())
            st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.info("No date column found for trends.")

# -----------------------
# Page 9: Top Tweets & Export
# -----------------------
with tabs[8]:
    st.title("Top Tweets & Export")
    st.dataframe(df_filtered[['Brands_clean','sentiment','clean_tweet']].head(200))
    csv2 = df_filtered[['Brands_clean','sentiment','clean_tweet']].to_csv(index=False)
    st.download_button("Download sample CSV", data=csv2, file_name="sample_tweets.csv")

# -----------------------
# Page 10: Methodology & Conclusion
# -----------------------
with tabs[9]:
    st.title("Brand Comparison Dashboard")

    st.markdown("Here we compare **all brands** using multiple visualizations.")

    # Count per brand
    st.subheader("1. Total Tweets per Brand")
    brand_counts = df['Brands_clean'].value_counts().reset_index()
    brand_counts.columns = ['Brand','Count']
    fig1 = px.bar(brand_counts, x='Brand', y='Count', title="Tweet Count per Brand")
    st.plotly_chart(fig1, use_container_width=True)

    # Sentiment distribution per brand
    st.subheader("2. Sentiment Distribution per Brand")
    grouped = df.groupby(['Brands_clean','sentiment']).size().reset_index(name='count')
    fig2 = px.bar(grouped, x='Brands_clean', y='count', color='sentiment',
                  title="Sentiment Counts per Brand", barmode="group")
    st.plotly_chart(fig2, use_container_width=True)

    # Pie chart for overall distribution
    st.subheader("3. Overall Sentiment Share")
    overall_counts = df['sentiment'].value_counts()
    fig3 = px.pie(names=overall_counts.index, values=overall_counts.values,
                  title="Overall Sentiment Proportion")
    st.plotly_chart(fig3, use_container_width=True)

    # Boxplot of sentiment by brand (just to add variety)
    st.subheader("4. Sentiment Boxplot by Brand")
    sentiment_map = {"Negative": -1, "Neutral": 0, "Positive": 1}
    df_box = df.copy()
    df_box['sentiment_num'] = df_box['sentiment'].map(sentiment_map)
    fig4 = px.box(df_box, x='Brands_clean', y='sentiment_num',
                  title="Sentiment Distribution (Numeric) per Brand")
    st.plotly_chart(fig4, use_container_width=True)

    # Scatter to see tweet length vs sentiment
    st.subheader("5. Tweet Length vs Sentiment")
    df_scatter = df.copy()
    df_scatter['tweet_length'] = df_scatter['clean_tweet'].apply(len)
    fig5 = px.scatter(df_scatter, x='tweet_length', y='Brands_clean', color='sentiment',
                      title="Tweet Length vs Brands (colored by sentiment)")
    st.plotly_chart(fig5, use_container_width=True)

