import io
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.preprocess import batch_clean
from src.predict import aggregate_sentiment
from src.explain import explain_prediction

try:
    import snscrape.modules.twitter as sntwitter
except Exception:
    sntwitter = None


ROOT = Path(__file__).resolve().parents[0]
MODELS_DIR = ROOT / "models"


@st.cache_resource
def load_model_resources():
    vec_path = MODELS_DIR / "vectorizer.joblib"
    model_path = MODELS_DIR / "model.joblib"
    vec = None
    model = None
    if vec_path.exists() and model_path.exists():
        try:
            vec = joblib.load(vec_path)
            model = joblib.load(model_path)
        except Exception:
            vec = None
            model = None
    return model, vec


st.set_page_config(layout="wide")
st.title("X Sentiment Tracker — Frontend")

st.sidebar.header("Options")
mode = st.sidebar.radio("Mode", ["Single tweet", "Upload CSV", "Fetch from X", "Trending Topics", "Use sample predictions"])
freq = st.sidebar.selectbox("Resample frequency", options=["h", "d"], index=0)

model, vec = load_model_resources()
if model is None or vec is None:
    st.sidebar.warning("No trained model found in `models/` — upload a `model.joblib` and `vectorizer.joblib` or run training.")


def _predict_texts(texts):
    cleaned = batch_clean([str(t) for t in texts])
    X = vec.transform(cleaned)
    preds = model.predict(X)
    probs = None
    try:
        probs = model.predict_proba(X)
    except Exception:
        probs = None
    return preds, probs


if mode == "Single tweet":
    st.subheader("Predict sentiment for a single tweet")
    tweet = st.text_area("Enter tweet text", height=120)
    if st.button("Predict"):
        if model is None or vec is None:
            st.error("Model not loaded. Place `model.joblib` and `vectorizer.joblib` in the `models/` folder.")
        elif not tweet.strip():
            st.warning("Please enter some text first.")
        else:
            preds, probs = _predict_texts([tweet])
            sentiment = preds[0]
            st.markdown(f"**Predicted:** {sentiment}")
            if probs is not None:
                # show class probabilities
                classes = model.classes_
                dfp = pd.DataFrame([probs[0]], columns=classes).T.reset_index()
                dfp.columns = ["sentiment", "probability"]
                st.table(dfp)

elif mode == "Upload CSV":
    st.subheader("Upload a CSV with a `text` column and optional timestamp column")
    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if "text" not in df.columns:
            st.error("CSV must include a `text` column")
        else:
            if model is None or vec is None:
                st.error("Model not loaded. Place `model.joblib` and `vectorizer.joblib` in the `models/` folder.")
            else:
                st.info("Preprocessing and predicting (may take a moment)")
                df["clean_text"] = batch_clean(df["text"].astype(str).tolist())
                X = vec.transform(df["clean_text"].tolist())
                df["sentiment"] = model.predict(X)

                time_col = None
                for c in ["timestamp", "created_at", "date", "time"]:
                    if c in df.columns:
                        time_col = c
                        break
                if time_col is None:
                    st.warning("No timestamp column found; predictions are shown but cannot be resampled over time.")
                    # Show sentiment distribution pie chart
                    sentiment_counts = df["sentiment"].value_counts()
                    fig_pie = px.pie(values=sentiment_counts.values, names=sentiment_counts.index, title="Sentiment Distribution")
                    st.plotly_chart(fig_pie, use_container_width=True)
                    st.dataframe(df[["text", "sentiment"]].head(50))
                else:
                    df[time_col] = pd.to_datetime(df[time_col])
                    percent = aggregate_sentiment(df, time_col, freq=freq)
                    id_col = percent.columns[0]
                    melt = percent.melt(id_vars=[id_col], var_name="sentiment", value_name="percent")
                    fig = px.line(melt, x=id_col, y="percent", color="sentiment", title="Sentiment over time")
                    st.plotly_chart(fig, use_container_width=True)

                    # Show overall sentiment distribution as pie chart
                    st.subheader("Overall Sentiment Distribution")
                    sentiment_counts = df["sentiment"].value_counts()
                    fig_pie = px.pie(values=sentiment_counts.values, names=sentiment_counts.index, title="Sentiment Distribution")
                    st.plotly_chart(fig_pie, use_container_width=True)

                    st.subheader("Sample tweets by sentiment")
                    sel = st.selectbox("Choose sentiment", options=sorted(df["sentiment"].unique().tolist()))
                    st.dataframe(df[df["sentiment"] == sel][["text"]].head(50))

elif mode == "Trending Topics":
    st.subheader("Analyze Sentiment of Trending Topics from X")
    if sntwitter is None:
        st.error("`snscrape` not installed or unavailable. Install with `pip install snscrape`.")
    else:
        # Predefined popular trending topics/hashtags to monitor
        trending_topics = [
            "#AI", "#Technology", "#Politics", "#Sports", "#Entertainment",
            "#Business", "#Health", "#Environment", "#Science", "#Culture",
            "tech news", "artificial intelligence", "climate change", "space",
            "cryptocurrency", "startup", "innovation", "data science"
        ]
        
        st.info("This feature fetches tweets from predefined trending topics and analyzes their sentiment.")
        
        # Allow users to add custom topics
        col1, col2 = st.columns([3, 1])
        with col1:
            custom_topic = st.text_input("Add a custom topic to analyze:", placeholder="e.g., 'machine learning' or '#metaverse'")
        with col2:
            if st.button("Add Topic"):
                if custom_topic.strip():
                    trending_topics.append(custom_topic.strip())
                    st.success(f"Added '{custom_topic}' to topics list!")
        
        # Select topics to analyze
        selected_topics = st.multiselect(
            "Select topics to analyze:",
            options=trending_topics,
            default=trending_topics[:5]
        )
        
        max_tweets_per_topic = st.number_input("Max tweets per topic", min_value=10, max_value=500, value=100)
        
        if st.button("Analyze Trending Topics"):
            if not selected_topics:
                st.warning("Please select at least one topic.")
            elif model is None or vec is None:
                st.error("Model not loaded. Place `model.joblib` and `vectorizer.joblib` in the `models/` folder.")
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                all_results = []
                topic_stats = {}
                
                for idx, topic in enumerate(selected_topics):
                    status_text.text(f"Fetching tweets for: {topic}")
                    
                    try:
                        tweets = []
                        for i, tweet in enumerate(sntwitter.TwitterSearchScraper(topic).get_items()):
                            if i >= max_tweets_per_topic:
                                break
                            tweets.append({
                                "text": tweet.content,
                                "timestamp": tweet.date,
                                "topic": topic
                            })
                        
                        if tweets:
                            df_topic = pd.DataFrame(tweets)
                            df_topic["clean_text"] = batch_clean(df_topic["text"].astype(str).tolist())
                            X = vec.transform(df_topic["clean_text"].tolist())
                            df_topic["sentiment"] = model.predict(X)
                            
                            all_results.append(df_topic)
                            
                            # Calculate statistics for this topic
                            sentiment_counts = df_topic["sentiment"].value_counts()
                            topic_stats[topic] = {
                                "total_tweets": len(df_topic),
                                "sentiments": sentiment_counts.to_dict(),
                                "df": df_topic
                            }
                    except Exception as e:
                        status_text.text(f"Error fetching {topic}: {str(e)}")
                    
                    progress_bar.progress((idx + 1) / len(selected_topics))
                
                progress_bar.empty()
                status_text.empty()
                
                if all_results:
                    st.success(f"Analyzed {len(selected_topics)} topics!")
                    
                    # Combine all results
                    df_combined = pd.concat(all_results, ignore_index=True)
                    
                    # 1. Topic Comparison - Sentiment Distribution by Topic
                    st.subheader("Sentiment Distribution by Topic")
                    topic_sentiment_data = []
                    for topic, stats in topic_stats.items():
                        for sentiment, count in stats["sentiments"].items():
                            percentage = (count / stats["total_tweets"]) * 100
                            topic_sentiment_data.append({
                                "Topic": topic,
                                "Sentiment": sentiment,
                                "Count": count,
                                "Percentage": percentage
                            })
                    
                    if topic_sentiment_data:
                        df_comparison = pd.DataFrame(topic_sentiment_data)
                        fig_comparison = px.bar(
                            df_comparison,
                            x="Topic",
                            y="Percentage",
                            color="Sentiment",
                            title="Sentiment Distribution by Topic",
                            barmode="stack"
                        )
                        st.plotly_chart(fig_comparison, use_container_width=True)
                    
                    # 2. Overall Sentiment Distribution (all topics combined)
                    st.subheader("Overall Sentiment Distribution (All Topics)")
                    overall_sentiment = df_combined["sentiment"].value_counts()
                    fig_overall = px.pie(
                        values=overall_sentiment.values,
                        names=overall_sentiment.index,
                        title="Overall Sentiment Distribution"
                    )
                    st.plotly_chart(fig_overall, use_container_width=True)
                    
                    # 3. Sentiment Timeline (if timestamps available)
                    st.subheader("Sentiment Timeline")
                    df_combined["timestamp"] = pd.to_datetime(df_combined["timestamp"])
                    timeline_df = df_combined.groupby([pd.Grouper(key="timestamp", freq="h"), "sentiment"]).size().unstack(fill_value=0)
                    
                    if not timeline_df.empty:
                        fig_timeline = px.line(
                            timeline_df,
                            title="Sentiment Trend Over Time",
                            labels={"value": "Count", "timestamp": "Time"},
                            markers=True
                        )
                        st.plotly_chart(fig_timeline, use_container_width=True)
                    
                    # 4. Detailed view - browse by topic
                    st.subheader("Browse Tweets by Topic and Sentiment")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        selected_topic_view = st.selectbox("Select topic:", options=list(topic_stats.keys()))
                    
                    with col2:
                        selected_sentiment_view = st.selectbox(
                            "Select sentiment:",
                            options=sorted(df_combined["sentiment"].unique().tolist())
                        )
                    
                    if selected_topic_view:
                        topic_df = topic_stats[selected_topic_view]["df"]
                        filtered_df = topic_df[topic_df["sentiment"] == selected_sentiment_view]
                        
                        st.write(f"**{selected_sentiment_view.upper()} tweets for '{selected_topic_view}' ({len(filtered_df)} tweets)**")
                        st.dataframe(filtered_df[["text", "sentiment"]].head(20))
                    
                    # 5. Download results
                    st.subheader("Export Results")
                    csv_buffer = io.BytesIO()
                    df_combined[["text", "topic", "sentiment", "timestamp"]].to_csv(csv_buffer, index=False)
                    csv_buffer.seek(0)
                    
                    st.download_button(
                        label="Download Analysis Results (CSV)",
                        data=csv_buffer.getvalue(),
                        file_name=f"trending_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                else:
                    st.warning("No tweets found for the selected topics. Try different keywords or check your internet connection.")

elif mode == "Fetch from X":
    st.subheader("Fetch tweets from X (via snscrape)")
    if sntwitter is None:
        st.error("`snscrape` not installed or unavailable. Install with `pip install snscrape`.")
    else:
        query = st.text_input("Search query or username (e.g. 'from:jack' or 'from:elonmusk')")
        max_t = st.number_input("Max tweets to fetch", min_value=10, max_value=1000, value=200)
        if st.button("Fetch and analyze"):
            if not query.strip():
                st.warning("Enter a query first.")
            elif model is None or vec is None:
                st.error("Model not loaded. Place `model.joblib` and `vectorizer.joblib` in the `models/` folder.")
            else:
                tweets = []
                st.info("Fetching tweets — this may take a moment")
                for i, tweet in enumerate(sntwitter.TwitterSearchScraper(query).get_items()):
                    if i >= max_t:
                        break
                    tweets.append({"text": tweet.content, "timestamp": tweet.date})

                if not tweets:
                    st.warning("No tweets found for that query.")
                else:
                    df = pd.DataFrame(tweets)
                    df["clean_text"] = batch_clean(df["text"].astype(str).tolist())
                    X = vec.transform(df["clean_text"].tolist())
                    df["sentiment"] = model.predict(X)

                    # Generate explanations per tweet (top tokens)
                    explanations = []
                    for i in range(len(df)):
                        row_vec = X[i]
                        pred_class, top_supporting, top_opposing = explain_prediction(row_vec, vec, model, top_n=4)
                        explanations.append({
                            "predicted": pred_class,
                            "supporting": top_supporting,
                            "opposing": top_opposing,
                        })
                    df["explanation"] = [e for e in explanations]

                    st.subheader("Aggregated sentiment")
                    df["timestamp"] = pd.to_datetime(df["timestamp"])
                    percent = aggregate_sentiment(df, "timestamp", freq=freq)
                    id_col = percent.columns[0]
                    melt = percent.melt(id_vars=[id_col], var_name="sentiment", value_name="percent")
                    fig = px.line(melt, x=id_col, y="percent", color="sentiment", title="Sentiment over time (fetched)")
                    st.plotly_chart(fig, use_container_width=True)

                    st.subheader("Overall Sentiment Distribution")
                    sentiment_counts = df["sentiment"].value_counts()
                    fig_pie = px.pie(values=sentiment_counts.values, names=sentiment_counts.index, title="Sentiment Distribution")
                    st.plotly_chart(fig_pie, use_container_width=True)

                    st.subheader("Tweets and explanations")
                    for idx, r in df.head(50).iterrows():
                        st.markdown(f"**{r['sentiment'].upper()}** — {r['text']}")
                        expl = r["explanation"]
                        if expl:
                            supp = ", ".join([f"{t} ({c:.3f})" for t, c in expl["supporting"]])
                            opp = ", ".join([f"{t} ({c:.3f})" for t, c in expl["opposing"]])
                            st.markdown(f"- Supporting tokens: {supp}")
                            st.markdown(f"- Opposing tokens: {opp}")
                        st.write("---")

else:  # Use sample predictions
    st.subheader("Sample predictions")
    sample_path = MODELS_DIR / "predictions_sample.csv"
    if sample_path.exists():
        df = pd.read_csv(sample_path)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            percent = aggregate_sentiment(df, "timestamp", freq=freq)
            id_col = percent.columns[0]
            melt = percent.melt(id_vars=[id_col], var_name="sentiment", value_name="percent")
            fig = px.line(melt, x=id_col, y="percent", color="sentiment", title="Sentiment over time (sample)")
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Overall Sentiment Distribution")
        sentiment_counts = df["sentiment"].value_counts()
        fig_pie = px.pie(values=sentiment_counts.values, names=sentiment_counts.index, title="Sentiment Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)
        
        st.dataframe(df[["text", "sentiment"]].head(100))
    else:
        st.info("No sample predictions found. Run `scripts/test_predict.py` to generate `models/predictions_sample.csv`.")

