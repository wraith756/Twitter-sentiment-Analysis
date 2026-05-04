import streamlit as st
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import time

# Download VADER lexicon
@st.cache_resource
def load_vader():
    nltk.download('vader_lexicon')
    return SentimentIntensityAnalyzer()

# Configure Selenium
def get_driver():
    chrome_options = Options()
    chrome_options.add_argument("--headless")  # Run in background
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    return webdriver.Chrome(options=chrome_options)

# Selenium Twitter scraping
def scrape_tweets(username, max_tweets=5):
    driver = None
    try:
        driver = get_driver()
        url = f"https://twitter.com/{username}"
        driver.get(url)
        
        # Wait for tweets to load
        WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, '[data-testid="tweetText"]'))
        )
        
        # Scroll to load more tweets (if needed)
        for _ in range(2):
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(2)
        
        # Extract tweets
        tweets = []
        tweet_elements = driver.find_elements(By.CSS_SELECTOR, '[data-testid="tweetText"]')[:max_tweets]
        for tweet in tweet_elements:
            tweets.append({'text': tweet.text})
        
        return {'tweets': tweets} if tweets else None
        
    except Exception as e:
        st.warning(f"Scraping error: {str(e)}")
        return None
    finally:
        if driver:
            driver.quit()

# VADER sentiment analysis (same as before)
def predict_sentiment(text, analyzer):
    scores = analyzer.polarity_scores(text)
    compound = scores['compound']
    if compound >= 0.05:
        return "Positive", scores
    elif compound <= -0.05:
        return "Negative", scores
    else:
        return "Neutral", scores

# UI Components (same as before)
def tweet_card(tweet_text, sentiment, scores):
    color_map = {
        "Positive": "#4CAF50",
        "Neutral": "#2196F3",
        "Negative": "#F44336"
    }
    color = color_map.get(sentiment, "#2196F3")
    
    return f"""
    <div style="background-color:{color};padding:12px;border-radius:8px;margin:10px 0;color:white;">
        <h5 style="margin:0 0 8px 0;">{sentiment} Sentiment</h5>
        <p style="margin:0;">{tweet_text}</p>
        <div style="display:flex; justify-content:space-between; margin-top:8px; font-size:0.8em;">
            <span>Positive: {scores['pos']:.2f}</span>
            <span>Neutral: {scores['neu']:.2f}</span>
            <span>Negative: {scores['neg']:.2f}</span>
            <span>Compound: {scores['compound']:.2f}</span>
        </div>
    </div>
    """

def main():
    st.set_page_config(page_title="Twitter Sentiment Analysis (Selenium+VADER)", layout="wide")
    st.title("🐦 Twitter Sentiment Analyzer (Selenium+VADER)")
    
    analyzer = load_vader()
    
    analysis_mode = st.sidebar.radio(
        "Analysis Mode",
        ["Analyze Text", "Analyze Twitter User"]
    )

    if analysis_mode == "Analyze Text":
        st.subheader("Text Analysis")
        user_text = st.text_area("Enter text to analyze:")
        if st.button("Analyze Sentiment") and user_text.strip():
            sentiment, scores = predict_sentiment(user_text, analyzer)
            st.markdown(tweet_card(user_text, sentiment, scores), unsafe_allow_html=True)

    else:
        st.subheader("Twitter User Analysis")
        username = st.text_input("Twitter username (without @):", "elonmusk")
        tweet_count = st.slider("Number of tweets", 1, 10, 3)
        
        if st.button("Analyze Tweets") and username.strip():
            with st.spinner(f"Fetching {tweet_count} tweets from @{username}..."):
                tweets_data = scrape_tweets(username, tweet_count)
                
                if tweets_data and tweets_data['tweets']:
                    for tweet in tweets_data['tweets']:
                        text = tweet['text']
                        sentiment, scores = predict_sentiment(text, analyzer)
                        st.markdown(tweet_card(text, sentiment, scores), unsafe_allow_html=True)
                else:
                    st.error("Failed to fetch tweets. Possible solutions:")
                    st.markdown("""
                    1. **Check your internet connection**
                    2. **The account might be private**
                    3. **Twitter might be blocking automated access**
                    4. **Verify the username exists: [twitter.com/{0}](https://twitter.com/{0})**
                    """.format(username))

if __name__ == "__main__":
    main()