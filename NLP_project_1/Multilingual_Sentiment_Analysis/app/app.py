import streamlit as st

from src.sentiment_analysis.main import analyze_sentiment


st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="📊"
)


st.title("Multilingual Sentiment Analysis")

st.write(
    "Analyze customer reviews in Arabic and English."
)


review = st.text_area(
    "Enter your review",
    placeholder="Write your review here..."
)


if st.button("Analyze Sentiment"):

    if not review.strip():

        st.warning("Please enter a review.")

    else:

        try:

            result = analyze_sentiment(review)

            st.subheader("Analysis Result")

            st.write(
                "Detected Language:",
                result["language"].capitalize()
            )

            sentiment = result["sentiment"].lower()

            if sentiment == "positive":

                st.success("Positive 😊")

            elif sentiment == "negative":

                st.error("Negative 😞")

            else:

                st.info(sentiment.capitalize())

        except ValueError as error:

            st.warning(str(error))