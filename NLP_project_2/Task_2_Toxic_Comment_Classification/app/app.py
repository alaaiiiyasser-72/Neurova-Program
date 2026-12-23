import sys
from pathlib import Path
import streamlit as st

from utils import load_model, predict_comment
from components import show_header, show_prediction


st.set_page_config(
    page_title="Toxic Comment Classification",
    page_icon="🛡️",
    layout="wide"
)


@st.cache_resource
def get_model():

    return load_model()


model, vocabulary, thresholds, device = get_model()


show_header()

st.divider()

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Prediction", "About"]
)


if page == "Home":

    st.header("Welcome!")

    st.write(
        "This project uses an LSTM neural network "
        "to identify toxic comments."
    )

    st.write("The model detects six categories:")

    st.write(
        "- Toxic\n"
        "- Severe Toxic\n"
        "- Obscene\n"
        "- Threat\n"
        "- Insult\n"
        "- Identity Hate"
    )


elif page == "Prediction":

    st.header("Toxic Comment Detection")

    text = st.text_area(
        "Enter an English comment:",
        height=180,
        placeholder="Write your comment here..."
    )

    if st.button("Analyze Comment", type="primary"):

        if not text.strip():

            st.warning("Please enter a comment.")

        else:

            results = predict_comment(
                text,
                model,
                vocabulary,
                thresholds,
                device
            )

            show_prediction(results)

elif page == "About":

    st.header("About the Model")

    st.write("""
    This project uses a Long Short-Term Memory (LSTM)
    neural network for multi-label toxic comment classification.

    Architecture:
    - Embedding Layer
    - Two LSTM Layers
    - Dropout
    - Fully Connected Layer

    Dataset: Toxic Comment Classification Dataset.

    Number of Classes: 6
    Maximum Sequence Length: 256
    Vocabulary Size: 30,000
    """)