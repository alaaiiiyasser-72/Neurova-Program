import streamlit as st


def show_header():
    st.title("Toxic Comment Classification")

    st.markdown(
        "An NLP application powered by Deep Learning "
        "to detect toxic comments using LSTM."
    )


def show_prediction(results):
    st.subheader("Prediction Results")

    for result in results:
        col1, col2, col3 = st.columns(3)

        col1.write(result["label"].replace("_", " ").title())

        if result["prediction"] == "Detected":
            col2.error("Detected")
        else:
            col2.success("Not Detected")

        col3.write(f'{result["confidence"]:.2%}')