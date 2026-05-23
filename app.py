import streamlit as st
import joblib

# Load model
model = joblib.load('models/spam_classifier.pkl')

# Page config
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="centered"
)

# Title
st.title("📧 Spam Email Classifier")

st.markdown(
    "Detect whether a message is **Spam** or **Ham** using Machine Learning."
)

# Text input
message = st.text_area(
    "Enter your message below:",
    height=150
)

# Predict button
if st.button("Predict"):

    if message.strip() == "":
        st.warning("⚠️ Please enter a message.")

    else:
        prediction = model.predict([message])[0]

        confidence = model.predict_proba([message]).max() * 100

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(f"🚨 SPAM detected")
        else:
            st.success(f"✅ HAM detected")

        st.write(f"Confidence: **{confidence:.2f}%**")