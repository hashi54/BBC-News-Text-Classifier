import streamlit as st
import joblib
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# -----------------------------
# Load Models
# -----------------------------

rf_model = joblib.load('models/bbc_text_classifier_rf.pkl')

lstm_model = load_model('models/bbc_text_classifier_lstm.h5')

# Load these with joblib (fixes STACK_GLOBAL error)
tokenizer = joblib.load('models/lstm_tokenizer.pkl')
label_encoder = joblib.load('models/lstm_label_encoder.pkl')


# -----------------------------
# UI
# -----------------------------

st.title("📰 BBC News Text Classifier")

text = st.text_area(
    "Enter News Text",
    height=200
)

model_choice = st.selectbox(
    "Choose Model",
    ["Random Forest (TF-IDF)", "LSTM"]
)


# -----------------------------
# Prediction Functions
# -----------------------------

def predict_rf(text):
    pred = rf_model.predict([text])
    return pred[0]


def predict_lstm(text):
    max_len = 200   # same as training

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len)

    probs = lstm_model.predict(padded)

    pred_idx = np.argmax(probs)

    label = label_encoder.inverse_transform([pred_idx])[0]

    confidence = np.max(probs)*100

    return label, confidence


# -----------------------------
# Button
# -----------------------------

if st.button("Predict Category"):

    if text.strip()=="":
        st.warning("Enter some text.")
    else:

        if model_choice=="Random Forest (TF-IDF)":
            result = predict_rf(text)
            st.success(f"Predicted Category: {result}")

        else:
            result, confidence = predict_lstm(text)

            st.success(f"Predicted Category: {result}")
            st.write(f"Confidence: {confidence:.2f}%")