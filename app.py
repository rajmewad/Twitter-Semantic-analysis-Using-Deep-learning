import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import streamlit as st


modelfinal = load_model('modelfinal.h5')
with open('tokenizer.pickle', 'rb') as file:
    tokenizer = pickle.load(file)

st.title("Tweets Sentiment Analysis App")
tweet = st.text_area("Enter tweet here:")
if st.button("Predict Sentiment") and tweet.strip():
    sequences = tokenizer.texts_to_sequences([tweet])
    padded_sequences = pad_sequences(sequences, padding='pre', maxlen=166)
    prediction = modelfinal.predict(padded_sequences)
    np_prediction = np.argmax(prediction, axis=-1)[0]
    sentiment_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
    st.write("Prediction:", sentiment_map[np_prediction]) 