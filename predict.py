# utils.py
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load tokenizer and label map
with open("E:\\activity\\emotion-app\\tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("E:\\activity\\emotion-app\\label_encoder.pkl", "rb") as f:
    label_map = pickle.load(f)  

# Load models
rnn_model = load_model("E:\\activity\\emotion-app\\rnn_model.h5")
gru_model = load_model("E:\\activity\\emotion-app\\gru_model.h5")
lstm_model = load_model("E:\\activity\\emotion-app\\lstm_model.h5")

MAX_LEN = 100  # set this same as your training maxlen

def predict_emotion(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN)

    rnn_pred = rnn_model.predict(padded)[0]
    gru_pred = gru_model.predict(padded)[0]
    lstm_pred = lstm_model.predict(padded)[0]

    ensemble_probs = (rnn_pred + gru_pred + lstm_pred) / 3
    final_index = np.argmax(ensemble_probs)
    final_emotion = label_map[final_index]

    return final_emotion, ensemble_probs
