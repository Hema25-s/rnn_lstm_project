import numpy as np
import pandas as pd
import pickle
import os

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    SimpleRNN,
    LSTM,
    Dense,
    Input
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("poem.csv")

sentences = df["poem"].dropna().astype(str).tolist()

sentences = [
    sentence.strip()
    for sentence in sentences
    if sentence.strip()
]
print(sentences)
print("Total Poems / Lines:", len(sentences))


# ==========================================
# 2. ADD END TOKEN
# ==========================================

END_TOKEN = "ENDPOEMTOKEN"

sentences = [
    sentence + " " + END_TOKEN
    for sentence in sentences
]


# ==========================================
# 3. SPLIT DATASET
# ==========================================

train_sentences, test_sentences = train_test_split(
    sentences,
    test_size=0.2,
    random_state=42
)

train_sentences, val_sentences = train_test_split(
    train_sentences,
    test_size=0.1,
    random_state=42
)

print("Training Data:", len(train_sentences))
print("Validation Data:", len(val_sentences))
print("Testing Data:", len(test_sentences))


# ==========================================
# 4. TOKENIZATION
# ==========================================

tokenizer = Tokenizer(
    oov_token="OOVTOKEN"
)

tokenizer.fit_on_texts(train_sentences)

vocab_size = len(tokenizer.word_index) + 1

print("Vocabulary Size:", vocab_size)


# ==========================================
# 5. SEQUENCE GENERATION
# ==========================================

MAX_LENGTH = 12


def create_sequences(data):

    sequences = []

    for sentence in data:

        tokens = tokenizer.texts_to_sequences(
            [sentence]
        )[0]

        for i in range(1, len(tokens)):

            sequence = tokens[
                max(0, i - MAX_LENGTH):i + 1
            ]

            sequences.append(sequence)

    return sequences


train_sequences = create_sequences(train_sentences)

val_sequences = create_sequences(val_sentences)

test_sequences = create_sequences(test_sentences)


# ==========================================
# 6. PADDING
# ==========================================

def prepare_data(sequences):

    X = []
    y = []

    for sequence in sequences:

        X.append(sequence[:-1])

        y.append(sequence[-1])

    X = pad_sequences(
        X,
        maxlen=MAX_LENGTH,
        padding="pre",
        truncating="pre"
    )

    y = np.array(y)

    return X, y


X_train, y_train = prepare_data(train_sequences)

X_val, y_val = prepare_data(val_sequences)

X_test, y_test = prepare_data(test_sequences)


print("\nTraining Shape:", X_train.shape)

print("Validation Shape:", X_val.shape)

print("Testing Shape:", X_test.shape)


# ==========================================
# 7. EARLY STOPPING
# ==========================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)


# ==========================================
# 8. SIMPLE RNN MODEL
# ==========================================

rnn_model = Sequential([

    Input(shape=(MAX_LENGTH,)),

    Embedding(
        vocab_size,
        64,
        mask_zero=True
    ),

    SimpleRNN(64),

    Dense(
        vocab_size,
        activation="softmax"
    )

])


rnn_model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)


# ==========================================
# 9. LSTM MODEL
# ==========================================

lstm_model = Sequential([

    Input(shape=(MAX_LENGTH,)),

    Embedding(
        vocab_size,
        64,
        mask_zero=True
    ),

    LSTM(64),

    Dense(
        vocab_size,
        activation="softmax"
    )

])


lstm_model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)


# ==========================================
# 10. TRAIN RNN
# ==========================================

print("\nTraining Simple RNN Model...")

rnn_model.fit(

    X_train,

    y_train,

    epochs=50,

    batch_size=32,

    validation_data=(X_val, y_val),

    callbacks=[early_stop]

)


# ==========================================
# 11. TRAIN LSTM
# ==========================================

print("\nTraining LSTM Model...")

lstm_model.fit(

    X_train,

    y_train,

    epochs=50,

    batch_size=32,

    validation_data=(X_val, y_val),

    callbacks=[early_stop]

)


# ==========================================
# 12. EVALUATE RNN
# ==========================================

rnn_train_loss, rnn_train_acc = rnn_model.evaluate(
    X_train,
    y_train,
    verbose=0
)

rnn_loss, rnn_acc = rnn_model.evaluate(
    X_test,
    y_test,
    verbose=0
)


# ==========================================
# 13. EVALUATE LSTM
# ==========================================

lstm_train_loss, lstm_train_acc = lstm_model.evaluate(
    X_train,
    y_train,
    verbose=0
)

lstm_loss, lstm_acc = lstm_model.evaluate(
    X_test,
    y_test,
    verbose=0
)


# ==========================================
# 14. DISPLAY ACCURACY
# ==========================================

print("\n========== MODEL RESULTS ==========")

print("\nSIMPLE RNN")

print(
    "Training Accuracy:",
    round(rnn_train_acc * 100, 2),
    "%"
)

print(
    "Testing Accuracy:",
    round(rnn_acc * 100, 2),
    "%"
)


print("\nLSTM")

print(
    "Training Accuracy:",
    round(lstm_train_acc * 100, 2),
    "%"
)

print(
    "Testing Accuracy:",
    round(lstm_acc * 100, 2),
    "%"
)


# ==========================================
# 15. SAVE MODELS
# ==========================================

os.makedirs("models", exist_ok=True)

rnn_model.save("models/rnn.keras")

lstm_model.save("models/lstm.keras")


# ==========================================
# 16. SAVE TOKENIZER AND ACCURACY
# ==========================================

with open("models/data.pkl", "wb") as file:

    pickle.dump({

        "tokenizer": tokenizer,

        "max_length": MAX_LENGTH,

        "end_token": END_TOKEN,

        "rnn_accuracy": rnn_acc * 100,

        "lstm_accuracy": lstm_acc * 100,

        "rnn_train_accuracy": rnn_train_acc * 100,

        "lstm_train_accuracy": lstm_train_acc * 100

    }, file)


print("\n================================")

print("MODELS SAVED SUCCESSFULLY!")

print("RNN Model: models/rnn.keras")

print("LSTM Model: models/lstm.keras")

print("Tokenizer: models/data.pkl")

print("================================")