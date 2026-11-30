
import numpy as np
import pickle
import os

from flask import Flask, render_template, request

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==========================================
# 1. FLASK APPLICATION
# ==========================================

app = Flask(__name__)


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

print("Loading AI Poetry Models...")

rnn_model = load_model("models/rnn.keras")

lstm_model = load_model("models/lstm.keras")


# ==========================================
# 3. LOAD TOKENIZER AND MODEL DETAILS
# ==========================================

with open("models/data.pkl", "rb") as file:

    data = pickle.load(file)


tokenizer = data["tokenizer"]

MAX_LENGTH = data["max_length"]

END_TOKEN = data["end_token"].lower()

END_TOKEN_ID = tokenizer.word_index.get(END_TOKEN)


# ==========================================
# 4. MODEL ACCURACY
# ==========================================

rnn_accuracy = round(data["rnn_accuracy"], 2)

lstm_accuracy = round(data["lstm_accuracy"], 2)

rnn_train_accuracy = round(
    data["rnn_train_accuracy"], 2
)

lstm_train_accuracy = round(
    data["lstm_train_accuracy"], 2
)


print("Models Loaded Successfully!")


# ==========================================
# 5. POEM GENERATION FUNCTION
# ==========================================

def generate_poem(seed_text, model):

    try:

        # Convert starting sentence into tokens

        seed_tokens = tokenizer.texts_to_sequences(
            [seed_text]
        )[0]

        if not seed_tokens:

            return "Please enter words present in the training vocabulary."

        generated_words = []

        # Maximum number of additional words

        MAX_NEW_WORDS = 25

        for _ in range(MAX_NEW_WORDS):

            # Prepare input sequence

            input_sequence = seed_tokens + generated_words

            input_sequence = input_sequence[-MAX_LENGTH:]

            padded_sequence = pad_sequences(
                [input_sequence],
                maxlen=MAX_LENGTH,
                padding="pre",
                truncating="pre"
            )

            # Predict next word

            predictions = model.predict(
                padded_sequence,
                verbose=0
            )[0]

            # Prevent selecting padding token

            predictions[0] = 0

            # Find most probable words

            top_k = 5

            top_indices = np.argsort(
                predictions
            )[-top_k:]

            top_probs = predictions[top_indices]

            # Avoid invalid probabilities

            top_probs = np.maximum(top_probs, 0)

            if top_probs.sum() == 0:

                break

            # Apply temperature

            temperature = 0.8

            top_probs = np.log(
                top_probs + 1e-10
            ) / temperature

            top_probs = np.exp(
                top_probs - np.max(top_probs)
            )

            top_probs = top_probs / top_probs.sum()

            # Select next word

            predicted_index = np.random.choice(
                top_indices,
                p=top_probs
            )

            # Stop when END TOKEN is predicted

            if predicted_index == END_TOKEN_ID:

                break

            # Convert token into word

            predicted_word = tokenizer.index_word.get(
                predicted_index
            )

            if predicted_word is None:

                break

            generated_words.append(
                predicted_index
            )

        # Convert generated tokens into words

        output_words = [
            tokenizer.index_word.get(word, "")
            for word in generated_words
        ]

        # Combine starting sentence and generated words

        generated_text = seed_text.strip()

        if output_words:

            generated_text += " " + " ".join(
                output_words
            )

        return generated_text

    except Exception as e:

        print("Poem Generation Error:", e)

        return "Unable to generate poem. Please try again."


# ==========================================
# 6. HOME PAGE
# ==========================================

@app.route("/", methods=["GET", "POST"])

def home():

    generated_poem = None

    error = None

    seed_text = ""

    selected_model = "LSTM"

    if request.method == "POST":

        seed_text = request.form.get(
            "seed_text", ""
        ).strip()

        selected_model = request.form.get(
            "model", "LSTM"
        )

        if not seed_text:

            error = "Please enter a starting sentence."

        else:

            # Select AI model

            if selected_model == "RNN":

                model = rnn_model

            elif selected_model == "LSTM":

                model = lstm_model

            else:

                error = "Invalid model selection."

                model = None

            # Generate poem

            if model is not None and error is None:

                generated_poem = generate_poem(
                    seed_text,
                    model
                )

    # ======================================
    # 7. DISPLAY RESULTS
    # ======================================

    return render_template(

        "index.html",

        generated_poem=generated_poem,

        error=error,

        seed_text=seed_text,

        selected_model=selected_model,

        rnn_accuracy=rnn_accuracy,

        lstm_accuracy=lstm_accuracy,

        rnn_train_accuracy=rnn_train_accuracy,

        lstm_train_accuracy=lstm_train_accuracy

    )


# ==========================================
# 8. RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True
    )
