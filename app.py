import numpy as np
import pickle
import os

from flask import Flask, render_template, request

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==========================================
# 1. FLASK APPLICATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates")
)
# # ==========================================
# # 1. FLASK APPLICATION
# # ==========================================

# # app = Flask(__name__, template_folder='.')
# app = Flask(__name__)

@app.route("/health")
def health():
    return {
        "status": "success",
        "message": "AI Poetry Generator is running"
    }
# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

print("Loading AI Poetry Models...")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")

rnn_model = load_model(
    os.path.join(MODEL_DIR, "rnn.keras"),
    compile=False
)

lstm_model = load_model(
    os.path.join(MODEL_DIR, "lstm.keras"),
    compile=False
)

# ==========================================
# 3. LOAD TOKENIZER AND MODEL DETAILS
# ==========================================

with open(
    os.path.join(MODEL_DIR, "data.pkl"),
    "rb"
) as file:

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

        seed_tokens = tokenizer.texts_to_sequences(
            [seed_text]
        )[0]

        if not seed_tokens:

            return "Please enter words present in the training vocabulary."

        generated_words = []

        MAX_NEW_WORDS = 25

        for _ in range(MAX_NEW_WORDS):

            input_sequence = seed_tokens + generated_words

            input_sequence = input_sequence[-MAX_LENGTH:]

            padded_sequence = pad_sequences(
                [input_sequence],
                maxlen=MAX_LENGTH,
                padding="pre",
                truncating="pre"
            )

            predictions = model.predict(
                padded_sequence,
                verbose=0
            )[0]

            predictions[0] = 0

            top_k = 5

            top_indices = np.argsort(
                predictions
            )[-top_k:]

            top_probs = predictions[top_indices]

            top_probs = np.maximum(top_probs, 0)

            if top_probs.sum() == 0:
                break

            temperature = 0.8

            top_probs = np.log(
                top_probs + 1e-10
            ) / temperature

            top_probs = np.exp(
                top_probs - np.max(top_probs)
            )

            top_probs = top_probs / top_probs.sum()

            predicted_index = np.random.choice(
                top_indices,
                p=top_probs
            )

            if predicted_index == END_TOKEN_ID:
                break

            predicted_word = tokenizer.index_word.get(
                predicted_index
            )

            if predicted_word is None:
                break

            generated_words.append(predicted_index)

        output_words = [
            tokenizer.index_word.get(word, "")
            for word in generated_words
        ]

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

        elif selected_model not in ["RNN", "LSTM"]:

            error = "Invalid model selection."

        else:

            model = (
                rnn_model
                if selected_model == "RNN"
                else lstm_model
            )

            generated_poem = generate_poem(
                seed_text,
                model
            )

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
# 7. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
