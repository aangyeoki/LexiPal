"""Export the trained model and tokenizer for the web version in docs/.

GitHub Pages can only serve static files, so the web version runs the emotion
model in the browser (docs/model.js). This script writes what it needs:

    docs/model/model.json   vocabulary, tokenizer settings and weight layout
    docs/model/weights.bin  the model weights as little-endian float32

Run it from anywhere after retraining the model:

    python tools/export_web_model.py
"""
import json
import os

import numpy as np
from tensorflow.keras.models import load_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "docs", "model")

# Same order as label_dict in app.py (sorted labels, as in the training notebook)
LABELS = ["anger", "fear", "joy", "sadness"]
MAXLEN = 100

# Names for model.get_weights(), in order. docs/model.js looks weights up by these names.
WEIGHT_NAMES = [
    "embedding",
    "lstm1/kernel", "lstm1/recurrent_kernel", "lstm1/bias",
    "lstm2/kernel", "lstm2/recurrent_kernel", "lstm2/bias",
    "dense1/kernel", "dense1/bias",
    "dense2/kernel", "dense2/bias",
]


def main():
    model = load_model(os.path.join(ROOT, "emotion_detection_model.keras"))
    weights = model.get_weights()
    assert len(weights) == len(WEIGHT_NAMES), "model layers changed: update WEIGHT_NAMES and docs/model.js"

    with open(os.path.join(ROOT, "tokenizer.json"), "r") as file:
        config = json.loads(json.load(file))["config"]
    num_words = config["num_words"]
    word_index = json.loads(config["word_index"])

    # words[i] is the word with index i; the tokenizer only uses indexes below num_words
    words = [None] * num_words
    for word, index in word_index.items():
        if index < num_words:
            words[index] = word

    manifest, offset = [], 0
    for name, array in zip(WEIGHT_NAMES, weights):
        manifest.append({"name": name, "shape": list(array.shape), "offset": offset})
        offset += array.size

    meta = {
        "labels": LABELS,
        "maxlen": MAXLEN,
        "lower": config["lower"],
        "filters": config["filters"],
        "split": config["split"],
        "oov_index": word_index[config["oov_token"]],
        "words": words,
        "weights": manifest,
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "model.json"), "w", encoding="utf-8") as file:
        json.dump(meta, file, ensure_ascii=False, separators=(",", ":"))
    np.concatenate([w.astype("<f4").ravel() for w in weights]).tofile(os.path.join(OUT_DIR, "weights.bin"))
    print(f"Wrote {len(words)} words and {offset} weights to {OUT_DIR}")


if __name__ == "__main__":
    main()
