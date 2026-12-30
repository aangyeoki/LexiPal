# LexiPal

LexiPal reads a sentence, detects its emotion (anger, fear, joy or sadness) with an LSTM model trained on `emotionRecog/eng_dataset.csv`, and speaks the sentence aloud.

**Try it online:** https://aangyeoki.github.io/LexiPal/

## Two versions

| | Web version (`docs/`) | Python app (`app.py`) |
|---|---|---|
| Runs | In the visitor's browser, hosted on GitHub Pages | On your computer with Flask |
| Emotion model | The same trained model, ported to JavaScript | TensorFlow / Keras |
| Voice | The browser's built-in voice, with pitch and speed set by the emotion | Coqui TTS (Tacotron 2) |
| Needs | Any modern browser | Python 3.11 or 3.12 |

GitHub Pages can only host static files, so the online version can't run Flask or TensorFlow. Instead `docs/model.js` runs the trained network directly in the browser, using the weights exported by `tools/export_web_model.py`.

## Run the Python app

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000. The first run downloads the Coqui TTS voice model, which takes a few minutes.

## Run the web version locally

```bash
python -m http.server --directory docs 8000
```

Then open http://127.0.0.1:8000. Opening `docs/index.html` directly from disk won't work, because browsers block it from loading the model files.

## After retraining the model

Train with `emotionRecog/lexipal.ipynb`, copy the new `emotion_detection_model.keras` and `tokenizer.json` to the project root, then refresh the web version's copy:

```bash
python tools/export_web_model.py
```

## Files

- `app.py`, `templates/`, `static/`: the Flask app
- `emotion_detection_model.keras`, `tokenizer.json`: the trained model and its tokenizer
- `emotionRecog/`: the training notebook and dataset
- `docs/`: the web version that GitHub Pages serves
- `tools/export_web_model.py`: exports the model for the web version
