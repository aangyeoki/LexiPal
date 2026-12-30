// LexiPal's emotion model, running in the browser with plain JavaScript.
//
// This is the same network as emotion_detection_model.keras:
//   Embedding(10000, 128) -> LSTM(128) -> Dropout -> LSTM(64) -> Dense(32, relu) -> Dense(4, softmax)
// and the same text handling as the Keras Tokenizer in tokenizer.json.
// The weights and vocabulary in docs/model/ come from tools/export_web_model.py.
(function (root) {
  "use strict";

  function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
  }

  // One LSTM time step, updating h and c in place.
  // Keras packs the four gates side by side in this order: input, forget, cell, output.
  function lstmStep(x, layer, h, c, z) {
    const units = layer.units;
    const width = 4 * units;
    z.set(layer.bias);
    for (let i = 0; i < x.length; i++) {
      const xi = x[i];
      const row = i * width;
      for (let j = 0; j < width; j++) z[j] += xi * layer.kernel[row + j];
    }
    for (let i = 0; i < units; i++) {
      const hi = h[i];
      const row = i * width;
      for (let j = 0; j < width; j++) z[j] += hi * layer.recurrent[row + j];
    }
    for (let j = 0; j < units; j++) {
      const inputGate = sigmoid(z[j]);
      const forgetGate = sigmoid(z[units + j]);
      const candidate = Math.tanh(z[2 * units + j]);
      const outputGate = sigmoid(z[3 * units + j]);
      c[j] = forgetGate * c[j] + inputGate * candidate;
      h[j] = outputGate * Math.tanh(c[j]);
    }
  }

  function dense(x, kernel, bias) {
    const out = Float64Array.from(bias);
    const n = bias.length;
    for (let i = 0; i < x.length; i++) {
      for (let j = 0; j < n; j++) out[j] += x[i] * kernel[i * n + j];
    }
    return out;
  }

  function createModel(meta, buffer) {
    const all = new Float32Array(buffer);
    const tensors = {};
    for (const t of meta.weights) {
      const size = t.shape.reduce((a, b) => a * b, 1);
      tensors[t.name] = { data: all.subarray(t.offset, t.offset + size), shape: t.shape };
    }
    const lstm = (name) => ({
      kernel: tensors[name + "/kernel"].data,
      recurrent: tensors[name + "/recurrent_kernel"].data,
      bias: tensors[name + "/bias"].data,
      units: tensors[name + "/recurrent_kernel"].shape[0],
    });
    const embedding = tensors.embedding.data;
    const embeddingSize = tensors.embedding.shape[1];
    const lstm1 = lstm("lstm1");
    const lstm2 = lstm("lstm2");

    const filters = new Set(meta.filters);
    const wordIndex = new Map();
    meta.words.forEach((word, index) => {
      if (word !== null) wordIndex.set(word, index);
    });

    // Keras text_to_word_sequence: lowercase, turn filter characters into spaces, split on spaces.
    function textToWords(text) {
      const lowered = meta.lower ? text.toLowerCase() : text;
      let cleaned = "";
      for (const ch of lowered) cleaned += filters.has(ch) ? meta.split : ch;
      return cleaned.split(meta.split).filter(Boolean);
    }

    // Keras texts_to_sequences: unknown or rare words become the <OOV> index.
    function textToSequence(text) {
      return textToWords(text).map((word) => (wordIndex.has(word) ? wordIndex.get(word) : meta.oov_index));
    }

    // Keras pad_sequences defaults: pad and truncate at the front.
    function pad(sequence) {
      const padded = new Int32Array(meta.maxlen);
      const kept = sequence.slice(-meta.maxlen);
      padded.set(kept, meta.maxlen - kept.length);
      return padded;
    }

    function predictSequence(sequence) {
      const h1 = new Float64Array(lstm1.units), c1 = new Float64Array(lstm1.units), z1 = new Float64Array(4 * lstm1.units);
      const h2 = new Float64Array(lstm2.units), c2 = new Float64Array(lstm2.units), z2 = new Float64Array(4 * lstm2.units);
      for (const token of pad(sequence)) {
        const x = embedding.subarray(token * embeddingSize, (token + 1) * embeddingSize);
        lstmStep(x, lstm1, h1, c1, z1);
        lstmStep(h1, lstm2, h2, c2, z2);
      }
      const hidden = dense(h2, tensors["dense1/kernel"].data, tensors["dense1/bias"].data).map((v) => Math.max(0, v));
      const logits = dense(hidden, tensors["dense2/kernel"].data, tensors["dense2/bias"].data);
      const top = Math.max(...logits);
      const exps = logits.map((v) => Math.exp(v - top));
      const total = exps.reduce((a, b) => a + b, 0);
      return Array.from(exps, (v) => v / total);
    }

    // Returns null when the text has no words to read.
    function predict(text) {
      const sequence = textToSequence(text);
      if (sequence.length === 0) return null;
      const probabilities = predictSequence(sequence);
      const best = probabilities.indexOf(Math.max(...probabilities));
      return { emotion: meta.labels[best], probabilities, labels: meta.labels, sequence };
    }

    return { labels: meta.labels, textToSequence, predictSequence, predict };
  }

  async function loadModel(baseUrl) {
    const [metaResponse, weightsResponse] = await Promise.all([
      fetch(baseUrl + "model.json"),
      fetch(baseUrl + "weights.bin"),
    ]);
    if (!metaResponse.ok || !weightsResponse.ok) throw new Error("Could not download the model files");
    return createModel(await metaResponse.json(), await weightsResponse.arrayBuffer());
  }

  const api = { createModel, loadModel };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LexiPalModel = api;
})(typeof window !== "undefined" ? window : globalThis);
