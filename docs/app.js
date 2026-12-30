// LexiPal web version: detects the emotion in the browser, then speaks with the browser's own voice.
(function () {
    "use strict";

    // How each emotion changes the voice. Pitch goes from 0 to 2 and rate from 0.1 to 10; 1 is normal.
    const VOICE_STYLE = {
        anger: { pitch: 0.8, rate: 1.15 },
        fear: { pitch: 1.3, rate: 1.25 },
        joy: { pitch: 1.5, rate: 1.1 },
        sadness: { pitch: 0.7, rate: 0.8 },
    };

    const inputText = document.getElementById("inputText");
    const button = document.getElementById("button");
    const emotionDetect = document.getElementById("emotionDetect");
    const scores = document.getElementById("scores");
    const replay = document.getElementById("replay");
    const stop = document.getElementById("stop");
    const status = document.getElementById("status");

    const speech = "speechSynthesis" in window ? window.speechSynthesis : null;
    let model = null;
    let voice = null;
    let last = null;

    function pickVoice() {
        if (!speech) return;
        const voices = speech.getVoices();
        voice = voices.find((v) => v.lang === "en-US" && v.localService)
            || voices.find((v) => v.lang === "en-US")
            || voices.find((v) => v.lang && v.lang.startsWith("en"))
            || null;
    }

    function speak(text, emotion) {
        if (!speech) {
            status.textContent = "This browser can't speak text aloud, but the emotion above still works.";
            return;
        }
        speech.cancel();
        const utterance = new SpeechSynthesisUtterance(text);
        const style = VOICE_STYLE[emotion];
        utterance.pitch = style.pitch;
        utterance.rate = style.rate;
        utterance.lang = voice ? voice.lang : "en-US";
        if (voice) utterance.voice = voice;
        utterance.onstart = () => { stop.hidden = false; };
        utterance.onend = () => { stop.hidden = true; };
        utterance.onerror = () => { stop.hidden = true; };
        speech.speak(utterance);
        replay.hidden = false;
    }

    function showScores(result) {
        scores.replaceChildren();
        result.labels.forEach((label, i) => {
            const percent = Math.round(result.probabilities[i] * 100);
            const row = document.createElement("div");
            row.className = "score " + label + (label === result.emotion ? " best" : "");
            const name = document.createElement("span");
            name.className = "score-label";
            name.textContent = label;
            const bar = document.createElement("span");
            bar.className = "score-bar";
            const fill = document.createElement("span");
            fill.style.width = percent + "%";
            bar.appendChild(fill);
            const value = document.createElement("span");
            value.className = "score-value";
            value.textContent = percent + "%";
            row.append(name, bar, value);
            scores.appendChild(row);
        });
        scores.hidden = false;
    }

    // The model runs synchronously inside the click, so mobile browsers still allow the speech to start.
    function generateSpeech() {
        const text = inputText.value;
        status.textContent = "";
        const result = text.trim() ? model.predict(text) : null;
        if (!result) {
            emotionDetect.textContent = "";
            emotionDetect.className = "";
            scores.hidden = true;
            status.textContent = "Please type some words first.";
            return;
        }
        emotionDetect.textContent = result.emotion;
        emotionDetect.className = result.emotion;
        showScores(result);
        last = { text, emotion: result.emotion };
        speak(text, result.emotion);
    }

    button.addEventListener("click", generateSpeech);
    replay.addEventListener("click", () => { if (last) speak(last.text, last.emotion); });
    stop.addEventListener("click", () => { if (speech) speech.cancel(); stop.hidden = true; });
    inputText.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && model) generateSpeech();
    });

    if (speech) {
        pickVoice();
        speech.addEventListener("voiceschanged", pickVoice);
    }

    LexiPalModel.loadModel("model/")
        .then((loaded) => {
            model = loaded;
            button.disabled = false;
            button.textContent = "Generate Speech";
        })
        .catch((error) => {
            console.error(error);
            button.textContent = "Model unavailable";
            status.textContent = "Couldn't load the emotion model. Check your connection and reload the page.";
        });
})();
