const generateSpeech = () => {
    const inputText = document.getElementById("inputText").value;
    const audioPlayer = document.getElementById("audioPlayer");
    const emotionDetect = document.getElementById("emotionDetect");
    const button = document.getElementById("button");

    if (!inputText.trim()) {
        emotionDetect.innerText = "please type some text first";
        return;
    }

    const myHeaders = new Headers();
    myHeaders.append("Content-Type", "application/json");

    const requestOptions = {
        method: "POST",
        headers: myHeaders,
        body: JSON.stringify({"text": inputText}),
        redirect: "follow"
    };

    button.disabled = true;
    button.innerText = "Generating...";
    emotionDetect.innerText = "";

    fetch("/generate_speech", requestOptions)
        .then((response) => response.json())
        .then((result) => {
            console.log(result);
            if (result.error) {
                emotionDetect.innerText = result.error;
                return;
            }
            audioPlayer.src = result.audio_file;
            emotionDetect.innerText = result.emotion;
            audioPlayer.play().catch(() => {});
        })
        .catch((error) => {
            console.error(error);
            emotionDetect.innerText = "could not reach the server";
        })
        .finally(() => {
            button.disabled = false;
            button.innerText = "Generate Speech";
        });
}
