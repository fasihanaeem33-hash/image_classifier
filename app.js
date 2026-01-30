const modelURL = 'https://teachablemachine.withgoogle.com/models/WGo52VAjI/model.json';
const classes = ['Happy Face', 'Sad Face', 'Neutral Face'];

let model = null;
let stream = null;
let isPredicting = false;

const video = document.getElementById('webcam');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const resultEl = document.getElementById('result');
const probsEl = document.getElementById('probs');

async function loadModel() {
  if (model) return model;
  try {
    resultEl.innerText = 'Loading model...';
    model = await tf.loadGraphModel(modelURL);
    resultEl.innerText = 'Model loaded. Ready.';
    return model;
  } catch (err) {
    console.error('Model load failed', err);
    resultEl.innerText = 'Failed to load model.';
    throw err;
  }
}

async function startWebcam() {
  try {
    await loadModel();
    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    video.srcObject = stream;
    await video.play();
    isPredicting = true;
    startBtn.disabled = true;
    stopBtn.disabled = false;
    runPredictionLoop();
  } catch (err) {
    console.error('Could not start webcam', err);
    resultEl.innerText = 'Webcam error: ' + (err.message || err.name || err);
  }
}

function stopWebcam() {
  isPredicting = false;
  startBtn.disabled = false;
  stopBtn.disabled = true;
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  resultEl.innerText = 'Stopped.';
  probsEl.innerHTML = '';
}

async function runPredictionLoop() {
  while (isPredicting) {
    try {
      const tensor = tf.browser.fromPixels(video)
        .resizeNearestNeighbor([224, 224])
        .toFloat()
        .div(127.5)
        .sub(1)
        .expandDims();

      const predictionTensor = model.predict(tensor);
      const data = await predictionTensor.data();
      const preds = Array.from(data);

      // Find top index
      const maxIndex = preds.indexOf(Math.max(...preds));
      resultEl.innerText = `Prediction: ${classes[maxIndex]} (${(preds[maxIndex]*100).toFixed(1)}%)`;

      // Update probabilities list
      probsEl.innerHTML = '';
      preds.forEach((p, i) => {
        const li = document.createElement('li');
        li.innerText = `${classes[i]}: ${(p * 100).toFixed(1)}%`;
        probsEl.appendChild(li);
      });

      tf.dispose([tensor, predictionTensor]);
    } catch (err) {
      console.error('Prediction error', err);
      resultEl.innerText = 'Prediction error';
    }

    await tf.nextFrame();
  }
}

startBtn.addEventListener('click', startWebcam);
stopBtn.addEventListener('click', stopWebcam);

// If user closes/navigates away, stop webcam
window.addEventListener('unload', stopWebcam);
