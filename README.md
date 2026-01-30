# Image Classifier Demo

Small client-side demo that uses a Teachable Machine model and TensorFlow.js to classify webcam frames as "Happy", "Sad", or "Neutral".

Requirements
- A modern browser (Chrome/Edge/Firefox) that allows webcam access on localhost or HTTPS.
- Python or a static file server to serve files over `http://localhost` (recommended).

Run locally (recommended)
Open a terminal at the project folder and run one of the following commands, then open `http://localhost:8000` in your browser.

Python 3 built-in server:
```bash
python -m http.server 8000
```

Node (http-server):
```bash
npx http-server -p 8000
```

Usage
- Click "Start Webcam" and grant camera permission.
- The demo will load the model, run predictions, and display the top class plus probabilities.
- Click "Stop Webcam" to end the stream.

Notes
- Webcam access requires a secure context (https) or `http://localhost`.
- If the model fails to load or predictions seem wrong, check the browser console for errors.
