[![License](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

# AuraVoice AI

## Project at a glance

| | |
| --- | --- |
| **Purpose** | Research-oriented voice analytics capstone combining speech transcription, acoustic feature extraction and emotion classification. |
| **Stack** | React, Vite, FastAPI, PyTorch, Whisper, Wav2Vec2, Librosa |
| **Quick note** | Record a short speech sample to explore acoustic metrics. Research prototype only; not a medical diagnostic tool. |


AuraVoice is a capstone research prototype for exploring speech and acoustic features with machine learning and digital signal processing. It is not clinically validated and must not be used for diagnosis or medical decisions.

---

## ✨ Core Features

*   **🌊 Real-Time Waveform Visualizer**: Captures live audio via the Web Audio API and draws a dynamic frequency waveform during recording.
*   **🧠 Generative AI Clinical Summary**: Uses a local Large Language Model (`google/flan-t5-small`) to synthesize complex acoustic metrics into a readable, natural-language health assessment.
*   **🗣️ Multilingual Speech-to-Text**: Powered by `openai/whisper-base`, capable of automatically detecting and transcribing English alongside all major Indian regional languages (Hindi, Tamil, Telugu, Bengali, Marathi, etc.).
*   **🎭 Acoustic Emotion Recognition**: Utilizes a Convolutional Neural Network (Wav2Vec2) to detect the emotional baseline (Angry, Sad, Neutral, Happy) from vocal tone.
*   **🩺 8-Point Clinical Diagnostic Grid**:
    1.  **CNN Emotion**: Neural network inference of sentiment (Wav2Vec2).
    2.  **Jitter (RAP) & Shimmer (APQ5)**: Smoothed micro-instabilities in pitch/amplitude used to detect vocal tremor and fatigue while eliminating hardware artifacts.
    3.  **HNR Score (Autocorrelation)**: The clinical gold standard method for measuring vocal hoarseness and throat inflammation.
    4.  **Zero Crossing Rate (ZCR)**: A robust, noise-thresholded acoustic marker used to flag respiratory breathiness, asthma, or COPD.
    5.  **Speech-to-Pause Ratio**: A cognitive/motor marker utilizing an Adaptive Energy-Based VAD (Voice Activity Detector) to dynamically measure pausing over room noise.
    6.  **Vocal Cord Age Predictor**: A State-of-the-Art Machine Learning Regressor (Random Forest) trained on MFCCs and biological Formant dispersion to calculate physical tissue decay.
    7.  **Pitch Variance**: A median-filtered (anti-octave-jump) algorithm to detect "monotone" voices, heavily linked to clinical depression.
    8.  **Articulation Rate**: A Landmark-Based acoustic Syllable Nucleus detector, validated for dysarthric and clinically impaired speech.
*   **🤧 Respiratory Event Detection**: Uses Librosa onset tracking to detect and count explosive acoustic bursts (coughs/sneezes).

---

## Evaluation status

Project-specific accuracy, clinical correlation and error rates have not been independently verified. Reproducible evaluation on held-out datasets and clinical validation are needed before making performance or medical claims.

---

## 🛠️ Technology Stack

### Frontend Architecture
*   **Framework**: React.js (via Vite)
*   **Styling**: Pure CSS with Modern Glassmorphism UI & Dark/Light Theme Support
*   **Audio Capture**: `RecordRTC` (WAV encoding) and Web Audio API
*   **Icons**: `lucide-react`

### Backend & AI Architecture
*   **Framework**: FastAPI & Uvicorn (Python)
*   **Machine Learning**: Hugging Face `transformers`, PyTorch
*   **Digital Signal Processing**: 
    *   `parselmouth-praat` (Clinical Autocorrelation pitch tracking and tremor extraction)
    *   `scikit-learn` (Random Forest Regression for Age Prediction)
    *   `librosa` (Onset detection, Adaptive VAD, MFCC extraction, SSNR)

### AI Models Used (100% Local Inference)
1.  **Speech Recognition**: `openai/whisper-base`
2.  **Emotion Classifier**: `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`
3.  **Text Generation (LLM)**: `google/flan-t5-small`

---

## 🚀 Installation & Setup

Because this project runs massive neural networks locally, ensure your machine has at least 8GB of RAM.

### 1. Clone the Repository
```bash
git clone https://github.com/vitesh9876/auravoice-ai.git
cd auravoice-ai
```

### 2. Start the React Frontend
```bash
# Install Node modules
npm install

# Start the Vite development server
npm run dev
```
*The frontend will be available at `http://localhost:5173/`*

### 3. Start the Python FastAPI Backend
Open a **new terminal window** and navigate to the backend directory:
```bash
cd backend

# Install Python dependencies
pip install fastapi uvicorn python-multipart transformers torch librosa numpy praat-parselmouth sentencepiece

# Start the AI Server
python -m uvicorn main:app --reload
```
*The backend will be available at `http://127.0.0.1:8000/`*
*(Note: On the very first run, the backend will take a few minutes to download the Hugging Face AI models to your local machine).*

---

## 💡 How to Use
1. Open the web interface at `http://localhost:5173/`.
2. Ensure you are in a relatively quiet environment (laptop microphones can pick up heavy static which affects Jitter/Shimmer scores).
3. Click the **Record** button and speak naturally for 5 to 10 seconds. You may speak in English or an Indian regional language.
4. Click **Stop**. The backend will process the signal, run the neural networks, and display experimental acoustic and model outputs.

---

## 🔬 Hardware Considerations & Calibration
This system is calibrated for consumer-grade laptop microphones. Standard laptop mics introduce artificial amplitude fluctuations (high Shimmer) and background hum. To reduce microphone-related artifacts, the system implements:
*   **Segmental SNR (SSNR):** Dynamic noise-floor isolation.
*   **Thresholded ZCR & Median Pitch Smoothing:** To prevent hardware static from ruining acoustic biomarkers.
*   **RAP/APQ5 Praat Extraction:** Rolling window extraction to bypass micro-spikes.

## Licensing

Original project code is available under the [MIT License](LICENSE). Third-party components retain their own licenses.
