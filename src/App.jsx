import { useState, useEffect, useRef } from 'react';
import { Mic, Square, Activity, BrainCircuit, Waves, Stethoscope, Sun, Moon, Wind, MessageSquare, HeartPulse, UserCircle2, Upload, Download, AlertTriangle } from 'lucide-react';
import RecordRTC, { StereoAudioRecorder } from 'recordrtc';
import html2pdf from 'html2pdf.js';
import './App.css';

function App() {
  const [isDark, setIsDark] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);

  const recorderRef = useRef(null);
  const streamRef = useRef(null);
  const fileInputRef = useRef(null);
  
  // Audio Visualizer Refs
  const canvasRef = useRef(null);
  const audioContextRef = useRef(null);
  const analyserRef = useRef(null);
  const animationRef = useRef(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', isDark ? 'dark' : 'light');
  }, [isDark]);

  const toggleTheme = () => setIsDark(!isDark);

  const drawWaveform = () => {
    if (!canvasRef.current || !analyserRef.current) return;
    
    const canvas = canvasRef.current;
    const canvasCtx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    
    const analyser = analyserRef.current;
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    
    const draw = () => {
      animationRef.current = requestAnimationFrame(draw);
      analyser.getByteTimeDomainData(dataArray);
      
      canvasCtx.clearRect(0, 0, width, height);
      canvasCtx.lineWidth = 2;
      canvasCtx.strokeStyle = 'var(--accent-color)';
      canvasCtx.beginPath();
      
      const sliceWidth = width * 1.0 / bufferLength;
      let x = 0;
      
      for(let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = v * height / 2;
        
        if(i === 0) {
          canvasCtx.moveTo(x, y);
        } else {
          canvasCtx.lineTo(x, y);
        }
        x += sliceWidth;
      }
      
      canvasCtx.lineTo(canvas.width, canvas.height / 2);
      canvasCtx.stroke();
    };
    
    draw();
  };

  const startRecording = async () => {
    try {
      setError(null);
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      // Setup Web Audio API for visualizer
      const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const analyser = audioCtx.createAnalyser();
      const source = audioCtx.createMediaStreamSource(stream);
      source.connect(analyser);
      analyser.fftSize = 2048;
      
      audioContextRef.current = audioCtx;
      analyserRef.current = analyser;
      
      // Start Drawing
      drawWaveform();

      recorderRef.current = new RecordRTC(stream, {
        type: 'audio',
        mimeType: 'audio/wav',
        recorderType: StereoAudioRecorder,
        numberOfAudioChannels: 1,
        desiredSampRate: 16000
      });

      recorderRef.current.startRecording();
      setIsRecording(true);
      setResults(null);
    } catch (err) {
      console.error("Microphone error:", err);
      setError("Could not access microphone. Please allow permissions.");
    }
  };

  const stopRecording = () => {
    if (recorderRef.current) {
      recorderRef.current.stopRecording(() => {
        setIsRecording(false);
        setIsAnalyzing(true);
        
        // Stop Visualizer
        if (animationRef.current) cancelAnimationFrame(animationRef.current);
        if (audioContextRef.current) audioContextRef.current.close();
        if (canvasRef.current) {
            const ctx = canvasRef.current.getContext('2d');
            ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
        }
        
        const audioBlob = recorderRef.current.getBlob();
        sendAudioToBackend(audioBlob);

        if (streamRef.current) {
          streamRef.current.getTracks().forEach(track => track.stop());
        }
      });
    }
  };

  const handleRecordToggle = () => {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (file) {
      setIsAnalyzing(true);
      setError(null);
      setResults(null);
      
      try {
        // Convert any audio file (mp3, m4a, ogg) to a standard 16-bit PCM WAV Blob
        const arrayBuffer = await file.arrayBuffer();
        const audioContext = new (window.AudioContext || window.webkitAudioContext)();
        const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
        
        const numOfChan = audioBuffer.numberOfChannels;
        const length = audioBuffer.length * numOfChan * 2;
        const buffer = new ArrayBuffer(44 + length);
        const view = new DataView(buffer);
        
        const channels = [];
        let sampleRate = audioBuffer.sampleRate;
        let offset = 0;
        let pos = 0;
        
        // Write WAV Header
        const setUint16 = (data) => { view.setUint16(pos, data, true); pos += 2; };
        const setUint32 = (data) => { view.setUint32(pos, data, true); pos += 4; };
        
        view.setUint32(0, 1380533830, false); pos += 4; // "RIFF"
        setUint32(36 + length);
        view.setUint32(8, 1463899717, false); pos += 4; // "WAVE"
        view.setUint32(12, 1718449184, false); pos += 4; // "fmt "
        setUint32(16); // length
        setUint16(1); // PCM
        setUint16(numOfChan);
        setUint32(sampleRate);
        setUint32(sampleRate * 2 * numOfChan); // avg. bytes/sec
        setUint16(numOfChan * 2); // block-align
        setUint16(16); // 16-bit
        view.setUint32(36, 1684108385, false); pos += 4; // "data"
        setUint32(length);
        
        // Interleave channels
        for (let i = 0; i < audioBuffer.numberOfChannels; i++) {
          channels.push(audioBuffer.getChannelData(i));
        }
        
        while(pos < 44 + length) {
          for (let i = 0; i < numOfChan; i++) {
            let sample = Math.max(-1, Math.min(1, channels[i][offset]));
            sample = (0.5 + sample < 0 ? sample * 32768 : sample * 32767) | 0;
            view.setInt16(pos, sample, true);
            pos += 2;
          }
          offset++;
        }
        
        const wavBlob = new Blob([buffer], { type: 'audio/wav' });
        sendAudioToBackend(wavBlob);
        
      } catch (err) {
        console.error(err);
        setError("Error parsing audio file. Please ensure it is a valid audio format.");
        setIsAnalyzing(false);
      }
    }
  };

  const exportPDF = () => {
    const element = document.getElementById('full-report');
    if (!element) return;
    
    // Force Light Mode colors by dynamically overriding ALL CSS variables to absolute black
    element.style.setProperty('--text-primary', '#000000');
    element.style.setProperty('--text-secondary', '#000000');
    element.style.setProperty('--accent-color', '#000000');
    element.style.setProperty('--success-color', '#000000');
    element.style.setProperty('--warning-color', '#000000');
    element.style.setProperty('--danger-color', '#000000');
    element.style.setProperty('--glass-bg', '#ffffff');
    element.style.setProperty('--glass-border', '#000000');
    element.classList.add('pdf-export-mode');
    
    // Wait for the browser to repaint the variables
    setTimeout(() => {
      const opt = {
        margin:       0.2, // smaller margins to fit more on page
        filename:     'AuraVoice_Clinical_Report.pdf',
        image:        { type: 'jpeg', quality: 0.98 },
        html2canvas:  { scale: 1.5, useCORS: true, logging: false }, // slightly lower scale prevents huge text
        jsPDF:        { unit: 'in', format: 'a4', orientation: 'portrait' },
        pagebreak:    { mode: ['avoid-all', 'css', 'legacy'] }
      };
      
      html2pdf().set(opt).from(element).save().then(() => {
        element.classList.remove('pdf-export-mode');
        element.style.removeProperty('--text-primary');
        element.style.removeProperty('--text-secondary');
        element.style.removeProperty('--accent-color');
        element.style.removeProperty('--success-color');
        element.style.removeProperty('--warning-color');
        element.style.removeProperty('--danger-color');
        element.style.removeProperty('--glass-bg');
        element.style.removeProperty('--glass-border');
      });
    }, 150);
  };

  const sendAudioToBackend = async (audioBlob) => {
    try {
      const formData = new FormData();
      formData.append('file', audioBlob, 'recording.wav');

      const response = await fetch('http://127.0.0.1:8000/analyze', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || `Server error: ${response.status}`);
      }

      const data = await response.json();
      setResults(data);
    } catch (err) {
      console.error("Upload error:", err);
      setError(`Analysis failed: ${err.message}. Is the backend running?`);
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <>
      <div className="blob blob-1"></div>
      <div className="blob blob-2"></div>
      
      <div className="app-container" id="full-report">
        <header className="header glass">
          <div className="logo">
            <Activity color="var(--accent-color)" size={32} />
            AuraVoice ML PRO
          </div>
          <button className="theme-toggle hide-in-pdf" onClick={() => setIsDark(!isDark)}>
            {isDark ? <Sun size={24} /> : <Moon size={24} />}
          </button>
        </header>

        <div className="dashboard">
          
          <div className="input-section glass hide-in-pdf">
            <div>
              <h2 className="section-title">
                <Mic size={24} color="var(--accent-color)" />
                Live Vocal Capture
              </h2>
              <p className="section-subtitle">Record 5-10 seconds to generate a Generative AI Health Summary.</p>
            </div>

            {/* LIVE WAVEFORM VISUALIZER */}
            <div className="visualizer-container">
                <canvas ref={canvasRef} width="300" height="80" className="waveform-canvas" style={{ opacity: isRecording ? 1 : 0.2 }}></canvas>
            </div>

            <div className="record-btn-container" style={{ display: 'flex', gap: '1rem', justifyContent: 'center' }}>
              <button 
                className={`record-btn ${isRecording ? 'recording' : ''}`}
                onClick={handleRecordToggle}
                title="Record Live Audio"
              >
                {isRecording ? <Square size={32} /> : <Mic size={32} />}
              </button>
              
              <input 
                type="file" 
                accept="audio/*" 
                ref={fileInputRef} 
                style={{ display: 'none' }} 
                onChange={handleFileUpload} 
              />
              <button 
                className="record-btn" 
                style={{ background: 'var(--card-bg)', border: '1px solid var(--border-color)', color: 'var(--text-primary)' }}
                onClick={() => fileInputRef.current?.click()}
                title="Upload Audio File"
              >
                <Upload size={28} />
              </button>
            </div>

            {error && (
              <div className="error-text">
                {error}
              </div>
            )}

            {isRecording && (
              <div className="status-text text-danger">
                Recording... Speak clearly
              </div>
            )}
            
            {isAnalyzing && (
              <div className="status-text text-accent">
                Running Generative AI & Whisper...
              </div>
            )}

            {results && !isRecording && !isAnalyzing && !error && (
              <div className="status-text text-success">
                Analysis Complete
              </div>
            )}
          </div>

          <div className="output-section">
            
            {/* Header for PDF Export */}
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem' }}>
              <h3 style={{ margin: 0, color: 'var(--text-primary)' }}>Diagnostic Results</h3>
              {results && (
                <button 
                  className="hide-in-pdf"
                  onClick={exportPDF} 
                  style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', padding: '0.5rem 1rem', background: 'var(--accent-color)', color: '#fff', border: 'none', borderRadius: '8px', cursor: 'pointer' }}
                >
                  <Download size={16} /> Export PDF
                </button>
              )}
            </div>

            {/* SNR Warning Banner */}
            {results?.advanced?.snr_db < 15 && (
              <div className="glass" style={{ padding: '1rem', marginBottom: '1.5rem', background: 'rgba(239, 68, 68, 0.1)', borderLeft: '4px solid var(--danger-color)', display: 'flex', alignItems: 'center', gap: '1rem' }}>
                <AlertTriangle color="var(--danger-color)" />
                <div>
                  <strong>High Background Noise Detected (SNR: {results.advanced.snr_db} dB).</strong>
                  <div style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>Acoustic static may artificially inflate Jitter/Shimmer readings. Results may be skewed.</div>
                </div>
              </div>
            )}

            {/* GENERATIVE AI SUMMARY */}
            <div className="recommendations-area glass animate-fade-in" style={{ opacity: results ? 1 : 0.5, marginBottom: '1.5rem', marginTop: 0 }}>
              <div className="card-header" style={{ marginBottom: '1rem' }}>
                <Stethoscope size={20} color="var(--warning-color)" />
                GenAI Doctor's Summary
              </div>
              <div className="ai-summary-text" style={{ fontSize: '1.1rem', lineHeight: '1.6', fontStyle: 'italic', color: 'var(--text-secondary)' }}>
                {results?.doctors_note ? `"${results.doctors_note}"` : "The LLM-generated clinical summary will appear here based on your biomarkers."}
              </div>
            </div>

            <div className="results-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))' }}>
              
              {/* Card 1: Emotion */}
              <div className="result-card glass">
                <div className="card-header">
                  <BrainCircuit size={20} color="var(--accent-color)" />
                  CNN Emotion
                </div>
                <div className="card-value">
                  {results?.predictions?.emotion || '--'}
                </div>
                <div className={`card-status ${results ? 'status-good' : ''}`}>
                  {results ? 'Wav2Vec2 Inference' : 'Waiting for input'}
                </div>
              </div>

              {/* Card 2: Tremor Metrics */}
              <div className="result-card glass">
                <div className="card-header">
                  <Waves size={20} color="var(--danger-color)" />
                  Jitter & Shimmer
                </div>
                <div className="card-value" style={{ fontSize: '1.3rem' }}>
                  {results?.biomarkers ? `${results.biomarkers.jitter_percent}% / ${results.biomarkers.shimmer_percent}%` : '--'}
                </div>
                <div className={`card-status ${results?.biomarkers ? (results.biomarkers.jitter_percent > 1.04 ? 'status-warning' : 'status-good') : ''}`}>
                  {results ? 'Vocal Tremor Metrics' : 'Waiting for input'}
                </div>
              </div>

              {/* Card 3: HNR */}
              <div className="result-card glass">
                <div className="card-header">
                  <Wind size={20} color="var(--success-color)" />
                  HNR Score
                </div>
                <div className="card-value">
                  {results?.biomarkers ? `${results.biomarkers.hnr_db} dB` : '--'}
                </div>
                <div className={`card-status ${results?.biomarkers ? (results.biomarkers.hnr_db < 15 ? 'status-warning' : 'status-good') : ''}`}>
                  {results ? 'Harmonic-to-Noise' : 'Waiting for input'}
                </div>
              </div>

              {/* Card 4: ZCR / Breathiness */}
              <div className="result-card glass">
                <div className="card-header">
                  <HeartPulse size={20} color="var(--warning-color)" />
                  Zero Crossing (ZCR)
                </div>
                <div className="card-value" style={{ fontSize: '1.3rem' }}>
                  {results?.respiratory ? `${results.respiratory.zcr?.toFixed(4)}` : '--'}
                </div>
                <div className={`card-status ${results?.respiratory ? ((results.respiratory.zcr > 0.15) ? 'status-danger' : 'status-good') : ''}`}>
                  {results ? 'Breathiness Marker' : 'Waiting for input'}
                </div>
              </div>

              {/* Card 5: Speech/Pause Ratio */}
              <div className="result-card glass">
                <div className="card-header">
                  <Activity size={20} color="var(--accent-color)" />
                  Speech-to-Pause
                </div>
                <div className="card-value" style={{ fontSize: '1.3rem' }}>
                  {results?.respiratory ? `${results.respiratory.speech_pause_ratio?.toFixed(2)}` : '--'}
                </div>
                <div className={`card-status ${results?.respiratory ? ((results.respiratory.speech_pause_ratio < 1.5) ? 'status-danger' : 'status-good') : ''}`}>
                  {results ? 'Cognitive/Motor Marker' : 'Waiting for input'}
                </div>
              </div>

              {/* Card 6: Vocal Age & Coughs */}
              <div className="result-card glass">
                <div className="card-header">
                  <UserCircle2 size={20} color="var(--success-color)" />
                  Vocal Cord Age
                </div>
                <div className="card-value">
                  {results?.advanced ? `${results.advanced.vocal_age} yrs` : '--'}
                </div>
                <div className={`card-status ${results?.advanced ? (results.advanced.cough_count > 0 ? 'status-warning' : 'status-good') : ''}`}>
                  {results?.advanced ? `Coughs Detected: ${results.advanced.cough_count}` : 'Waiting for input'}
                </div>
              </div>
              
              {/* Card 7: Pitch Variance */}
              <div className="result-card glass">
                <div className="card-header">
                  <Activity size={20} color="var(--accent-color)" />
                  Pitch Variance
                </div>
                <div className="card-value" style={{ fontSize: '1.3rem' }}>
                  {results?.biomarkers ? `±${results.biomarkers.pitch_sd_hz} Hz` : '--'}
                </div>
                <div className={`card-status ${results?.biomarkers ? ((results.biomarkers.pitch_sd_hz < 10) ? 'status-danger' : 'status-good') : ''}`}>
                  {results ? 'Monotone / Fatigue Marker' : 'Waiting for input'}
                </div>
              </div>

              {/* Card 8: Articulation Rate */}
              <div className="result-card glass">
                <div className="card-header">
                  <Wind size={20} color="var(--success-color)" />
                  Articulation Rate
                </div>
                <div className="card-value" style={{ fontSize: '1.3rem' }}>
                  {results?.advanced ? `${results.advanced.articulation_rate} / sec` : '--'}
                </div>
                <div className={`card-status ${results?.advanced ? ((results.advanced.articulation_rate < 3) ? 'status-warning' : 'status-good') : ''}`}>
                  {results ? 'Syllables per second' : 'Waiting for input'}
                </div>
              </div>

              {/* Card 9: Signal-to-Noise Ratio (SNR) */}
              <div className="result-card glass">
                <div className="card-header">
                  <Waves size={20} color="var(--accent-color)" />
                  Signal-to-Noise (SNR)
                </div>
                <div className="card-value" style={{ fontSize: '1.3rem' }}>
                  {results?.advanced ? `${results.advanced.snr_db} dB` : '--'}
                </div>
                <div className={`card-status ${results?.advanced ? ((results.advanced.snr_db < 15) ? 'status-danger' : 'status-good') : ''}`}>
                  {results ? 'Audio Quality Metric' : 'Waiting for input'}
                </div>
              </div>

            </div>



          </div>
        </div>

        {/* Clinical Glossary / Information Section (Full Width) */}
        <div className="glossary-section glass animate-fade-in" style={{ marginTop: '3rem', padding: '2rem' }}>
          <div className="card-header" style={{ marginBottom: '1.5rem', borderBottom: '1px solid var(--glass-border)', paddingBottom: '1rem', fontSize: '1.1rem' }}>
            <Stethoscope size={24} color="var(--accent-color)" />
            Clinical Acoustic Biomarker Legend
          </div>
          <div className="glossary-grid">
            <div className="glossary-item glass">
              <strong className="text-accent">CNN Emotion</strong>
              Predicts emotional sentiment entirely from raw acoustic vocal tone via a Convolutional Neural Network.
            </div>
            <div className="glossary-item glass">
              <strong className="text-accent">Jitter & Shimmer</strong>
              Micro-instabilities in pitch and amplitude. High levels indicate vocal tremor, fatigue, or neurological issues.
            </div>
            <div className="glossary-item glass">
              <strong className="text-accent">HNR Score</strong>
              Harmonics-to-Noise Ratio. Quantifies vocal "noise". Low HNR indicates hoarseness or throat inflammation.
            </div>
            <div className="glossary-item glass">
              <strong className="text-accent">Zero Crossing (ZCR)</strong>
              High-frequency acoustic marker used to mathematically quantify breathiness (e.g., Asthma/COPD limits).
            </div>
            <div className="glossary-item glass">
              <strong className="text-accent">Speech-to-Pause</strong>
              Ratio of active speaking to silence. Excessive pausing strongly correlates with early cognitive decline or depression.
            </div>
            <div className="glossary-item glass">
              <strong className="text-accent">Vocal Cord Age</strong>
              Heuristic algorithm estimating biological vocal cord deterioration compared against optimal age baselines.
            </div>
            <div className="glossary-item glass">
              <strong className="text-accent">Pitch Variance</strong>
              Standard deviation of pitch. A low variance ("monotone") is clinically linked to severe emotional fatigue.
            </div>
            <div className="glossary-item glass">
              <strong className="text-accent">Articulation Rate</strong>
              Acoustic syllables pronounced per second. Extremely slow rates suggest motor-speech difficulty or cognitive load.
            </div>
            <div className="glossary-item glass">
              <strong className="text-accent">Signal-to-Noise (SNR)</strong>
              Measures the clarity of the audio recording against background static. Low SNR (&lt;15dB) indicates unreliable metrics.
            </div>
          </div>
        </div>

      </div>
    </>
  );
}

export default App;
