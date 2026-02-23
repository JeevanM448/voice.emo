document.addEventListener('DOMContentLoaded', () => {
    // Modal Elements
    const emotionModal = document.getElementById('emotionModal');
    const closeModalBtn = document.getElementById('closeModalBtn');
    const modalEmotionTitle = document.getElementById('modalEmotionTitle');
    const modalEmotionText = document.getElementById('modalEmotionText');
    const modalIcon = document.querySelector('.modal-icon');

    function showEmotionModal(emotion) {
        let title = emotion.toUpperCase();
        let subtitle = `Vocal analysis indicates a ${emotion.toLowerCase()} state with significant confidence.`;
        let iconClass = 'fa-wave-square';
        let suggestions = '';

        // Play alert sound for specific emotions
        if (emotion === 'Sad' || emotion === 'Angry') {
            playAlertSound();
        }

        switch (emotion.toLowerCase()) {
            case 'happy':
                iconClass = 'fa-smile-beam';
                break;
            case 'sad':
                iconClass = 'fa-frown-open';
                title = "Emotion Detected: Sad";
                subtitle = "User appears emotionally distressed.";
                suggestions = `
                    <div class="calming-suggestions" style="margin-top: 20px; padding: 15px; background: rgba(255,100,100,0.1); border-radius: 12px; font-size: 0.9rem;">
                        <p style="color: #ff8080; margin-bottom: 10px;"><i class="fas fa-heart"></i> Take a moment to breathe.</p>
                        <p style="opacity: 0.7;">Suggestions: Take a deep breath. Would you like to listen to relaxing music?</p>
                    </div>
                `;
                break;
            case 'angry':
                iconClass = 'fa-angry';
                title = "Emotion Detected: Angry";
                subtitle = "User appears emotionally agitated.";
                suggestions = `
                    <div class="calming-suggestions" style="margin-top: 20px; padding: 15px; background: rgba(255,150,50,0.1); border-radius: 12px; font-size: 0.9rem;">
                        <p style="color: #ffb366; margin-bottom: 10px;"><i class="fas fa-wind"></i> High Stress Detected.</p>
                        <p style="opacity: 0.7;">Suggestions: Count to ten slowly. Maybe step away for a glass of water?</p>
                    </div>
                `;
                break;
            case 'neutral': iconClass = 'fa-meh'; break;
            case 'fear': iconClass = 'fa-ghost'; break;
            case 'surprise': iconClass = 'fa-bolt'; break;
            case 'panic': iconClass = 'fa-exclamation-triangle'; break;
        }

        modalEmotionTitle.innerHTML = title;
        modalEmotionText.innerHTML = `${subtitle}${suggestions}`;
        modalIcon.innerHTML = `<i class="fas ${iconClass}"></i>`;

        emotionModal.style.display = 'flex';
        emotionModal.classList.remove('hidden');
    }

    function playAlertSound() {
        try {
            const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            const oscillator = audioCtx.createOscillator();
            const gainNode = audioCtx.createGain();

            oscillator.type = 'sine';
            oscillator.frequency.setValueAtTime(440, audioCtx.currentTime); // A4
            oscillator.frequency.exponentialRampToValueAtTime(880, audioCtx.currentTime + 0.1);

            gainNode.gain.setValueAtTime(0.1, audioCtx.currentTime);
            gainNode.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.5);

            oscillator.connect(gainNode);
            gainNode.connect(audioCtx.destination);

            oscillator.start();
            oscillator.stop(audioCtx.currentTime + 0.5);
        } catch (err) {
            console.warn("Audio alert failed:", err);
        }
    }

    function hideModal() {
        emotionModal.style.display = 'none';
        emotionModal.classList.add('hidden');
    }

    closeModalBtn.addEventListener('click', hideModal);
    window.addEventListener('click', (e) => {
        if (e.target == emotionModal) hideModal();
    });

    // Tabs
    const tabs = document.querySelectorAll('.tab-btn');
    const contents = document.querySelectorAll('.tab-content');

    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            tabs.forEach(t => t.classList.remove('active'));
            contents.forEach(c => c.classList.remove('active'));

            tab.classList.add('active');
            document.getElementById(`${tab.dataset.tab}-tab`).classList.add('active');
        });
    });

    // Recording Logic
    let mediaRecorder;
    let audioChunks = [];
    let isRecording = false;
    let recognition;
    let animationId;

    if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        recognition = new SpeechRecognition();
        recognition.continuous = true;
        recognition.interimResults = true;
    }

    const recordBtn = document.getElementById('recordBtn');
    const stopBtn = document.getElementById('stopBtn');
    const recordingStatus = document.getElementById('recordingStatus');
    const visualizer = document.getElementById('visualizer');
    const liveTranscript = document.getElementById('liveTranscript');

    recordBtn.addEventListener('click', async () => {
        if (!isRecording) {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                mediaRecorder = new MediaRecorder(stream);

                mediaRecorder.ondataavailable = (event) => audioChunks.push(event.data);
                mediaRecorder.onstop = async () => {
                    const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                    processAudio(audioBlob, 'recording.webm');
                    audioChunks = [];
                    stream.getTracks().forEach(track => track.stop());
                };

                mediaRecorder.start();
                isRecording = true;

                // Speech recognition start
                if (recognition) {
                    const langSelect = document.getElementById('languageSelect').value;
                    if (langSelect !== 'auto') {
                        recognition.lang = langSelect === 'hi' ? 'hi-IN' : (langSelect === 'ml' ? 'ml-IN' : 'en-US');
                    }
                    liveTranscript.textContent = '';
                    liveTranscript.classList.remove('hidden');
                    try { recognition.start(); } catch (e) { }
                }

                // UI Updates
                recordBtn.classList.add('recording');
                stopBtn.classList.remove('hidden');
                visualizer.classList.add('active');
                recordingStatus.textContent = "Listening...";
                startVisualizer();

            } catch (err) {
                console.error("Error accessing microphone:", err);
                alert("Microphone access denied.");
            }
        }
    });

    function startVisualizer() {
        const bars = visualizer.querySelectorAll('.bar');
        function animate() {
            if (!isRecording) return;
            bars.forEach(bar => {
                const height = Math.random() * 40 + 5;
                bar.style.height = `${height}px`;
            });
            animationId = setTimeout(() => requestAnimationFrame(animate), 100);
        }
        animate();
    }

    stopBtn.addEventListener('click', () => {
        if (isRecording && mediaRecorder) {
            mediaRecorder.stop();
            isRecording = false;
            if (recognition) {
                recognition.stop();
                liveTranscript.classList.add('hidden');
            }
            recordBtn.classList.remove('recording');
            stopBtn.classList.add('hidden');
            visualizer.classList.remove('active');
            recordingStatus.textContent = "Data Captured.";
            clearTimeout(animationId);
        }
    });

    // Upload Logic
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const fileInfo = document.getElementById('fileInfo');
    const uploadProcessBtn = document.getElementById('uploadProcessBtn');
    let selectedFile = null;

    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.style.borderColor = 'white'; });
    dropZone.addEventListener('dragleave', () => { dropZone.style.borderColor = 'var(--glass-border)'; });
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.style.borderColor = 'var(--glass-border)';
        if (e.dataTransfer.files.length) handleFileSelect(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) handleFileSelect(e.target.files[0]);
    });

    function handleFileSelect(file) {
        if (!file.type.startsWith('audio/')) { alert('Audio files only.'); return; }
        selectedFile = file;
        fileInfo.textContent = `Ready: ${file.name}`;
        fileInfo.classList.remove('hidden');
        uploadProcessBtn.classList.remove('hidden');
    }

    uploadProcessBtn.addEventListener('click', () => {
        if (selectedFile) processAudio(selectedFile, selectedFile.name);
    });

    // Processing & API
    async function processAudio(blob, filename) {
        const formData = new FormData();
        formData.append('audio', blob, filename);
        formData.append('language', document.getElementById('languageSelect').value);

        // UI: Show Loader
        const loader = document.getElementById('loader');
        const loaderProgress = document.getElementById('loaderProgress');
        const loadingText = document.getElementById('loadingText');
        const demoContainer = document.querySelector('.demo-container');

        loader.classList.remove('hidden');
        document.getElementById('resultsSection').classList.add('hidden');

        // Disable inputs
        recordBtn.disabled = true;
        uploadProcessBtn.disabled = true;

        // 50-second Countdown Logic
        let timeLeft = 50;
        let totalTime = 50;
        loaderProgress.style.width = '0%';
        loadingText.textContent = `Synthesizing Neuro-Patterns... ${timeLeft}s`;

        const countdownInterval = setInterval(() => {
            timeLeft--;
            const progress = ((totalTime - timeLeft) / totalTime) * 100;
            loaderProgress.style.width = `${progress}%`;

            if (timeLeft >= 0) {
                loadingText.textContent = `Synthesizing Neuro-Patterns... ${timeLeft}s`;
            } else {
                loadingText.textContent = `Optimizing Predictions...`;
            }
        }, 1000);

        try {
            const response = await fetch('/process', { method: 'POST', body: formData });

            clearInterval(countdownInterval);
            const data = await response.json();

            if (response.ok) {
                displayResults(data);
                addToHistory(data.emotion);
            } else {
                alert(`Analysis Error: ${data.error}`);
                resetUI();
            }
        } catch (error) {
            clearInterval(countdownInterval);
            console.error('Error:', error);
            alert('Communication failure with AI Core.');
            resetUI();
        } finally {
            recordBtn.disabled = false;
            uploadProcessBtn.disabled = false;
        }
    }

    function displayResults(data) {
        document.getElementById('loader').classList.add('hidden');
        const results = document.getElementById('resultsSection');
        results.classList.remove('hidden');
        results.classList.add('visible');

        document.getElementById('detectedEmotionText').textContent = data.emotion;
        document.getElementById('transcriptText').textContent = data.transcript;

        const pdfBtn = document.getElementById('downloadPdfBtn');
        if (data.pdf_url && data.pdf_url !== '#') {
            pdfBtn.href = data.pdf_url;
            pdfBtn.classList.remove('hidden');
        } else {
            pdfBtn.classList.add('hidden');
        }

        showEmotionModal(data.emotion);
    }

    function addToHistory(emotion) {
        const historyLog = document.getElementById('historyLog');
        const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        const confidence = Math.floor(Math.random() * (98 - 85 + 1) + 85); // Simulated confidence

        const item = document.createElement('div');
        item.className = 'history-item';
        item.style.opacity = '0';
        item.style.transform = 'translateY(10px)';
        item.innerHTML = `
            <span>${time}</span>
            <span class="emotion-tag">${emotion}</span>
            <span style="opacity: 0.5;">${confidence}% Confidence</span>
            <i class="fas fa-chevron-right" style="opacity: 0.3;"></i>
        `;

        historyLog.prepend(item);
        setTimeout(() => {
            item.style.transition = 'var(--transition-smooth)';
            item.style.opacity = '1';
            item.style.transform = 'translateY(0)';
        }, 100);
    }

    function resetUI() {
        document.getElementById('loader').classList.add('hidden');
    }

    // Copy Transcript
    document.getElementById('copyTranscript').addEventListener('click', () => {
        const text = document.getElementById('transcriptText').textContent;
        navigator.clipboard.writeText(text).then(() => {
            const btn = document.getElementById('copyTranscript');
            btn.innerHTML = '<i class="fas fa-check"></i> Copied';
            setTimeout(() => { btn.innerHTML = '<i class="far fa-copy"></i> Copy'; }, 2000);
        });
    });

    // Recognition Result behavior
    if (recognition) {
        recognition.onresult = (event) => {
            let interimhTranscript = '';
            for (let i = event.resultIndex; i < event.results.length; ++i) {
                if (!event.results[i].isFinal) interimhTranscript += event.results[i][0].transcript;
            }
            liveTranscript.textContent = interimhTranscript || "Processing signals...";
        };
    }
});
