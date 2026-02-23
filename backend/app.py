import os
import shutil
import uuid
import logging
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename

from modules.audio_processor import transcribe_audio, convert_to_wav
from modules.emotion_detector import detect_emotion
from modules.summarizer import summarize_text
from modules.pdf_generator import generate_pdf

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
# Absolute paths are better for consistency
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, '../uploads')
app.config['OUTPUT_FOLDER'] = os.path.join(BASE_DIR, '../outputs')
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_audio():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Create unique session ID
    session_id = str(uuid.uuid4())
    filename = secure_filename(f"{session_id}_{file.filename}")
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    processed_wav = None
    pdf_path = None

    try:
        # 1. Pre-process (Normalization + Cleaning + Truncation to 30s)
        logger.info(f"[{session_id}] Normalizing and truncating audio...")
        processed_wav = convert_to_wav(filepath, duration=30)
        
        # 2. Extract Language from frontend
        language = request.form.get('language', 'auto')

        # Run AI Analysis in parallel for maximum speed
        from concurrent.futures import ThreadPoolExecutor
        
        logger.info(f"[{session_id}] Dispatching parallel AI tasks...")
        with ThreadPoolExecutor(max_workers=3) as executor:
            # Transcription and Emotion detection can run at the same time
            future_transcript = executor.submit(transcribe_audio, processed_wav, language=language)
            future_emotion = executor.submit(detect_emotion, processed_wav)
            
            # Wait for transcript to be ready for summarization
            transcript = future_transcript.result()
            
            # Summarization depends on transcript
            future_summary = executor.submit(summarize_text, transcript)
            
            emotion = future_emotion.result()
            summary = future_summary.result()
        
        # Log alert if necessary
        log_alert(session_id, emotion)

        # 6. Generate Report
        pdf_filename = f"report_{session_id}.pdf"
        pdf_path = os.path.join(app.config['OUTPUT_FOLDER'], pdf_filename)
        generate_pdf(transcript, summary, pdf_path)

        logger.info(f"[{session_id}] Processing complete. Emotion: {emotion}")

        return jsonify({
            'transcript': transcript,
            'emotion': emotion,
            'summary': summary,
            'pdf_url': f"/download/{pdf_filename}"
        })

    except Exception as e:
        logger.error(f"[{session_id}] Error: {str(e)}", exc_info=True)
        return jsonify({'error': f"Processing failed: {str(e)}"}), 500
    
    finally:
        # Cleanup temporary files
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
            if processed_wav and processed_wav != filepath and os.path.exists(processed_wav):
                os.remove(processed_wav)
        except Exception as cleanup_error:
            logger.error(f"Cleanup failed: {cleanup_error}")

def log_alert(session_id, emotion):
    """Logs alerts for critical emotions to a file."""
    if emotion in ["Sad", "Angry"]:
        try:
            from datetime import datetime
            log_path = os.path.join(BASE_DIR, 'emotion_log.txt')
            with open(log_path, 'a') as f:
                f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] SESSION: {session_id} | ALERT: {emotion} detected.\n")
            logger.info(f"Alert logged for {emotion}")
        except Exception as e:
            logger.error(f"Failed to log alert: {e}")

@app.route('/download/<filename>')
def download_file(filename):
    path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if os.path.exists(path):
        return send_file(path, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404

if __name__ == '__main__':
    # Binding to 0.0.0.0 to make it accessible 
    app.run(debug=True, host='0.0.0.0', port=5001)
