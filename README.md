# SonicSum - AI Audio Summarizer

A full-stack AI-powered web application that captures live audio, transcribes it, summarizes key points, and generates a PDF report.

## Features
- **Live Audio Recording**: Record directly from your browser.
- **Audio Upload**: Support for uploading existing audio files.
- **AI Transcription**: Uses OpenAI's **Whisper** model for state-of-the-art accuracy.
- **AI Summarization**: Uses Hugging Face **Transformers** (BART/DistilBART) for concise summaries.
- **PDF Reports**: Automatically generates downloadable PDF reports.
- **Modern UI**: Glassmorphism design with responsive animations.

## Prerequisites

1. **Python 3.8+**
2. **FFmpeg**: Required for audio processing.
   - Mac: `brew install ffmpeg`
   - Windows: Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH.
   - Linux: `sudo apt install ffmpeg`

## Installation

1. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```

## Running the Application

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```

2. Run the Flask app:
   ```bash
   python app.py
   ```

3. Open your browser and go to: `http://127.0.0.1:5000`

## Project Structure
- `backend/app.py`: Main Flask application.
- `backend/modules/`: AI and utility modules.
- `backend/static/`: CSS and JS files.
- `backend/templates/`: HTML templates.
- `uploads/`: Temporary storage for uploaded audio.
- `outputs/`: Storage for generated PDF reports.
