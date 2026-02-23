import os
import subprocess
import ssl
from faster_whisper import WhisperModel
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Fix for SSL certificate errors on macOS
ssl._create_default_https_context = ssl._create_unverified_context

# Load model once at module level to avoid reloading for every request
# Using 'base' model for initial run to get the server up quickly.
# 'large-v3' is better for accuracy but is a 3GB download.
print("Loading Faster-Whisper model (base)...")
try:
    model = WhisperModel("base", device="cpu", compute_type="float32")
    print("Faster-Whisper model loaded.")
except Exception as e:
    print(f"Could not load whisper model: {e}")
    model = None

def convert_to_wav(input_path, duration=30):
    """
    Converts input audio file to 16kHz Mono WAV.
    Optimized: Truncates to 'duration' seconds for maximum speed.
    """
    output_path = os.path.splitext(input_path)[0] + "_processed.wav"
    
    # -t [duration] limits the processing to the first N seconds
    # -af loudnorm,silenceremove: standardizes audio quality
    command = [
        "ffmpeg", "-y",
        "-t", str(duration),
        "-i", input_path,
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,silenceremove=start_periods=1:start_silence=0.1:start_threshold=-50dB",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        output_path
    ]
    
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return output_path
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg conversion failed: {e.stderr.decode()}")
        # Check if output_path was created anyway or return input
        return input_path if not os.path.exists(output_path) else output_path

def transcribe_audio(file_path, language=None):
    """
    Transcribes audio file using Faster-Whisper.
    Optimized: compute_type='int8' for faster inference on CPU.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    
    # Dynamically select device
    device = "cpu"
    compute_type = "int8" # Fastest for CPU
    
    # Reload model with better settings if necessary (cached globally)
    global model
    if model is None:
        try:
            model = WhisperModel("base", device=device, compute_type=compute_type)
        except:
             model = WhisperModel("base", device="cpu", compute_type="float32")

    options = {}
    if language and language != 'auto':
        options["language"] = language

    try:
        # beam_size=1 is much faster than 5 with very minimal accuracy loss for simple speech
        segments, info = model.transcribe(
            file_path, 
            beam_size=1, 
            vad_filter=True,
            **options
        )
        
        text = " ".join([segment.text for segment in segments]).strip()
        logger.info(f"Transcription complete. Language: {info.language}")
        return text
    except Exception as e:
        logger.error(f"Error in transcription: {e}")
        return f"Error: {str(e)}"
