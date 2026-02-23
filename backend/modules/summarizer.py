from transformers import pipeline

# Initialize the summarization pipeline
# Using distilbart-cnn-12-6 for good performance/size ratio
print("Loading Summarization model...")
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
print("Summarization model loaded.")

def summarize_text(text):
    """
    Summarizes the given text using a Transformer model.
    """
    if not text:
        return "No text provided to summarize."
    
    # Chunking might be needed for very long texts, but for this demo we'll keep it simple.
    # The model has a max input length (usually 1024 tokens).
    
    # Simple truncation for safety if text is too long (naive approach)
    max_input_length = 1024 * 3 # Rough char count approximation
    input_text = text[:max_input_length]
    
    try:
        # Generate summary
        # max_length: max length of the summary
        # min_length: min length of the summary
        summary_output = summarizer(input_text, max_length=150, min_length=30, do_sample=False)
        return summary_output[0]['summary_text']
    except Exception as e:
        print(f"Summarization error: {e}")
        return "Error generating summary."
