import os
import json
from dotenv import load_dotenv
load_dotenv()

from google import genai
from google.genai import types

cublas_dir = r"C:\Users\Manomay\AppData\Roaming\Python\Python314\site-packages\nvidia\cublas\bin"
cudnn_dir = r"C:\Users\Manomay\AppData\Roaming\Python\Python314\site-packages\nvidia\cudnn\bin"

os.environ["PATH"] = cublas_dir + os.pathsep + cudnn_dir + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel

# --- Gemini config ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
_gemini_client = None

GEMINI_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "company": {
            "type": "string",
            "description": "The company/business name mentioned, with standard capitalization (e.g. 'Coles', 'Walmart', 'Tata Motors'). Empty string if none was said.",
        },
        "suburb": {
            "type": "string",
            "description": "The city, suburb, town, or locality mentioned, anywhere in the world, corrected to its real, standard spelling (e.g. 'Altona' in Australia, 'Bangalore' in India, 'Austin' in the US). Empty string if none was said.",
        },
        "state": {
            "type": "string",
            "description": "The state, province, or larger administrative region mentioned, anywhere in the world, expanded to full name (e.g. 'vic' -> 'Victoria', 'ka' -> 'Karnataka', 'tx' -> 'Texas'). Empty string if none was said.",
        },
    },
    "required": ["company", "suburb", "state"],
}

WHISPER_MODEL_SIZE = "medium"
print(f"Loading Whisper model '{WHISPER_MODEL_SIZE}' on cuda...")
_whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cuda", compute_type="float16")
print("Whisper model loaded.")


def audio_to_text(audio_file_path: str) -> str:
    segments, info = _whisper_model.transcribe(
        audio_file_path, beam_size=5, language='en', vad_filter=True, condition_on_previous_text=False
    )
    print("Detected language '%s' with probability %f" % (info.language, info.language_probability))

    text = ""
    for segment in segments:
        text += segment.text + " "

    return text.strip()


def preprocess_text(raw_transcript: str) -> str:
    return raw_transcript


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


def extract_site_with_gemini(transcript_text: str) -> dict:
    prompt = (
        "A truck driver in Australia said the following voice command, "
        "transcribed from audio (it may contain transcription errors "
        "or mis-heard words):\n\n"
        f'"{transcript_text}"\n\n'
        "Extract the company name, suburb, and state being referred to. "
        "Use your knowledge of real Australian suburbs, states, and "
        "common business/company names to correct likely transcription "
        "errors (e.g. 'alt tona vic toria' is almost certainly 'Altona, "
        "Victoria'). If a field wasn't mentioned at all, return an empty "
        "string for it - do not guess or invent a value that wasn't "
        "implied by the transcript."
    )

    empty_result = {"company": "", "suburb": "", "state": ""}

    try:
        client = _get_gemini_client()
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GEMINI_RESPONSE_SCHEMA,
                temperature=0,
            ),
        )
    except Exception as e:
        print(f"Gemini API call failed: {e}")
        return empty_result

    try:
        result = json.loads(response.text)
    except (json.JSONDecodeError, TypeError):
        print(f"Gemini returned non-JSON or empty response: {response.text!r}")
        return empty_result

    return {
        "company": result.get("company", ""),
        "suburb": result.get("suburb", ""),
        "state": result.get("state", ""),
    }


if __name__ == "__main__":
    audio_file_path = r"C:\Users\Manomay\OneDrive\Desktop\Intacting\STT-POC\recording_3.webm"

    transcript = audio_to_text(audio_file_path)
    print("Transcript:", transcript)

    cleaned = preprocess_text(transcript)
    print("Preprocessed:", cleaned)

    result = extract_site_with_gemini(cleaned)
    print("Extracted parameters:", result)