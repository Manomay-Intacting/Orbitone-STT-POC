import os
import tempfile
import logging

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from service import audio_to_text, preprocess_text, extract_site_with_gemini

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Voice Site Lookup POC")


@app.post("/api/process-audio")
async def process_audio(audio: UploadFile = File(...)):
    suffix = os.path.splitext(audio.filename or "")[1] or ".webm"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        contents = await audio.read()
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        transcript = audio_to_text(tmp_path)
        logger.info(f"Transcript: {transcript!r}")

        if not transcript:
            raise HTTPException(status_code=422, detail="No speech detected in audio.")

        preprocessed = preprocess_text(transcript)
        logger.info(f"Preprocessed: {preprocessed!r}")

        extracted = extract_site_with_gemini(preprocessed)
        logger.info(f"Extracted: {extracted}")

        return {
            "transcript": transcript,
            "preprocessed": preprocessed,
            "company": extracted.get("company", ""),
            "suburb": extracted.get("suburb", ""),
            "state": extracted.get("state", ""),
        }

    finally:
        os.unlink(tmp_path)


@app.get("/health")
async def health():
    return {"status": "ok"}


# Serve the frontend at "/" - the index.html file sits alongside this script.
@app.get("/")
async def serve_frontend():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))


app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")