import os
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from tts_engine import synthesize

app = FastAPI(title="VoiceMaker GPU Worker")
WORKER_TOKEN = os.getenv("TTS_BACKEND_TOKEN", "").strip()


class SynthesizeRequest(BaseModel):
    text: str
    language: str = "fr"
    voice_id: str = "news_anchor_fr_en"
    instruct: str = ""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/synthesize")
def run_synthesize(req: SynthesizeRequest, authorization: str | None = Header(default=None)):
    if WORKER_TOKEN:
        expected = f"Bearer {WORKER_TOKEN}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Invalid worker token")
    return synthesize(
        text=req.text,
        language=req.language,
        voice_id=req.voice_id,
        instruct=req.instruct,
    )
