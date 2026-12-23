import base64
import os
import re
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

_QWEN_MODEL = None
_WOLOF_BUNDLE = None
_MMS_CACHE: dict[str, tuple] = {}

MMS_LANGUAGE_MODELS = {
    "ff": "facebook/mms-tts-ful",
    "yo": "facebook/mms-tts-yor",
    "sw": "facebook/mms-tts-swh",
    "ln": "khof312/mms-tts-lin",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16 if DEVICE == "cuda" else torch.float32


def chunk_text(text: str, max_chars: int = 380) -> list[str]:
    """Split long news articles into clean sentence/paragraph chunks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        sentences = re.split(r"(?<=[.!?…])\s+", para)
        current = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) + 1 <= max_chars:
                current = f"{current} {sent}".strip()
            else:
                if current:
                    chunks.append(current)
                if len(sent) <= max_chars:
                    current = sent
                else:
                    words = sent.split()
                    buf = ""
                    for w in words:
                        if len(buf) + len(w) + 1 <= max_chars:
                            buf = f"{buf} {w}".strip()
                        else:
                            if buf:
                                chunks.append(buf)
                            buf = w
                    current = buf
        if current:
            chunks.append(current)
    return chunks or [text.strip()[:max_chars]]


def _load_qwen_tts():
    global _QWEN_MODEL
    if _QWEN_MODEL is None:
        from qwen_tts import Qwen3TTSModel
        model_id = os.getenv("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
        _QWEN_MODEL = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=DEVICE,
            dtype=DTYPE,
        )
    return _QWEN_MODEL


def _load_wolof_tts():
    global _WOLOF_BUNDLE
    if _WOLOF_BUNDLE is None:
        from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor
        model_id = os.getenv("WOLOF_TTS_MODEL", "bilalfaye/speecht5_tts-wolof")
        processor = SpeechT5Processor.from_pretrained(model_id)
        model = SpeechT5ForTextToSpeech.from_pretrained(model_id).to(DEVICE)
        vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(DEVICE)
        gen = torch.Generator().manual_seed(42)
        speaker_emb = torch.randn((1, 512), generator=gen)
        speaker_emb = speaker_emb / speaker_emb.norm(dim=-1, keepdim=True)
        speaker_emb = speaker_emb.to(DEVICE)
        _WOLOF_BUNDLE = (processor, model, vocoder, speaker_emb, model_id)
    return _WOLOF_BUNDLE


def _load_mms_vits(lang_code: str):
    model_id = MMS_LANGUAGE_MODELS[lang_code]
    if model_id not in _MMS_CACHE:
        from transformers import AutoTokenizer, VitsModel
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = VitsModel.from_pretrained(model_id).to(DEVICE)
        _MMS_CACHE[model_id] = (tokenizer, model, model_id)
    return _MMS_CACHE[model_id]


def _encode_mp3_loudnorm(wav_samples: np.ndarray, sample_rate: int) -> tuple[bytes, float]:
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "raw.wav"
        mp3_path = Path(tmpdir) / "out.mp3"
        sf.write(str(wav_path), wav_samples, sample_rate)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(wav_path),
                "-af",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "128k",
                str(mp3_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        duration = round(len(wav_samples) / float(sample_rate), 2)
        return mp3_path.read_bytes(), duration


def synthesize(
    *,
    text: str,
    language: str = "fr",
    voice_id: str = "news_anchor_fr_en",
    instruct: str = "",
) -> dict:
    """Synthesize FR, EN, WO, FF, YO, SW, or LN text into loudness-normalized MP3 (base64)."""
    lang = (language or "fr").lower().strip()
    chunks = chunk_text(text)

    if lang in MMS_LANGUAGE_MODELS:
        tokenizer, model, model_id = _load_mms_vits(lang)
        sr = int(getattr(model.config, "sampling_rate", 16000))
        pause = np.zeros(int(sr * 0.25), dtype=np.float32)
        parts: list[np.ndarray] = []
        with torch.inference_mode():
            for chunk in chunks:
                inputs = tokenizer(chunk, return_tensors="pt").to(DEVICE)
                waveform = model(**inputs).waveform
                parts.append(waveform.squeeze().detach().cpu().numpy().astype(np.float32))
                parts.append(pause)
        full_wav = np.concatenate(parts) if parts else np.zeros(sr, dtype=np.float32)
        mp3_bytes, duration = _encode_mp3_loudnorm(full_wav, sr)
        return {
            "audio_base64": base64.b64encode(mp3_bytes).decode("ascii"),
            "duration_seconds": duration,
            "model_used": model_id,
            "language": lang,
        }

    if lang == "wo":
        processor, model, vocoder, speaker_emb, model_id = _load_wolof_tts()
        sr = 16000
        pause = np.zeros(int(sr * 0.25), dtype=np.float32)
        parts = []
        with torch.inference_mode():
            for chunk in chunks:
                inputs = processor(text=chunk, return_tensors="pt").to(DEVICE)
                speech = model.generate_speech(inputs["input_ids"], speaker_emb, vocoder=vocoder)
                parts.append(speech.detach().cpu().numpy().astype(np.float32))
                parts.append(pause)
        full_wav = np.concatenate(parts) if parts else np.zeros(sr, dtype=np.float32)
        mp3_bytes, duration = _encode_mp3_loudnorm(full_wav, sr)
        return {
            "audio_base64": base64.b64encode(mp3_bytes).decode("ascii"),
            "duration_seconds": duration,
            "model_used": model_id,
            "language": "wo",
        }

    # French or English via Qwen3-TTS-12Hz-1.7B-CustomVoice
    qwen = _load_qwen_tts()
    lang_name = "English" if lang == "en" else "French"
    speaker = "Ryan" if voice_id == "news_anchor_fr_en" else "Serena"
    style = instruct or "Speak clearly with a calm, authoritative news broadcast tone."

    parts = []
    sr = 24000
    with torch.inference_mode():
        for chunk in chunks:
            wavs, sr = qwen.generate_custom_voice(
                text=chunk,
                language=lang_name,
                speaker=speaker,
                instruct=style,
            )
            wav_arr = np.asarray(wavs[0], dtype=np.float32)
            parts.append(wav_arr)
            parts.append(np.zeros(int(sr * 0.25), dtype=np.float32))

    full_wav = np.concatenate(parts) if parts else np.zeros(sr, dtype=np.float32)
    mp3_bytes, duration = _encode_mp3_loudnorm(full_wav, sr)
    return {
        "audio_base64": base64.b64encode(mp3_bytes).decode("ascii"),
        "duration_seconds": duration,
        "model_used": os.getenv("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"),
        "language": lang,
    }
