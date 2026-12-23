import runpod
from tts_engine import synthesize


def handler(job):
    inp = job.get("input") or {}
    text = (inp.get("text") or "").strip()
    if not text:
        return {"error": "Missing 'text' in input."}
    try:
        return synthesize(
            text=text,
            language=inp.get("language", "fr"),
            voice_id=inp.get("voice_id", "news_anchor_fr_en"),
            instruct=inp.get("instruct", ""),
        )
    except Exception as exc:
        return {"error": str(exc)}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
