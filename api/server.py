import asyncio
import argparse
import io
import json
import time 
from typing import AsyncGenerator
import shutil
from pathlib import Path
from fastapi import FastAPI, HTTPException, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from orchestrator.agent import SystemAgentOrchestrator
from voice.stt import transcribe_wav, stt_ready
from voice.tts import synthesize_wav, tts_ready

app = FastAPI(title="Multi Agent Server API", version="1.0.0")
WORKSPACE_DIR = Path(__file__).resolve().parent.parent / "workspace"
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize single shared orchestrator instance (lazy-loads model on first request)
orchestrator = SystemAgentOrchestrator()

class QueryRequest(BaseModel):
    prompt: str

class ConfirmRequest(BaseModel):
    token: str
    action: str

class TelemetryCache:
    def __init__(self, ttl_seconds: float = 5.0):
        self.ttl = ttl_seconds
        self._cache: dict[str, tuple[float, dict]] = {}

    def get(self, key: str) -> dict | None:
        if key in self._cache:
            ts, val = self._cache[key]
            if time.time() - ts < self.ttl:
                return val
            del self._cache[key]
        return None

    def set(self, key: str, value: dict):
        self._cache[key] = (time.time(), value)

cache = TelemetryCache(ttl_seconds=5.0)


async def event_generator(prompt: str) -> AsyncGenerator[str, None]:
    yield f"data: {json.dumps({'type': 'status', 'content': 'Classifying intent...'})}\n\n"
    
    # Check TTL Cache first for simple read-only queries
    cache_key = prompt.strip().lower()
    cached_val = cache.get(cache_key)
    if cached_val:
        yield f"data: {json.dumps({'type': 'cache_hit', 'content': 'Loaded from 0ms cache'})}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'result': cached_val})}\n\n"
        return

    # 1. Intent Classifier Gate
    intent = orchestrator.classifier.classify(prompt)
    yield f"data: {json.dumps({'type': 'intent', 'route': intent.route, 'target': intent.target_agent, 'latency_ms': intent.latency_ms})}\n\n"

    # 2. Execution Routing
    try:
        # Offload heavy/blocking orchestrator calls to async thread
        result = await asyncio.to_thread(asyncio.run, orchestrator.execute_query(prompt))
        
        # Cache idempotent single-tool telemetry
        if intent.route == "DIRECT_MCP_BYPASS" and result.get("status") == "success":
            cache.set(cache_key, result)

        yield f"data: {json.dumps({'type': 'done', 'result': result})}\n\n"

    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

@app.post("/api/query/stream")
async def execute_query_stream(req: QueryRequest):
    return StreamingResponse(
        event_generator(req.prompt),
        media_type="text/event-stream"
    )

@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "model": "Qwen3.5-4BQ"}


@app.get("/health")
async def health_check_alias():
    """Alias for /api/health (some clients poll the bare path)."""
    return {"status": "healthy", "model": "Qwen3.5-4BQ"}

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    file_path = WORKSPACE_DIR / file.filename # type: ignore
    with file_path.open("wb") as buffer:
        import shutil
        shutil.copyfileobj(file.file, buffer)
        
    num_chunks = orchestrator.rag_agent.rag.index_workspace()
    return {
        "status": "success",
        "summary": f"Uploaded '{file.filename}' (Indexed {num_chunks} total chunks)",
        "indexed_chunks": num_chunks
    }



@app.post("/api/clear")
async def clear_chat_memory():
    orchestrator.memory.clear()
    return {"status": "success", "summary": "Memory wiped clean."}


# ---------------------------------------------------------------------------
# Voice I/O endpoints (offline: Vosk STT + Piper TTS, both CPU-only)
# ---------------------------------------------------------------------------

class SpeakRequest(BaseModel):
    text: str


@app.get("/api/voice/status")
async def voice_status():
    return {
        "stt_ready": stt_ready(),
        "tts_ready": tts_ready(),
        "stt_engine": "vosk-small-en-us",
        "tts_engine": "piper-en_US-lessac-medium",
    }


@app.post("/api/transcribe")
async def transcribe_audio(request: Request):
    """Speech-to-text.

    Accepts either a raw 16 kHz mono PCM WAV body (Content-Type audio/wav
    or application/octet-stream) or a multipart form with a `file` field.
    """
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/"):
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing 'file' field in multipart form.")
        wav_bytes = await upload.read()
    else:
        wav_bytes = await request.body()
    if not wav_bytes:
        raise HTTPException(status_code=400, detail="Empty audio payload.")
    try:
        result = await asyncio.to_thread(transcribe_wav, wav_bytes)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "success", "text": result["text"], "duration_s": result["duration_s"]}


@app.post("/api/speak")
async def speak_text(req: SpeakRequest):
    """Text-to-speech: returns 22.05 kHz mono WAV audio for the client to play."""
    try:
        wav_bytes = await asyncio.to_thread(synthesize_wav, req.text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not wav_bytes:
        raise HTTPException(status_code=400, detail="Text is empty.")
    return StreamingResponse(
        io.BytesIO(wav_bytes),
        media_type="audio/wav",
        headers={"Content-Disposition": "inline; filename=speech.wav"},
    )



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi Agent Server Backend")
    parser.add_argument("--gpu", action="store_true", default=True, help="Enable full GPU offloading")
    parser.add_argument("--cpu", dest="gpu", action="store_false", help="Force CPU-only mode")
    parser.add_argument("--port", type=int, default=8000, help="Port to run FastAPI server")
    args = parser.parse_args()

    # orchestrator = SystemAgentOrchestrator(use_gpu=args.gpu)
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)