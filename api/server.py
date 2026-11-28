from mcp_server.tools.power import execute_power_session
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
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel
from config import get_project_root
from orchestrator.agent import SystemAgentOrchestrator
from orchestrator.voice_engine import BilingualVoiceEngine
import os


app = FastAPI(title="Multi Agent Server API", version="1.0.0")
WORKSPACE_DIR = get_project_root() / "workspace"
voice_engine = BilingualVoiceEngine()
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

class TTSRequest(BaseModel):
    text: str

async def event_generator(prompt: str) -> AsyncGenerator[str, None]:
    parts = prompt.strip().split()
    if len(parts) == 3 and parts[0].lower() == "confirm":
        _, action, token = parts
        # pyrefly: ignore[bad-argument-type]
        result = execute_power_session(action=action, confirmation_token=token)
        yield f"data: {json.dumps({'type': 'done', 'result': result})}\n\n"
        return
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


@app.get("/health")
async def health_check():
    docs_dir = "documents"
    doc_count = (
        len([f for f in os.listdir(docs_dir) if os.path.isfile(os.path.join(docs_dir, f))])
        if os.path.exists(docs_dir)
        else 0
    )
    return {
        "status": "healthy",
        "model": "Qwen3.5-4BQ",
        "compute": "GPU",  # or read dynamically from your llama.cpp/torch config
        "rag_docs": doc_count,
    }

# @app.get("/health")
# async def health_check_alias():
#     """Alias for /api/health (some clients poll the bare path)."""
#     return {"status": "healthy", "model": "Qwen3.5-4BQ"}


OPENAI_MODEL_ID = "Qwen3.5-4BQ"


def _openai_model_card() -> dict:
    return {
        "id": OPENAI_MODEL_ID,
        "object": "model",
        "created": 0,
        "owned_by": "local",
    }


@app.get("/v1/models")
async def openai_list_models(request: Request):
    # print(
    #     "[OpenAI-compat] GET /v1/models"
    #     f" origin={request.headers.get('origin', '-')}"
    #     f" referer={request.headers.get('referer', '-')}"
    #     f" ua={request.headers.get('user-agent', '-')}",
    #     flush=True,
    # )
    return {"object": "list", "data": [_openai_model_card()]}


@app.get("/v1/models/{model_id}")
async def openai_get_model(model_id: str):
    if model_id != OPENAI_MODEL_ID:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    return _openai_model_card()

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


@app.post("/api/voice/stt")
async def speech_to_text(audio: UploadFile = File(...)):
    raw_bytes = await audio.read()
    result = await asyncio.to_thread(voice_engine.transcribe_bytes, raw_bytes)
    return {"status": "success", **result}

@app.post("/api/voice/tts")
async def text_to_speech(req: TTSRequest):
    wav_bytes = await asyncio.to_thread(voice_engine.synthesize_wav_bytes, req.text)
    return Response(content=wav_bytes, media_type="audio/wav")


# Backwards-compatible aliases used by visualizer.html and the README.
@app.post("/api/transcribe")
async def transcribe_alias(audio: UploadFile = File(...)):
    return await speech_to_text(audio)


@app.post("/api/speak")
async def speak_alias(req: TTSRequest):
    return await text_to_speech(req)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi Agent Server Backend")
    parser.add_argument("--gpu", action="store_true", default=True, help="Enable full GPU offloading")
    parser.add_argument("--cpu", dest="gpu", action="store_false", help="Force CPU-only mode")
    parser.add_argument("--port", type=int, default=8000, help="Port to run FastAPI server")
    args = parser.parse_args()

    # orchestrator = SystemAgentOrchestrator(use_gpu=args.gpu)
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)