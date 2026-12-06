import os
import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

GEMINI_EMBEDDING = os.environ["GEMINI_EMBEDDING"]
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"

# (tuỳ chọn) map tên model OpenAI → Gemini
MODEL_MAP = {
    "text-embedding-3-small": "gemini-embedding-001",
    "text-embedding-3-large": "gemini-embedding-001",
    "text-embedding-ada-002": "gemini-embedding-001",
}

app = FastAPI(title="gemini-openai-lite-proxy")


@app.get("/")
def root():
    return {"status": "ok"}
    
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/v1/embeddings")
async def embeddings(request: Request):
    body = await request.json()

    # 1) remap model nếu cần
    if body.get("model") in MODEL_MAP:
        body["model"] = MODEL_MAP[body["model"]]

    # 2) gọi endpoint OpenAI-compat của Gemini
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(
            f"{GEMINI_BASE}/embeddings",
            headers={
                "Authorization": f"Bearer {GEMINI_EMBEDDING}",
                "Content-Type": "application/json",
            },
            json=body,
        )

    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=r.text)

    data = r.json()

    # Gemini đôi khi không trả "index" (hoặc SDK parse thành None).
    # Ta luôn gán lại index theo vị trí, và đảm bảo đủ key theo chuẩn OpenAI.
    items = data.get("data", []) or []
    for i, item in enumerate(items):
        if item.get("index") is None:
            item["index"] = i
        item.setdefault("object", "embedding")
        item.setdefault("embedding", [])

    data.setdefault("object", "list")
    data.setdefault("model", body.get("model", ""))
    data.setdefault("usage", {"prompt_tokens": 0, "total_tokens": 0})

    return JSONResponse(data)

# (tuỳ chọn) passthrough luôn chat completions cho đủ bộ
"""
@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(
            f"{GEMINI_BASE}/chat/completions",
            headers={
                "Authorization": f"Bearer {GEMINI_EMBEDDING}",
                "Content-Type": "application/json",
            },
            json=body,
        )
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=r.text)
    return JSONResponse(r.json())
"""