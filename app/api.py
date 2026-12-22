"""FastAPI microservice for Nyaya Setu Image Detection (Web App + Mobile App ready).

Run locally:
    .venv/bin/uvicorn app.api:app --host 0.0.0.0 --port 8000
Interactive docs:
    http://localhost:8000/docs
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.vision_engine import NyayaVisionEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Nyaya Setu Vision API",
    version="1.1.0",
    description="Privacy-first, domain-aware civic & campus grievance image detection (135 labels / 119 unique classes, OOD gate, live demo UI).",
)

# Ready for React 19 / Vite web app & mobile apps
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def demo_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@lru_cache(maxsize=1)
def get_engine() -> NyayaVisionEngine:
    return NyayaVisionEngine()


@app.get("/health")
def health() -> dict:
    eng = get_engine()
    return {
        "status": "ok",
        "backbone": eng.backbone_name,
        "device": eng.device,
        "unique_model_classes": len(eng.class_names),
        "auto_accept_gate": eng.gate,
        "vlm_fallback_provider": eng.vlm.active_provider or "disabled_offline_first",
        "yunet_face_blur_ready": eng.privacy._yunet_available,
    }


@app.get("/labels")
def list_labels(domain: Optional[str] = Query(default=None, description="district or college")) -> dict:
    eng = get_engine()
    labels = eng.manifest["labels"]
    if domain:
        d = domain.lower().strip()
        if d not in ("district", "college"):
            raise HTTPException(status_code=400, detail="domain must be 'district' or 'college'")
        labels = [e for e in labels if e["domain"] == d]
    return {"count": len(labels), "labels": labels}


@app.post("/analyze-image")
async def analyze_image(
    file: UploadFile = File(..., description="Uploaded grievance photo (JPEG/PNG/WebP)"),
    domain: str = Form(default="district", description="Active domain: 'district' or 'college'"),
    category_hint: Optional[str] = Form(default=None, description="Optional category hint for Shield Mode blocklist"),
    text_draft: Optional[str] = Form(default=None, description="Optional citizen text/voice draft for multimodal fusion"),
    timestamp_override: Optional[str] = Form(default=None, description="Optional ISO timestamp YYYY-MM-DD HH:MM:SS"),
    include_blurred_base64: bool = Form(default=False, description="Return privacy-blurred JPEG data URL"),
    allow_vlm_fallback: bool = Form(default=True, description="Allow Tier-2 cloud VLM if env key set and uncertain"),
) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty image upload")
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large (max 15 MB)")
    try:
        eng = get_engine()
        return eng.analyze(
            image_bytes=data,
            domain=domain,
            category_hint=category_hint,
            text_draft=text_draft,
            timestamp_override=timestamp_override,
            include_blurred_base64=include_blurred_base64,
            allow_vlm_fallback=allow_vlm_fallback,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to analyze image: {exc}") from exc
