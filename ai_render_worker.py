"""
ai_render_worker.py
====================
Embedded AI Render Engine — ChatGPT Day/Night Image Conversion.

This module runs INSIDE the monitoring server process (no separate service
needed). It exposes:
  • A FastAPI router (ai_router) that monitor_server.py mounts at /ai-render
  • Background worker threads for ChatGPT image processing
  • Public /health and /queue-status-public endpoints (no auth)
  • Full Azure Blob upload + external callback support

All configuration is read from the project .env via AI_* prefixed variables.
"""

import os
import base64
import uuid
import time
import json
import shutil
import logging
import queue
import requests
import httpx
from threading import Thread, Lock
from datetime import datetime
from typing import Optional, Dict, Any, List
from urllib.parse import urlparse, urlunparse

from fastapi import APIRouter, UploadFile, File, Query, HTTPException
from fastapi.responses import JSONResponse

# ── Logging ──────────────────────────────────────────────────────────────────
logger = logging.getLogger("AI_Render_Worker")

# ── Configuration (from .env, loaded by monitor_server.py at startup) ─────────
USE_CHATGPT: bool = os.getenv("AI_USE_CHATGPT", "false").lower() in {"1", "true", "yes"}
NUM_IMAGES: int = int(os.getenv("AI_NUM_IMAGES", "2"))
if NUM_IMAGES not in (1, 2):
    logger.warning("AI_NUM_IMAGES must be 1 or 2 — defaulting to 2")
    NUM_IMAGES = 2

OPENAI_API_KEY: str = os.getenv("AI_OPENAI_API_KEY", "").strip()
AZURE_STORAGE_CONNECTION_STRING: str = os.getenv("AI_AZURE_STORAGE_CONNECTION_STRING", "").strip('"').strip()
AZURE_CONTAINER_NAME: str = os.getenv("AI_AZURE_CONTAINER_NAME", "ai-images").strip()
CALLBACK_API_URL: str = os.getenv("AI_CALLBACK_API_URL", "").strip()
UPLOAD_API_URL: str = os.getenv("AI_CALLBACK_API_URL", "").strip()  # same endpoint
OUTPUT_DIR: str = os.path.abspath(os.getenv("AI_OUTPUT_DIR", "ai_render_output"))
EXTERNAL_API_KEY: str = os.getenv("API_KEY", "").strip()
USE_EXTERNAL_API_KEY: bool = os.getenv("USE_API_KEY", "false").lower() in {"1", "true", "yes"}
STATUS_API_KEY_HEADER: str = os.getenv("STATUS_API_KEY_HEADER", "ZRealtyServiceApiKey").strip()


def _normalize_fallback_engine_url(raw_url: str) -> str:
    normalized = (raw_url or "").strip().rstrip("/")
    if not normalized:
        return ""

    parsed = urlparse(normalized)
    path = (parsed.path or "").rstrip("/")
    if path.endswith("/ai-render"):
        return normalized

    if path:
        path = f"{path}/ai-render"
    else:
        path = "/ai-render"

    return urlunparse(parsed._replace(path=path))


FALLBACK_AI_RENDER_ENGINE_URL: str = _normalize_fallback_engine_url(
    os.getenv("FALLBACK_AI_RENDER_ENGINE_URL", "http://188.241.62.117:4454/ai-render")
)
FALLBACK_AI_RENDER_ENGINE_API_KEY: str = os.getenv("FALLBACK_AI_RENDER_ENGINE_API_KEY", "9afdd84d26d6c65c4eb6e1289b3ef7196cff46a8d7ac9aaa42ecbd4160efc803").strip()

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── OpenAI client ─────────────────────────────────────────────────────────────
openai_client = None
if USE_CHATGPT:
    if not OPENAI_API_KEY:
        logger.warning("AI_USE_CHATGPT=true but AI_OPENAI_API_KEY is not set — falling back to copy mode")
        USE_CHATGPT = False
    else:
        try:
            from openai import OpenAI
            openai_client = OpenAI(api_key=OPENAI_API_KEY)
            logger.info("✅ ChatGPT / GPT-Image mode ENABLED")
        except ImportError:
            logger.error("openai package not installed. Run: pip install openai")
            USE_CHATGPT = False
else:
    logger.info("ℹ️  ChatGPT mode DISABLED — copy mode active (for testing)")

# ── Job state ─────────────────────────────────────────────────────────────────
ai_queue_lock = Lock()
chatgpt_queue: queue.Queue = queue.Queue()
convert_day_queue: queue.Queue = queue.Queue()
active_chatgpt_jobs: Dict[str, Dict[str, Any]] = {}
active_convert_day_jobs: Dict[str, Dict[str, Any]] = {}

# ── External Forwarding Queue (for Free users and busy fallback) ─────────────
external_forwarding_queue: queue.Queue = queue.Queue()
is_paused: bool = False
is_shutting_down: bool = False


# ── FastAPI Router ─────────────────────────────────────────────────────────────
ai_router = APIRouter(prefix="/ai-render", tags=["AI Render Engine"])

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Fallback Engine check and forwarding
# ─────────────────────────────────────────────────────────────────────────────

def is_local_ai_busy() -> bool:
    """Check if there are any active or queued jobs locally or if queue is not empty."""
    if chatgpt_queue.qsize() > 0 or convert_day_queue.qsize() > 0:
        return True
    with ai_queue_lock:
        chatgpt_processing = sum(1 for j in active_chatgpt_jobs.values() if j.get("status") in ("queued", "processing"))
        convert_day_processing = sum(1 for j in active_convert_day_jobs.values() if j.get("status") in ("queued", "processing"))
    return (chatgpt_processing + convert_day_processing) > 0

async def forward_to_fallback(endpoint: str, project_id: int, gallery_id: int, user_id: int, filename: str, contents: bytes):
    """Forward the file payload to the fallback engine asynchronously."""
    url = f"{FALLBACK_AI_RENDER_ENGINE_URL}/{endpoint}"
    headers = {}
    if FALLBACK_AI_RENDER_ENGINE_API_KEY:
        headers["X-API-Key"] = FALLBACK_AI_RENDER_ENGINE_API_KEY

    files = {"image": (filename, contents, "image/png")}
    data = {
        "ProjectId": str(project_id),
        "Id": str(gallery_id),
        "UserId": str(user_id)
    }

    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(url, params=data, files=files, headers=headers, timeout=60.0)
            return resp
        except Exception as exc:
            logger.error(f"Failed to forward to fallback engine: {exc}")
            return None

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Azure Blob Upload
# ─────────────────────────────────────────────────────────────────────────────

def _upload_to_blob(file_path: str, container: Optional[str] = None) -> Optional[str]:
    """Uploads a file to Azure Blob Storage and returns its public URL."""
    target_container = container or AZURE_CONTAINER_NAME
    if not AZURE_STORAGE_CONNECTION_STRING:
        logger.warning("Azure Storage connection string not set — skipping blob upload")
        return None
    try:
        from azure.storage.blob import BlobServiceClient, ContentSettings
        filename = os.path.basename(file_path)
        with open(file_path, "rb") as f:
            data = f.read()
        svc = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)
        blob = svc.get_blob_client(container=target_container, blob=filename)
        blob.upload_blob(data, overwrite=True, content_settings=ContentSettings(content_type="image/png"))
        url = blob.url
        logger.info(f"☁️  Blob uploaded: {url}")
        return url
    except Exception as exc:
        logger.error(f"Blob upload failed: {exc}")
        return None

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: External API status callback
# ─────────────────────────────────────────────────────────────────────────────

def _send_status(
    project_id: int,
    gallery_id: int,
    user_id: int,
    job_id: str,
    status_text: str,
    step: str,
    progress: int,
    message: str,
    render_type: str = "CHATGPT_DAY_NIGHT",
    image_url: Optional[str] = None,
    details: Optional[Dict] = None,
):
    """Push a status update to the external callback endpoint."""
    if not CALLBACK_API_URL:
        return
    code_map = {"processing": 1, "queued": 1, "completed": 2, "failed": 4, "error": 4}
    payload = {
        "UserId": str(user_id),
        "ProjectId": str(project_id),
        "Id": str(gallery_id),
        "RenderType": render_type,
        "StatusMessage": message,
        "Status": code_map.get(status_text.lower(), 1),
        "JobId": job_id,
        "StatusText": status_text,
        "Step": step,
        "Progress": str(progress),
        "Timestamp": datetime.now().isoformat(),
    }
    if image_url:
        payload["ImageUrl"] = image_url
    if details:
        payload["Details"] = json.dumps(details)
    headers = {}
    if USE_EXTERNAL_API_KEY and EXTERNAL_API_KEY:
        headers[STATUS_API_KEY_HEADER] = EXTERNAL_API_KEY
    try:
        resp = requests.post(
            CALLBACK_API_URL,
            data=payload,
            files={"UploadImage": (None, "")},
            headers=headers or None,
            verify=False,
            timeout=30,
        )
        if resp.status_code not in (200, 201, 202):
            logger.warning(f"Callback returned {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        logger.warning(f"Callback failed for job {job_id}: {exc}")


def _ai_display_type(job_type: str) -> str:
    normalized = (job_type or "").lower()
    if normalized in {"chatgpt_day_night", "convert_day"}:
        return "ai render"
    return normalized or "ai render"

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: ChatGPT image edit
# ─────────────────────────────────────────────────────────────────────────────

def _chatgpt_edit(image_path: str, prompt: str, job_id: str, suffix: str) -> Optional[str]:
    """Calls OpenAI images.edit and saves the result. Returns output path or None."""
    if openai_client is None:
        return None
    try:
        with open(image_path, "rb") as f:
            result = openai_client.images.edit(
                model="gpt-image-1",
                image=[f],
                prompt=prompt,
                quality="high",
            )
        img_bytes = base64.b64decode(result.data[0].b64_json)
        out_path = os.path.join(OUTPUT_DIR, f"{job_id}_{suffix}.png")
        with open(out_path, "wb") as f:
            f.write(img_bytes)
        logger.info(f"GPT image saved → {out_path} ({len(img_bytes):,} bytes)")
        return out_path
    except Exception as exc:
        logger.error(f"ChatGPT edit failed ({suffix}): {exc}")
        return None

# ─────────────────────────────────────────────────────────────────────────────
# BACKGROUND TASK: Day+Night conversion
# ─────────────────────────────────────────────────────────────────────────────

DAY_PROMPT = """
Convert this architectural image to a bright, beautiful DAYTIME scene with natural sunlight.

STRICT PRESERVATION REQUIREMENTS:
- Keep 100% identical geometry, layout, and spatial arrangement
- Preserve ALL existing furniture, props, and decorative items exactly as shown
- Maintain exact same materials, textures, and finishes
- Keep the same camera angle, perspective, and framing
- Do not add or remove any objects

DAYTIME LIGHTING CHANGES:
- Add bright natural daylight streaming through windows
- Create warm, inviting sunlight with realistic shadows
- Enhance ambient lighting to simulate midday sun
- Add subtle sun rays and natural light bounce
- Make the scene feel fresh, bright, and energetic
- Photorealistic architectural visualization quality
"""

NIGHT_PROMPT = """
Convert this architectural image to a cozy, atmospheric NIGHTTIME scene with warm interior lighting.

STRICT PRESERVATION REQUIREMENTS:
- Keep 100% identical geometry, layout, and spatial arrangement
- Preserve ALL existing furniture, props, and decorative items exactly as shown
- Maintain exact same materials, textures, and finishes
- Keep the same camera angle, perspective, and framing
- Do not add or remove any objects

NIGHTTIME LIGHTING CHANGES:
- Add warm, cozy interior lighting (lamps, ceiling lights, ambient lights)
- Create a dark exterior visible through windows (night sky, city lights)
- Add soft, warm glow from light sources
- Create realistic shadows and light pools
- Make the scene feel intimate, cozy, and relaxing
- Add subtle reflections and ambient occlusion
- Photorealistic architectural visualization quality
"""

CONVERT_DAY_PROMPT = DAY_PROMPT  # Same prompt used for convert-day single-image


def _process_day_night_job(job_id: str, project_id: int, gallery_id: int,
                            user_id: int, input_image_path: str):
    """Runs the full day+night ChatGPT pipeline synchronously (called from worker thread)."""
    def _update_job(progress, message, step):
        with ai_queue_lock:
            if job_id in active_chatgpt_jobs:
                active_chatgpt_jobs[job_id].update({
                    "progress": progress, "message": message, "current_step": step
                })

    try:
        logger.info(f"▶️  Day/Night job started: {job_id}")
        _update_job(10, "Initializing AI engine…", "init")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "init", 10,
                     "Initializing AI engine — your image is entering the digital forge.")

        # ── DAY version ───────────────────────────────────────────────────
        _update_job(30, "Phase 1: Sunbreaker — creating daytime version…", "creating_day")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "creating_day_version", 30,
                     "Phase 1: Sunbreaker. Infusing your scene with the brilliance of day.")

        if USE_CHATGPT:
            day_path = _chatgpt_edit(input_image_path, DAY_PROMPT, job_id, "day")
        else:
            day_path = os.path.join(OUTPUT_DIR, f"{job_id}_day.png")
            shutil.copy2(input_image_path, day_path)

        if not day_path:
            raise ValueError("Day version generation failed")

        # ── NIGHT version ─────────────────────────────────────────────────
        _update_job(60, "Phase 2: Moonweaver — draping scene in atmospheric night…", "creating_night")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "creating_night_version", 60,
                     "Phase 2: Moonweaver. Draping your world in atmospheric night.")

        if NUM_IMAGES >= 2:
            if USE_CHATGPT:
                night_path = _chatgpt_edit(input_image_path, NIGHT_PROMPT, job_id, "night")
            else:
                night_path = os.path.join(OUTPUT_DIR, f"{job_id}_night.png")
                shutil.copy2(input_image_path, night_path)
        else:
            night_path = None

        # ── Upload to Azure Blob ──────────────────────────────────────────
        _update_job(80, "Uploading to storage…", "uploading")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "uploading", 80,
                     "Preserving the magic. Uploading your dual-reality renders.")

        day_url = _upload_to_blob(day_path) if day_path else None
        night_url = _upload_to_blob(night_path) if night_path else None

        if not day_url:
            raise ValueError("Day image blob upload failed — check Azure connection string")

        # ── Final callback ────────────────────────────────────────────────
        details = {"day_url": day_url, "night_url": night_url}
        _send_status(project_id, gallery_id, user_id, job_id,
                     "completed", "completed", 100,
                     "Realms synchronized. Your Day & Night transformation is complete.",
                     image_url=day_url, details=details)

        with ai_queue_lock:
            if job_id in active_chatgpt_jobs:
                active_chatgpt_jobs[job_id].update({
                    "status": "completed",
                    "progress": 100,
                    "message": "Realms synchronized. Your Day & Night transformation is complete.",
                    "current_step": "completed",
                    "completed_at": datetime.now().isoformat(),
                    "day_url": day_url,
                    "night_url": night_url,
                    "details": {
                        "day_url": day_url,
                        "night_url": night_url,
                    },
                })
        logger.info(f"✅ Day/Night job complete: {job_id} — day={day_url} night={night_url}")

    except Exception as exc:
        logger.error(f"❌ Day/Night job failed: {job_id} — {exc}")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "failed", "error", 0, f"Conversion failed: {exc}")
        with ai_queue_lock:
            if job_id in active_chatgpt_jobs:
                active_chatgpt_jobs[job_id].update({
                    "status": "failed",
                    "failed_at": datetime.now().isoformat(),
                    "error": str(exc),
                })


def _process_convert_day_job(job_id: str, project_id: int, gallery_id: int,
                              user_id: int, input_image_path: str):
    """Runs the convert-day only pipeline synchronously (called from worker thread)."""
    def _update_job(progress, message, step):
        with ai_queue_lock:
            if job_id in active_convert_day_jobs:
                active_convert_day_jobs[job_id].update({
                    "progress": progress, "message": message, "current_step": step
                })

    try:
        logger.info(f"▶️  Convert-Day job started: {job_id}")
        _update_job(15, "Summoning the AI Engine. Your image is entering the digital forge.", "init")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "Summoning the AI Engine", 15,
                     "Summoning the AI Engine. Your image is entering the digital forge.",
                     render_type="CHATGPT_CONVERT_DAY")

        _update_job(45, "Weaving light and shadow. AI is reimagining your scene.", "generating")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "Weaving light and shadow", 45,
                     "Weaving light and shadow. Our AI is reimagining your scene with magical detail.",
                     render_type="CHATGPT_CONVERT_DAY")

        if USE_CHATGPT:
            day_path = _chatgpt_edit(input_image_path, CONVERT_DAY_PROMPT, job_id, "day")
        else:
            day_path = os.path.join(OUTPUT_DIR, f"{job_id}_day.png")
            shutil.copy2(input_image_path, day_path)

        if not day_path:
            raise ValueError("Day image generation failed")

        _update_job(80, "Uploading to storage…", "uploading")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "Uploading", 80,
                     "Finalizing your masterpiece. Uploading to the cloud.",
                     render_type="CHATGPT_CONVERT_DAY")

        day_url = _upload_to_blob(day_path)
        if not day_url:
            raise ValueError("Blob upload failed — check Azure connection string")

        _send_status(project_id, gallery_id, user_id, job_id,
                     "completed", "completed", 100,
                     "Your daytime conversion is complete!",
                     render_type="CHATGPT_CONVERT_DAY",
                     image_url=day_url)

        with ai_queue_lock:
            if job_id in active_convert_day_jobs:
                active_convert_day_jobs[job_id].update({
                    "status": "completed",
                    "progress": 100,
                    "message": "Your daytime conversion is complete!",
                    "current_step": "completed",
                    "completed_at": datetime.now().isoformat(),
                    "day_url": day_url,
                    "details": {
                        "image_url": day_url,
                    },
                })
        logger.info(f"✅ Convert-Day job complete: {job_id} — {day_url}")

    except Exception as exc:
        logger.error(f"❌ Convert-Day job failed: {job_id} — {exc}")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "failed", "error", 0, f"Convert-Day failed: {exc}",
                     render_type="CHATGPT_CONVERT_DAY")
        with ai_queue_lock:
            if job_id in active_convert_day_jobs:
                active_convert_day_jobs[job_id].update({
                    "status": "failed",
                    "failed_at": datetime.now().isoformat(),
                    "error": str(exc),
                })


# ─────────────────────────────────────────────────────────────────────────────
# WORKER THREADS
# ─────────────────────────────────────────────────────────────────────────────

def _chatgpt_worker_thread():
    logger.info("🚀 ChatGPT Day/Night Queue Worker started")
    while not is_shutting_down:
        if is_paused:
            time.sleep(1)
            continue
        try:
            job = chatgpt_queue.get(timeout=1)
        except queue.Empty:
            continue
        try:
            with ai_queue_lock:
                jid = job["job_id"]
                if jid in active_chatgpt_jobs:
                    active_chatgpt_jobs[jid]["status"] = "processing"
                    active_chatgpt_jobs[jid]["started_at"] = datetime.now().isoformat()
            _process_day_night_job(
                job["job_id"], job["project_id"],
                job["gallery_id"], job["user_id"],
                job["input_image_path"],
            )
        except Exception as exc:
            logger.error(f"ChatGPT worker error: {exc}")
        finally:
            try:
                chatgpt_queue.task_done()
            except Exception:
                pass


def _convert_day_worker_thread():
    logger.info("🚀 Convert-Day Queue Worker started")
    while not is_shutting_down:
        if is_paused:
            time.sleep(1)
            continue
        try:
            job = convert_day_queue.get(timeout=1)
        except queue.Empty:
            continue
        try:
            with ai_queue_lock:
                jid = job["job_id"]
                if jid in active_convert_day_jobs:
                    active_convert_day_jobs[jid]["status"] = "processing"
                    active_convert_day_jobs[jid]["started_at"] = datetime.now().isoformat()
            _process_convert_day_job(
                job["job_id"], job["project_id"],
                job["gallery_id"], job["user_id"],
                job["input_image_path"],
            )
        except Exception as exc:

            logger.error(f"Convert-Day worker error: {exc}")
        finally:
            try:
                convert_day_queue.task_done()
            except Exception:
                pass


def start_workers():
    """Call this once at monitor startup to spin up background threads."""
    t1 = Thread(target=_chatgpt_worker_thread, daemon=True, name="chatgpt_worker")
    t2 = Thread(target=_convert_day_worker_thread, daemon=True, name="convert_day_worker")
    t1.start()
    t2.start()
    
    t3 = Thread(target=_external_forwarding_worker_thread, daemon=True, name="external_forwarding_worker")
    t3.start()
    
    logger.info(f"AI Render workers started — mode={'ChatGPT' if USE_CHATGPT else 'COPY'}, images={NUM_IMAGES}")


def _external_forwarding_worker_thread():
    """Background worker that retries forwarding jobs to the external AI engine."""
    logger.info("🚀 External AI Forwarding Worker started")
    while not is_shutting_down:
        try:
            job = external_forwarding_queue.get(timeout=1)
        except queue.Empty:
            continue
            
        job_id = job["job_id"]
        endpoint = job["endpoint"]
        input_path = job["input_path"]
        
        success = False
        while not success and not is_shutting_down:
            try:
                with open(input_path, "rb") as f:
                    contents = f.read()
                
                # Check status and update log
                with ai_queue_lock:
                    target_dict = active_chatgpt_jobs if job["type"] == "chatgpt_day_night" else active_convert_day_jobs
                    if job_id in target_dict:
                        target_dict[job_id]["message"] = f"Attempting to forward to External Engine ({FALLBACK_AI_RENDER_ENGINE_URL})..."
                
                url = f"{FALLBACK_AI_RENDER_ENGINE_URL}/{endpoint}"
                headers = {}
                if FALLBACK_AI_RENDER_ENGINE_API_KEY:
                    headers["X-API-Key"] = FALLBACK_AI_RENDER_ENGINE_API_KEY

                files = {"image": (job["filename"], contents, "image/png")}
                params = {
                    "ProjectId": str(job["project_id"]),
                    "Id": str(job["gallery_id"]),
                    "UserId": str(job["user_id"]),
                    "PlanId": str(job.get("plan_id", 1)),
                    "PlanName": job.get("plan_name", "Free")
                }

                logger.info(f"Retrying forward for job {job_id} to {url}")
                resp = requests.post(url, params=params, files=files, headers=headers, timeout=60.0)
                
                if resp.status_code in (200, 202):
                    logger.info(f"✅ Successfully forwarded job {job_id} to external engine.")
                    with ai_queue_lock:
                        target_dict = active_chatgpt_jobs if job["type"] == "chatgpt_day_night" else active_convert_day_jobs
                        if job_id in target_dict:
                            target_dict[job_id].update({
                                "status": "forwarded",
                                "message": "Successfully forwarded to External AI engine. Waiting for final results.",
                                "current_step": "forwarded",
                                "external_job_id": resp.json().get("job_id")
                            })
                    success = True
                else:
                    logger.warning(f"External engine returned {resp.status_code} for job {job_id}. Retrying in 30s...")
                    with ai_queue_lock:
                        target_dict = active_chatgpt_jobs if job["type"] == "chatgpt_day_night" else active_convert_day_jobs
                        if job_id in target_dict:
                            target_dict[job_id]["message"] = f"External engine busy/error ({resp.status_code}). Retrying..."
                    time.sleep(30)
                    
            except Exception as exc:
                logger.warning(f"External engine offline or connection error for job {job_id}: {exc}. Retrying in 30s...")
                with ai_queue_lock:
                    target_dict = active_chatgpt_jobs if job["type"] == "chatgpt_day_night" else active_convert_day_jobs
                    if job_id in target_dict:
                        target_dict[job_id]["message"] = "External engine offline. Waiting for engine to come online..."
                time.sleep(30)
        
        external_forwarding_queue.task_done()




# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC STATUS HELPERS (used by monitor_server.py /ai-render-status endpoint)
def get_all_jobs_snapshot() -> List[Dict[str, Any]]:
    with ai_queue_lock:
        chatgpt_jobs = [
            {"job_id": jid, "type": "chatgpt_day_night", "display_type": _ai_display_type("chatgpt_day_night"), **info}
            for jid, info in active_chatgpt_jobs.items()
        ]
        convert_jobs = [
            {"job_id": jid, "type": "convert_day", "display_type": _ai_display_type("convert_day"), **info}
            for jid, info in active_convert_day_jobs.items()
        ]
    return chatgpt_jobs + convert_jobs


def get_queue_size() -> int:
    return chatgpt_queue.qsize() + convert_day_queue.qsize()


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@ai_router.get("/health")
def ai_health():
    """Public liveness probe — no auth required."""
    with ai_queue_lock:
        total_jobs = len(active_chatgpt_jobs) + len(active_convert_day_jobs)
    return {
        "status": "ok",
        "is_paused": is_paused,
        "use_chatgpt": USE_CHATGPT,
        "num_images": NUM_IMAGES,
        "queue_size": get_queue_size(),
        "active_jobs": total_jobs,
    }


@ai_router.get("/queue-status-public")
def ai_queue_status_public():
    """Public queue status — no auth required (used by AiRenderEngineMonitor)."""
    jobs = get_all_jobs_snapshot()
    return JSONResponse({
        "queue_size": get_queue_size(),
        "active_jobs_count": len(jobs),
        "is_paused": is_paused,
        "jobs": jobs,
    })


@ai_router.get("/queue-status")
def ai_queue_status():
    """Full queue status (same as public endpoint — auth handled at monitor level)."""
    return ai_queue_status_public()


@ai_router.get("/job-status/{job_id}")
def ai_job_status(job_id: str):
    """Get status of a specific day/night or convert-day job."""
    with ai_queue_lock:
        job = active_chatgpt_jobs.get(job_id) or active_convert_day_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"AI job {job_id} not found")
    return {"job_id": job_id, **job}


@ai_router.post("/admin/toggle-pause")
def ai_toggle_pause():
    """Toggle the global pause flag for all AI workers."""
    global is_paused
    with ai_queue_lock:
        is_paused = not is_paused
    state = "PAUSED" if is_paused else "ACTIVE"
    logger.info(f"AI workers state: {state}")
    return {"status": "ok", "is_paused": is_paused, "message": f"AI Engine is now {state}"}


@ai_router.post("/convert-day/")
async def convert_day(
    project_id: int = Query(..., alias="ProjectId"),
    gallery_id: int = Query(..., alias="Id"),
    user_id: int = Query(0, alias="UserId"),
    plan_id: int = Query(1, alias="PlanId"),
    plan_name: str = Query("Free", alias="PlanName"),
    image: UploadFile = File(..., description="PNG image to convert to daytime"),
):
    """
    Convert a PNG image to a DAYTIME version using ChatGPT GPT-Image.

    - Accepts a PNG upload (max 20 MB)
    - Queues the job and returns immediately with job_id
    - Background worker calls OpenAI, uploads to Azure Blob, and sends
      status callbacks to the external API
    """
    if not image.filename.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Only PNG files accepted")

    contents = await image.read()
    if len(contents) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large — max 20 MB")

    # Routing Logic:
    # Free users (PlanId 1) -> Always External AI (if available)
    # Pro/Pro Plus users (PlanId 2, 3) -> Always Local AI
    
    if plan_id == 1 and FALLBACK_AI_RENDER_ENGINE_URL:
        logger.info(f"Free user detected ({plan_name}). Routing to External AI Queue.")
        
        job_id = str(uuid.uuid4())
        input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
        with open(input_path, "wb") as f:
            f.write(contents)

        with ai_queue_lock:
            active_convert_day_jobs[job_id] = {
                "status": "waiting_for_engine",
                "display_type": _ai_display_type("convert_day"),
                "project_id": project_id,
                "gallery_id": gallery_id,
                "user_id": user_id,
                "plan_id": plan_id,
                "plan_name": plan_name,
                "subscription": f"{plan_name} (ID: {plan_id})",
                "queued_at": datetime.now().isoformat(),
                "progress": 5,
                "message": "Queued: Waiting for External AI engine availability…",
                "current_step": "waiting_for_engine",
                "details": {"routing": "external_queue"},
            }

        external_forwarding_queue.put({
            "job_id": job_id,
            "endpoint": "convert-day/",
            "project_id": project_id,
            "gallery_id": gallery_id,
            "user_id": user_id,
            "filename": image.filename,
            "input_path": input_path,
            "type": "convert_day"
        })
        
        return JSONResponse(status_code=202, content={
            "success": True,
            "message": "Job queued for external AI engine. Waiting for engine availability.",
            "job_id": job_id,
            "status": "waiting_for_engine"
        })


    elif plan_id in [2, 3] or plan_id > 3:
        logger.info(f"Premium user detected ({plan_name}). Routing to Local ChatGPT AI.")
        # We don't forward premium users unless we absolutely must (though user said Pro/ProPlus use local)
    elif is_local_ai_busy() and FALLBACK_AI_RENDER_ENGINE_URL:
        logger.info(f"Local AI busy. Forwarding job to fallback.")
        resp = await forward_to_fallback("convert-day/", project_id, gallery_id, user_id, image.filename, contents)
        if resp is not None and resp.status_code in [200, 202]:
            try:
                return JSONResponse(status_code=resp.status_code, content=resp.json())
            except Exception:
                pass

    job_id = str(uuid.uuid4())
    input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
    with open(input_path, "wb") as f:
        f.write(contents)

    with ai_queue_lock:
        active_convert_day_jobs[job_id] = {
            "status": "queued",
            "display_type": _ai_display_type("convert_day"),
            "project_id": project_id,
            "gallery_id": gallery_id,
            "user_id": user_id,
            "plan_id": plan_id,
            "plan_name": plan_name,
            "subscription": f"{plan_name} (ID: {plan_id})",
            "queued_at": datetime.now().isoformat(),
            "progress": 0,
            "message": "Queued, waiting for AI worker…",
            "current_step": "queued",
            "details": {},
        }

    convert_day_queue.put({
        "job_id": job_id,
        "project_id": project_id,
        "gallery_id": gallery_id,
        "user_id": user_id,
        "plan_id": plan_id,
        "plan_name": plan_name,
        "input_image_path": input_path,
    })

    logger.info(f"Convert-Day queued: {job_id} (ProjectId={project_id}, Id={gallery_id})")
    return JSONResponse(status_code=202, content={
        "success": True,
        "message": "Your convert-day request has been accepted. Processing will begin shortly.",
        "job_id": job_id,
        "status": "queued",
        "project_id": project_id,
        "gallery_id": gallery_id,
        "user_id": user_id,
        "queue_position": convert_day_queue.qsize(),
    })


@ai_router.post("/convert-day-night/")
async def convert_day_night(
    project_id: int = Query(..., alias="ProjectId"),
    gallery_id: int = Query(..., alias="Id"),
    user_id: int = Query(0, alias="UserId"),
    plan_id: int = Query(1, alias="PlanId"),
    plan_name: str = Query("Free", alias="PlanName"),
    image: UploadFile = File(..., description="PNG image to convert to day AND night"),
):
    """
    Convert a PNG image to both DAYTIME and NIGHTTIME versions using ChatGPT.

    - Accepts a PNG upload (max 20 MB)
    - Queues the job and returns immediately with job_id
    - Background worker generates day + night images, uploads to Azure Blob,
      and sends callbacks with day_url and night_url in the details payload
    """
    if not image.filename.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Only PNG files accepted")

    contents = await image.read()
    if len(contents) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large — max 20 MB")

    # Routing Logic (Same as convert-day)
    if plan_id == 1 and FALLBACK_AI_RENDER_ENGINE_URL:
        logger.info(f"Free user detected ({plan_name}). Routing to External AI Queue.")
        
        job_id = str(uuid.uuid4())
        input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
        with open(input_path, "wb") as f:
            f.write(contents)

        with ai_queue_lock:
            active_chatgpt_jobs[job_id] = {
                "status": "waiting_for_engine",
                "display_type": _ai_display_type("chatgpt_day_night"),
                "project_id": project_id,
                "gallery_id": gallery_id,
                "user_id": user_id,
                "plan_id": plan_id,
                "plan_name": plan_name,
                "subscription": f"{plan_name} (ID: {plan_id})",
                "queued_at": datetime.now().isoformat(),
                "progress": 5,
                "message": "Queued: Waiting for External AI engine availability…",
                "current_step": "waiting_for_engine",
                "details": {"routing": "external_queue"},
            }

        external_forwarding_queue.put({
            "job_id": job_id,
            "endpoint": "convert-day-night/",
            "project_id": project_id,
            "gallery_id": gallery_id,
            "user_id": user_id,
            "filename": image.filename,
            "input_path": input_path,
            "type": "chatgpt_day_night"
        })
        
        return JSONResponse(status_code=202, content={
            "success": True,
            "message": "Job queued for external AI engine. Waiting for engine availability.",
            "job_id": job_id,
            "status": "waiting_for_engine"
        })


    elif plan_id in [2, 3] or plan_id > 3:
        logger.info(f"Premium user detected ({plan_name}). Routing to Local ChatGPT AI.")
    elif is_local_ai_busy() and FALLBACK_AI_RENDER_ENGINE_URL:
        logger.info(f"Local AI busy. Forwarding job to fallback.")
        resp = await forward_to_fallback("convert-day-night/", project_id, gallery_id, user_id, image.filename, contents)
        if resp is not None and resp.status_code in [200, 202]:
            try:
                return JSONResponse(status_code=resp.status_code, content=resp.json())
            except Exception:
                pass

    job_id = str(uuid.uuid4())
    input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
    with open(input_path, "wb") as f:
        f.write(contents)

    with ai_queue_lock:
        active_chatgpt_jobs[job_id] = {
            "status": "queued",
            "display_type": _ai_display_type("chatgpt_day_night"),
            "project_id": project_id,
            "gallery_id": gallery_id,
            "user_id": user_id,
            "plan_id": plan_id,
            "plan_name": plan_name,
            "subscription": f"{plan_name} (ID: {plan_id})",
            "queued_at": datetime.now().isoformat(),
            "progress": 0,
            "message": "Queued, waiting for AI worker…",
            "current_step": "queued",
            "details": {},
        }

    chatgpt_queue.put({
        "job_id": job_id,
        "project_id": project_id,
        "gallery_id": gallery_id,
        "user_id": user_id,
        "plan_id": plan_id,
        "plan_name": plan_name,
        "input_image_path": input_path,
    })

    logger.info(f"Day/Night queued: {job_id} (ProjectId={project_id}, Id={gallery_id})")
    return JSONResponse(status_code=202, content={
        "success": True,
        "message": "Your Day & Night conversion request has been accepted.",
        "job_id": job_id,
        "status": "queued",
        "project_id": project_id,
        "gallery_id": gallery_id,
        "user_id": user_id,
        "queue_position": chatgpt_queue.qsize(),
    })
