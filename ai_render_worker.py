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
import math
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

# --- Shared Services ---
from app.services.lock_manager import render_lock_manager
from app.services.ai_queue_intelligence import ai_queue_intelligence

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
CALLBACK_API_URL: str = (
    os.getenv("AI_CALLBACK_API_URL", "").strip()
    or os.getenv("UPLOAD_API_URL", "").strip()
    or os.getenv("VIDEO_UPLOAD_API_URL", "").strip()
)
UPLOAD_API_URL: str = os.getenv("UPLOAD_API_URL", "").strip()
VIDEO_UPLOAD_API_URL: str = os.getenv("VIDEO_UPLOAD_API_URL", "").strip()
OUTPUT_DIR: str = os.path.abspath(os.getenv("AI_OUTPUT_DIR", "ai_render_output"))
EXTERNAL_API_KEY: str = os.getenv("API_KEY", "").strip()
USE_EXTERNAL_API_KEY: bool = os.getenv("USE_API_KEY", "false").lower() in {"1", "true", "yes"}
STATUS_API_KEY_HEADER: str = os.getenv("STATUS_API_KEY_HEADER", "ZRealtyServiceApiKey").strip()

# Internal monitor status-update endpoint.
# ai_render_worker posts here instead of directly to the customer API,
# so the monitor is the single sender and "Access granted" is never doubled.
MONITOR_PORT: int = int(os.getenv("MONITOR_PORT", "8000"))
MONITOR_STATUS_URL: str = os.getenv(
    "MONITOR_STATUS_URL",
    f"http://localhost:{MONITOR_PORT}/api/status-update"
)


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


def _plan_engine_mode(plan_id: int) -> str:
    """
    Returns the preferred AI routing mode for a plan.
    Supported values: external, local, auto.
    """
    raw = (
        os.getenv(f"AI_PLAN_{plan_id}_ENGINE", "").strip()
        or os.getenv(f"PLAN_{plan_id}_ENGINE", "").strip()
    ).lower()
    if raw in {"external", "local", "auto"}:
        return raw
    return "external" if plan_id == 1 else "local"


def _plan_priority_value(plan_id: int) -> int:
    """
    Converts a plan priority name from .env into a numeric queue priority.
    high -> 1, medium -> 2, low -> 3
    """
    raw = (
        os.getenv(f"AI_PLAN_{plan_id}_PRIORITY", "").strip()
        or os.getenv(f"PLAN_{plan_id}_PRIORITY", "").strip()
    ).lower()
    if raw in {"high", "highest", "1"}:
        return 1
    if raw in {"medium", "med", "2"}:
        return 2
    if raw in {"low", "lowest", "3"}:
        return 3
    return 1 if plan_id == 3 else 2 if plan_id == 2 else 3


# ── Fallback AI Engines (for forwarding) ──────────────────────────────────────
def load_fallback_engines() -> List[Dict[str, str]]:
    engines = []
    # 1. Check indexed ENGINE_N_AI_URL / ENGINE_N_URL
    import re
    indexed_indices = set()
    for key in os.environ.keys():
        match = re.match(r"^ENGINE_(\d+)_(AI_URL|URL|4K_URL)$", key)
        if match:
            indexed_indices.add(int(match.group(1)))
    
    for idx in sorted(list(indexed_indices)):
        url_ai = os.getenv(f"ENGINE_{idx}_AI_URL", "").strip()
        url_4k = (os.getenv(f"ENGINE_{idx}_4K_URL") or os.getenv(f"ENGINE_{idx}_URL", "")).strip()
        key_ai = os.getenv(f"ENGINE_{idx}_AI_KEY", "").strip()
        key_4k = (os.getenv(f"ENGINE_{idx}_4K_KEY") or os.getenv(f"ENGINE_{idx}_API_KEY", "")).strip()

        if not url_ai and url_4k:
            url_ai = _normalize_fallback_engine_url(url_4k)
            if not key_ai:
                key_ai = key_4k

        if url_ai:
            engines.append({
                "url": _normalize_fallback_engine_url(url_ai),
                "api_key": key_ai or key_4k,
                "name": os.getenv(f"ENGINE_{idx}_NAME", f"Engine {idx}")
            })
            
    # 2. Add static legacy fallback if not already present
    legacy_url = os.getenv("FALLBACK_AI_RENDER_ENGINE_URL", "").strip()
    if legacy_url:
        norm_legacy = _normalize_fallback_engine_url(legacy_url)
        if not any(e["url"] == norm_legacy for e in engines):
            engines.append({
                "url": norm_legacy,
                "api_key": os.getenv("FALLBACK_AI_RENDER_ENGINE_API_KEY", "").strip() or os.getenv("ENGINE_1_API_KEY", "").strip(),
                "name": "Legacy Fallback"
            })
            
    return engines

FALLBACK_AI_ENGINES: List[Dict[str, str]] = load_fallback_engines()
# For backward compatibility with existing code that expects a single URL
FALLBACK_AI_RENDER_ENGINE_URL: str = FALLBACK_AI_ENGINES[0]["url"] if FALLBACK_AI_ENGINES else ""
FALLBACK_AI_RENDER_ENGINE_API_KEY: str = FALLBACK_AI_ENGINES[0]["api_key"] if FALLBACK_AI_ENGINES else ""

# Determine AI engine host for global GPU lock coordination
AI_RENDER_ENGINE_URL: str = os.getenv("AI_RENDER_ENGINE_URL", f"http://localhost:{MONITOR_PORT}").strip().rstrip("/")
AI_RENDER_HOST: str = render_lock_manager.get_hostname(AI_RENDER_ENGINE_URL)
AI_RENDER_LOCK_ID: str = f"ai-render-{AI_RENDER_HOST}"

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

# Set by monitor_server when it polls the external engine health.
# When False, Free-user jobs are queued locally instead of waiting forever.
external_engine_online: bool = True  # optimistic default until first poll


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


def _set_ai_job_wait_state(job_id: str, job_type: str, message: str, step: str = "waiting_for_engine") -> None:
    """Update an AI job so the dashboard shows it waiting for the shared render slot."""
    with ai_queue_lock:
        target_dict = active_chatgpt_jobs if job_type == "chatgpt_day_night" else active_convert_day_jobs
        if job_id in target_dict:
            target_dict[job_id]["status"] = "queued"
            target_dict[job_id]["current_step"] = step
            target_dict[job_id]["message"] = message

async def forward_to_fallback(endpoint: str, project_id: int, gallery_id: int, user_id: int, filename: str, contents: bytes, job_id: Optional[str] = None):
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
    if job_id:
        data["JobId"] = job_id

    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(url, params=data, files=files, headers=headers, timeout=60.0)
            return resp
        except Exception as exc:
            logger.error(f"Failed to forward to fallback engine: {exc}")
            return None


def _render_type_for_job_type(job_type: str) -> str:
    normalized = (job_type or "").strip().lower()
    if normalized == "chatgpt_day_night":
        return "CHATGPT_DAY_NIGHT"
    if normalized == "convert_day":
        return "CHATGPT_CONVERT_DAY"
    return "sd_airender"


def _watch_forwarded_job_completion(
    local_job_id: str,
    external_job_id: str,
    engine_url: str,
    api_key: str,
    job_type: str,
    project_id: int,
    gallery_id: int,
    user_id: int,
    plan_name: str,
    lock_host: Optional[str] = None,
    lock_job_id: Optional[str] = None,
) -> None:
    """
    Poll the external engine until the forwarded job reaches a terminal state.

    This is the safety net for free-user AI jobs. If the external engine does not
    callback into this monitor process, we still push the completion state back
    through _send_status so the dashboard gets the final AI status.
    """
    headers = {}
    if api_key:
        headers["X-API-Key"] = api_key

    status_url = f"{engine_url}/job-status/{external_job_id}"
    render_type = _render_type_for_job_type(job_type)
    last_signature = None
    shared_lock_id = lock_job_id or local_job_id

    def _release_shared_lock() -> None:
        if lock_host and shared_lock_id:
            render_lock_manager.unlock_host(lock_host, shared_lock_id)

    try:
        while not is_shutting_down:
            try:
                resp = requests.get(status_url, headers=headers, timeout=30)
                if resp.status_code != 200:
                    if resp.status_code == 404:
                        logger.warning(
                            "Forwarded job %s not found at %s; stopping watcher.",
                            local_job_id,
                            status_url,
                        )
                        return
                    time.sleep(5)
                    continue

                data = resp.json() or {}
                status_text = str(data.get("status") or data.get("StatusText") or "processing").lower()
                progress = int(data.get("progress") or data.get("Progress") or 0)
                step = str(data.get("current_step") or data.get("step") or data.get("Step") or "processing")
                message = str(data.get("message") or data.get("StatusMessage") or step or "Processing update received")
                image_url = data.get("image_url") or data.get("day_url")
                details = data.get("details") or {}
                if not isinstance(details, dict):
                    details = {}
                if image_url:
                    details.setdefault("image_url", image_url)
                if data.get("night_url"):
                    details.setdefault("night_url", data.get("night_url"))

                current_signature = json.dumps(
                    {
                        "status": status_text,
                        "progress": progress,
                        "step": step,
                        "message": message,
                        "image_url": image_url,
                        "details": details,
                    },
                    sort_keys=True,
                    default=str,
                )

                if current_signature != last_signature:
                    last_signature = current_signature
                    with ai_queue_lock:
                        target_dict = active_chatgpt_jobs if job_type == "chatgpt_day_night" else active_convert_day_jobs
                        if local_job_id in target_dict:
                            target_dict[local_job_id].update({
                                "status": status_text,
                                "progress": progress,
                                "message": message,
                                "current_step": step,
                                "external_job_id": external_job_id,
                                "queue_source": "External Fallback",
                                "engine_url": engine_url,
                                "engine_host": lock_host,
                            })
                            if image_url:
                                target_dict[local_job_id]["image_url"] = image_url
                            if data.get("day_url"):
                                target_dict[local_job_id]["day_url"] = data.get("day_url")
                            if data.get("night_url"):
                                target_dict[local_job_id]["night_url"] = data.get("night_url")
                            if details:
                                target_dict[local_job_id]["details"] = details

                    _send_status(
                        project_id,
                        gallery_id,
                        user_id,
                        local_job_id,
                        status_text,
                        step,
                        progress,
                        message,
                        render_type=render_type,
                        image_url=image_url,
                        details=details,
                    )

                if status_text in {"completed", "failed", "error"}:
                    return

                time.sleep(5)
            except Exception as exc:
                logger.warning(f"Forwarded job watcher error for {local_job_id}: {exc}")
                time.sleep(10)
    finally:
        _release_shared_lock()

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
    estimated_eta_minutes: Optional[float] = None,
):
    """
    Push a status update to the monitor's /api/status-update endpoint (internal).
    The monitor is the single sender to the customer API — this prevents:
      - Double delivery to the customer API
      - Duplicate "Access granted" in the message
      - All jobs showing the same ETA
    Falls back to posting directly to CALLBACK_API_URL if MONITOR_STATUS_URL is unreachable.
    """
    if not MONITOR_STATUS_URL and not CALLBACK_API_URL:
        return
    code_map = {"processing": 1, "queued": 1, "completed": 2, "failed": 4, "error": 4}
    payload = {
        "UserId": str(user_id),
        "ProjectId": str(project_id),
        "Id": str(gallery_id),
        "RenderType": render_type,
        # Send the raw ETA message without "Access granted" — monitor_server will
        # format it correctly via _format_ai_eta_message before sending to customer API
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
    payload_details = dict(details or {})
    if estimated_eta_minutes is None and status_text.lower() == "processing":
        estimated_eta_minutes = _estimate_eta_minutes_from_progress(progress)
    if estimated_eta_minutes is not None:
        payload_details.setdefault("estimated_eta_minutes", estimated_eta_minutes)
        payload_details.setdefault("estimated_wait_minutes", estimated_eta_minutes)
    if payload_details:
        payload["Details"] = json.dumps(payload_details)

    # Post to internal monitor endpoint (no auth header needed — it's localhost)
    target_url = MONITOR_STATUS_URL
    headers = {}
    try:
        resp = requests.post(
            target_url,
            data=payload,
            files={"UploadImage": (None, "")},
            headers=headers,
            verify=False,
            timeout=10,
        )
        if resp.status_code not in (200, 201, 202):
            logger.warning(f"Monitor status-update returned {resp.status_code} for job {job_id}: {resp.text[:200]}")
        return
    except Exception as exc:
        logger.warning(f"Monitor status-update unreachable for job {job_id}: {exc}. Falling back to direct callback.")

    # Fallback: post directly to customer API if monitor is unreachable
    if not CALLBACK_API_URL:
        return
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
            logger.warning(f"Direct callback returned {resp.status_code}: {resp.text[:200]}")
    except Exception as exc:
        logger.warning(f"Direct callback also failed for job {job_id}: {exc}")


def _ai_display_type(job_type: str) -> str:
    normalized = (job_type or "").lower()
    if normalized in {"chatgpt_day_night", "convert_day"}:
        return "ai render"
    return normalized or "ai render"


def _estimate_eta_minutes_from_progress(progress: int) -> float:
    """Estimate remaining AI render time from current progress."""
    avg_sec = ai_queue_intelligence.get_average_duration()
    if progress <= 0:
        remaining_seconds = avg_sec
    else:
        remaining_seconds = max(1.0, (100.0 - float(progress)) / 100.0 * avg_sec)
    return round(remaining_seconds / 60.0, 1)


def _eta_message(prefix: str, eta_minutes: float) -> str:
    if eta_minutes >= 60:
        return f"{prefix} Your render will be ready in about {round(eta_minutes / 60.0, 1)} hrs."

    eta_seconds = max(1, int(round(eta_minutes * 60.0)))
    if eta_seconds < 60:
        return f"{prefix} Your render will be ready in about {eta_seconds} sec."

    minutes = max(1, math.ceil(eta_seconds / 60.0))
    unit = "min" if minutes == 1 else "mins"
    return f"{prefix} Your render will be ready in about {minutes} {unit}."


def _customer_eta_message(eta_minutes: float) -> str:
    if eta_minutes >= 60:
        return f"Your render will be ready in {round(eta_minutes / 60.0, 1)} hrs, Access granted"

    eta_seconds = max(1, int(round(eta_minutes * 60.0)))
    if eta_seconds < 60:
        return f"Your render will be ready in {eta_seconds} sec, Access granted"

    minutes = max(1, math.ceil(eta_seconds / 60.0))
    unit = "min" if minutes == 1 else "mins"
    return f"Your render will be ready in {minutes} {unit}, Access granted"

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
    def _update_job(progress, message, step, details=None):
        with ai_queue_lock:
            if job_id in active_chatgpt_jobs:
                active_chatgpt_jobs[job_id].update({
                    "progress": progress, "message": message, "current_step": step
                })
                if details is not None:
                    active_chatgpt_jobs[job_id]["details"] = details
                eta_minutes = _estimate_eta_minutes_from_progress(progress)
                active_chatgpt_jobs[job_id]["estimated_eta_minutes"] = eta_minutes
                active_chatgpt_jobs[job_id]["estimated_wait_minutes"] = eta_minutes

    try:
        logger.info(f"▶️  Day/Night job started: {job_id}")
        _update_job(10, "Initializing AI engine…", "init")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "init", 10,
                     "Initializing AI engine — your image is entering the digital forge.",
                     estimated_eta_minutes=_estimate_eta_minutes_from_progress(10))

        # ── DAY version ───────────────────────────────────────────────────
        _update_job(30, "Phase 1: Sunbreaker — creating daytime version…", "creating_day")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "creating_day_version", 30,
                     "Phase 1: Sunbreaker. Infusing your scene with the brilliance of day.",
                     estimated_eta_minutes=_estimate_eta_minutes_from_progress(30))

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
                     "Phase 2: Moonweaver. Draping your world in atmospheric night.",
                     estimated_eta_minutes=_estimate_eta_minutes_from_progress(60))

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
                     "Preserving the magic. Uploading your dual-reality renders.",
                     estimated_eta_minutes=_estimate_eta_minutes_from_progress(80))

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
                    "details": details,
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
    def _update_job(progress, message, step, details=None):
        with ai_queue_lock:
            if job_id in active_convert_day_jobs:
                active_convert_day_jobs[job_id].update({
                    "progress": progress, "message": message, "current_step": step
                })
                if details is not None:
                    active_convert_day_jobs[job_id]["details"] = details
                eta_minutes = _estimate_eta_minutes_from_progress(progress)
                active_convert_day_jobs[job_id]["estimated_eta_minutes"] = eta_minutes
                active_convert_day_jobs[job_id]["estimated_wait_minutes"] = eta_minutes

    try:
        logger.info(f"▶️  Convert-Day job started: {job_id}")
        _update_job(15, "Summoning the AI Engine. Your image is entering the digital forge.", "init")
        with ai_queue_lock:
            _eta_at_start = active_convert_day_jobs.get(job_id, {}).get("estimated_eta_minutes") or _estimate_eta_minutes_from_progress(15)
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "Summoning the AI Engine", 15,
                     "Summoning the AI Engine. Your image is entering the digital forge.",
                     render_type="CHATGPT_CONVERT_DAY",
                     estimated_eta_minutes=_eta_at_start)

        _update_job(45, "Weaving light and shadow. AI is reimagining your scene.", "generating")
        _send_status(project_id, gallery_id, user_id, job_id,
                     "processing", "Weaving light and shadow", 45,
                     "Weaving light and shadow. Our AI is reimagining your scene with magical detail.",
                     render_type="CHATGPT_CONVERT_DAY",
                     estimated_eta_minutes=_estimate_eta_minutes_from_progress(45))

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
                     render_type="CHATGPT_CONVERT_DAY",
                     estimated_eta_minutes=_estimate_eta_minutes_from_progress(80))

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
            
        # GPU Mutual Exclusion Check
        local_host = AI_RENDER_HOST
        if render_lock_manager.is_host_busy(local_host):
            # Host busy with 4K render, put job back and wait
            _set_ai_job_wait_state(
                job["job_id"],
                job["type"],
                f"Shared engine busy on {local_host}. Waiting to start...",
            )
            chatgpt_queue.put(job)
            time.sleep(5)
            continue

        try:
            render_start_time = time.time()
            with ai_queue_lock:
                jid = job["job_id"]
                if jid in active_chatgpt_jobs:
                    active_chatgpt_jobs[jid]["status"] = "processing"
                    active_chatgpt_jobs[jid]["started_at"] = datetime.now().isoformat()
                    active_chatgpt_jobs[jid]["queue_source"] = "Local Engine"
            
            # Lock the GPU (single job per host)
            render_lock_manager.lock_host(local_host, f"ai-{job['job_id']}")
            
            _process_day_night_job(
                job["job_id"], job["project_id"],
                job["gallery_id"], job["user_id"],
                job["input_image_path"],
            )
            
            # Record duration
            duration = time.time() - render_start_time
            ai_queue_intelligence.record_render_time(duration)
            
        except Exception as exc:
            logger.error(f"ChatGPT worker error: {exc}")
        finally:
            render_lock_manager.unlock_host(local_host, f"ai-{job['job_id']}")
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

        # GPU Mutual Exclusion Check
        local_host = AI_RENDER_HOST
        if render_lock_manager.is_host_busy(local_host):
            _set_ai_job_wait_state(
                job["job_id"],
                job["type"],
                f"Shared engine busy on {local_host}. Waiting to start...",
            )
            convert_day_queue.put(job)
            time.sleep(5)
            continue

        try:
            render_start_time = time.time()
            with ai_queue_lock:
                jid = job["job_id"]
                if jid in active_convert_day_jobs:
                    active_convert_day_jobs[jid]["status"] = "processing"
                    active_convert_day_jobs[jid]["started_at"] = datetime.now().isoformat()
                    active_convert_day_jobs[jid]["queue_source"] = "Local Engine"
            
            # Lock the GPU (single job per host)
            render_lock_manager.lock_host(local_host, f"ai-{job['job_id']}")
            
            _process_convert_day_job(
                job["job_id"], job["project_id"],
                job["gallery_id"], job["user_id"],
                job["input_image_path"],
            )
            
            # Record duration
            duration = time.time() - render_start_time
            ai_queue_intelligence.record_render_time(duration)

        except Exception as exc:
            logger.error(f"Convert-Day worker error: {exc}")
        finally:
            render_lock_manager.unlock_host(local_host, f"ai-{job['job_id']}")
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
                        target_dict[job_id]["message"] = f"Attempting to forward to multiple External Engines..."
                
                resp = None
                # Selection logic: find the first available engine or cycle through them
                for eng_cfg in FALLBACK_AI_ENGINES:
                    url = f"{eng_cfg['url']}/{endpoint}"
                    target_host = render_lock_manager.get_hostname(eng_cfg["url"])
                    headers = {}
                    if eng_cfg['api_key']:
                        headers["X-API-Key"] = eng_cfg['api_key']

                    files = {"image": (job["filename"], contents, "image/png")}
                    params = {
                        "ProjectId": str(job["project_id"]),
                        "Id": str(job["gallery_id"]),
                        "UserId": str(job["user_id"]),
                        "JobId": str(job["job_id"]),
                        "PlanId": str(job.get("plan_id", 1)),
                        "PlanName": job.get("plan_name", "Free")
                    }

                    if render_lock_manager.is_host_busy(target_host):
                        logger.info(f"Shared engine host busy for job {job_id} on {target_host}; waiting...")
                        _set_ai_job_wait_state(
                            job_id,
                            job["type"],
                            f"Shared engine busy on {target_host}. Waiting to forward...",
                        )
                        continue

                    render_lock_manager.lock_host(target_host, job_id)
                    logger.info(f"Forwarding job {job_id} to AI engine: {eng_cfg['name']} ({eng_cfg['url']})")
                    try:
                        resp = requests.post(url, params=params, files=files, headers=headers, timeout=60.0)
                        if resp.status_code in (200, 202):
                            with ai_queue_lock:
                                target_dict = active_chatgpt_jobs if job["type"] == "chatgpt_day_night" else active_convert_day_jobs
                                if job_id in target_dict:
                                    target_dict[job_id]["engine_url"] = eng_cfg["url"]
                                    target_dict[job_id]["engine_host"] = target_host
                            break # Success!
                        else:
                            logger.warning(f"Engine {eng_cfg['name']} returned {resp.status_code}. Trying next...")
                            render_lock_manager.unlock_host(target_host, job_id)
                    except Exception as e:
                        logger.warning(f"Engine {eng_cfg['name']} unreachable: {e}. Trying next...")
                        resp = None
                        render_lock_manager.unlock_host(target_host, job_id)
                
                # If we exhausted all engines
                if not resp or resp.status_code not in (200, 202):
                    logger.warning(f"All {len(FALLBACK_AI_ENGINES)} fallback AI engines failed or busy for job {job_id}. Retrying whole set in 30s...")
                    with ai_queue_lock:
                        target_dict = active_chatgpt_jobs if job["type"] == "chatgpt_day_night" else active_convert_day_jobs
                        if job_id in target_dict:
                            target_dict[job_id]["message"] = "All AI engines busy/offline. Retrying..."
                    time.sleep(30)
                    continue

                if resp.status_code in (200, 202):
                    ext_data = resp.json()
                    ext_eta = ext_data.get("estimated_eta_minutes")
                    ext_msg = ext_data.get("message", "Waiting for external engine processing...")
                    external_job_id = ext_data.get("job_id") or job_id
                    logger.info(f"✅ Successfully forwarded job {job_id} to external engine. ETA from engine: {ext_eta}m")
                    with ai_queue_lock:
                        target_dict = active_chatgpt_jobs if job["type"] == "chatgpt_day_night" else active_convert_day_jobs
                        if job_id in target_dict:
                            update_data = {
                                "status": "forwarded",
                                "message": ext_msg,
                                "current_step": "forwarded",
                                "external_job_id": external_job_id,
                                "queue_source": "External Fallback"
                            }
                            if ext_eta is not None:
                                update_data["estimated_eta_minutes"] = ext_eta
                                update_data["estimated_wait_minutes"] = ext_eta
                            target_dict[job_id].update(update_data)
                    watcher = Thread(
                        target=_watch_forwarded_job_completion,
                        daemon=True,
                        name=f"ai_forward_watch_{job_id[:8]}",
                        args=(
                            job_id,
                            external_job_id,
                            eng_cfg["url"],
                            eng_cfg.get("api_key", ""),
                            job["type"],
                            job["project_id"],
                            job["gallery_id"],
                            job["user_id"],
                            job.get("plan_name", "Free"),
                        ),
                    )
                    watcher.start()
                    success = True
                
            except Exception as exc:
                logger.warning(f"External forwarding error for job {job_id}: {exc}. Retrying in 30s...")
                with ai_queue_lock:
                    target_dict = active_chatgpt_jobs if job["type"] == "chatgpt_day_night" else active_convert_day_jobs
                    if job_id in target_dict:
                        target_dict[job_id]["message"] = "Waiting for engine capacity..."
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
    jobs = chatgpt_jobs + convert_jobs

    # Queue positions and ETA for AI render jobs
    queue_jobs = [j for j in jobs if j.get("status") in ("queued", "waiting_for_engine", "forwarded")]
    queue_jobs_sorted = sorted(queue_jobs, key=lambda j: j.get("queued_at") or "")
    processing_count = sum(1 for j in jobs if j.get("status") == "processing")

    for position, job in enumerate(queue_jobs_sorted):
        jobs_ahead = processing_count + position
        job["queue_position"] = jobs_ahead + 1
        eta = ai_queue_intelligence.estimate_eta_minutes(jobs_ahead)
        job["estimated_eta_minutes"] = eta
        job["estimated_wait_minutes"] = eta
        
        # Don't overwrite the message if it's already an external fallback message (unless we want to preserve local ETA)
        # Actually it's best to always dynamically update the wait message based on current ETA.
        if job.get("queue_source") != "External Fallback" or "forwarded to" not in str(job.get("message", "")):
            job["message"] = _customer_eta_message(eta)

    # Running jobs estimate remaining time from progress
    for job in jobs:
        if job.get("status") == "processing":
            progress = float(job.get("progress", 0) or 0)
            avg_sec = ai_queue_intelligence.get_average_duration()
            if 0 < progress < 100:
                remaining_seconds = max(1.0, (100.0 - progress) / 100.0 * avg_sec)
            else:
                remaining_seconds = avg_sec
            job["estimated_eta_minutes"] = round(remaining_seconds / 60.0, 1)
            job["estimated_wait_minutes"] = job["estimated_eta_minutes"]
            job.setdefault("queue_position", 0)

    return jobs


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


@ai_router.post("/convert-day")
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
    filename = image.filename or "image.png"
    if not filename.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Only PNG files accepted")

    contents = await image.read()
    if len(contents) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large — max 20 MB")

    job_id = str(uuid.uuid4())
    plan_engine = _plan_engine_mode(plan_id)
    plan_priority = _plan_priority_value(plan_id)

    # Routing Logic:
    # PLAN_<n>_ENGINE controls where the AI job runs:
    #   external -> forward to the external engine
    #   local    -> stay on the local embedded worker
    #   auto     -> use the legacy behavior

    if plan_engine == "external" and FALLBACK_AI_RENDER_ENGINE_URL:
        status_msg = "OFFLINE" if not external_engine_online else "ONLINE"
        logger.info(f"Plan {plan_id} detected ({plan_name}). External engine {status_msg} — routing to External AI Queue.")
        
        job_id = str(uuid.uuid4())
        input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
        with open(input_path, "wb") as f:
            f.write(contents)

        with ai_queue_lock:
            # Dynamic queue ETA based on forwarding queue and fallback API
            estimated_eta_minutes = ai_queue_intelligence.estimate_eta_minutes(max(0, external_forwarding_queue.qsize()))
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
                "message": _customer_eta_message(estimated_eta_minutes),
                "current_step": "queued",
                "details": {"routing": "external_queue", "plan_engine": plan_engine, "plan_priority": plan_priority},
                "estimated_eta_minutes": estimated_eta_minutes,
                "estimated_wait_minutes": estimated_eta_minutes,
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

        # Send initial status update with ETA to the monitor to ensure forwarding to customer API
        _send_status(project_id, gallery_id, user_id, job_id, 
                     "queued", "queued", 0, _customer_eta_message(estimated_eta_minutes),
                     render_type="sd_airender",
                     estimated_eta_minutes=estimated_eta_minutes,
                     details={"routing": "external_queue", "plan_engine": plan_engine, "plan_priority": plan_priority})
        
        return JSONResponse(status_code=202, content={
            "success": True,
            "message": _customer_eta_message(estimated_eta_minutes),
            "job_id": job_id,
            "status": "queued",
            "estimated_eta_minutes": estimated_eta_minutes,
            "estimated_wait_minutes": estimated_eta_minutes,
        })

    elif plan_engine == "auto" and plan_id == 1 and FALLBACK_AI_RENDER_ENGINE_URL:
        status_msg = "OFFLINE" if not external_engine_online else "ONLINE"
        logger.info(f"Free user detected ({plan_name}). External engine {status_msg} — routing to External AI Queue.")
        job_id = str(uuid.uuid4())
        input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
        with open(input_path, "wb") as f:
            f.write(contents)

        with ai_queue_lock:
            estimated_eta_minutes = ai_queue_intelligence.estimate_eta_minutes(max(0, external_forwarding_queue.qsize()))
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
                "message": _customer_eta_message(estimated_eta_minutes),
                "current_step": "queued",
                "details": {"routing": "external_queue", "plan_engine": plan_engine, "plan_priority": plan_priority},
                "estimated_eta_minutes": estimated_eta_minutes,
                "estimated_wait_minutes": estimated_eta_minutes,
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

        _send_status(project_id, gallery_id, user_id, job_id, 
                     "queued", "queued", 0, _customer_eta_message(estimated_eta_minutes),
                     render_type="sd_airender",
                     estimated_eta_minutes=estimated_eta_minutes,
                     details={"routing": "external_queue", "plan_engine": plan_engine, "plan_priority": plan_priority})

        return JSONResponse(status_code=202, content={
            "success": True,
            "message": _customer_eta_message(estimated_eta_minutes),
            "job_id": job_id,
            "status": "queued",
            "estimated_eta_minutes": estimated_eta_minutes,
            "estimated_wait_minutes": estimated_eta_minutes,
        })

    elif plan_engine == "auto" and plan_id == 1 and FALLBACK_AI_RENDER_ENGINE_URL:
        status_msg = "OFFLINE" if not external_engine_online else "ONLINE"
        logger.info(f"Free user detected ({plan_name}). External engine {status_msg} — routing to External AI Queue.")
        job_id = str(uuid.uuid4())
        input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
        with open(input_path, "wb") as f:
            f.write(contents)

        with ai_queue_lock:
            estimated_eta_minutes = ai_queue_intelligence.estimate_eta_minutes(max(0, external_forwarding_queue.qsize()))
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
                "message": _customer_eta_message(estimated_eta_minutes),
                "current_step": "queued",
                "details": {"routing": "external_queue", "plan_engine": plan_engine, "plan_priority": plan_priority},
                "estimated_eta_minutes": estimated_eta_minutes,
                "estimated_wait_minutes": estimated_eta_minutes,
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

        _send_status(project_id, gallery_id, user_id, job_id,
                     "queued", "queued", 0, _customer_eta_message(estimated_eta_minutes),
                     render_type="sd_airender",
                     estimated_eta_minutes=estimated_eta_minutes,
                     details={"routing": "external_queue", "plan_engine": plan_engine, "plan_priority": plan_priority})

        return JSONResponse(status_code=202, content={
            "success": True,
            "message": _customer_eta_message(estimated_eta_minutes),
            "job_id": job_id,
            "status": "queued",
            "estimated_eta_minutes": estimated_eta_minutes,
            "estimated_wait_minutes": estimated_eta_minutes,
        })

    elif plan_engine == "auto" and plan_id == 1 and FALLBACK_AI_RENDER_ENGINE_URL:
        status_msg = "OFFLINE" if not external_engine_online else "ONLINE"
        logger.info(f"Free user detected ({plan_name}). External engine {status_msg} — routing to External AI Queue.")
        
        input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
        with open(input_path, "wb") as f:
            f.write(contents)

        with ai_queue_lock:
            estimated_eta_minutes = ai_queue_intelligence.estimate_eta_minutes(max(0, external_forwarding_queue.qsize()))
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
                "message": _customer_eta_message(estimated_eta_minutes),
                "current_step": "queued",
                "details": {"routing": "external_queue", "plan_engine": plan_engine, "plan_priority": plan_priority},
                "estimated_eta_minutes": estimated_eta_minutes,
                "estimated_wait_minutes": estimated_eta_minutes,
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

        _send_status(project_id, gallery_id, user_id, job_id, 
                     "queued", "queued", 0, _customer_eta_message(estimated_eta_minutes),
                     render_type="CHATGPT_DAY_NIGHT",
                     estimated_eta_minutes=estimated_eta_minutes,
                     details={"routing": "external_queue", "plan_engine": plan_engine, "plan_priority": plan_priority})

        return JSONResponse(status_code=202, content={
            "success": True,
            "message": _customer_eta_message(estimated_eta_minutes),
            "job_id": job_id,
            "status": "queued",
            "estimated_eta_minutes": estimated_eta_minutes,
            "estimated_wait_minutes": estimated_eta_minutes,
        })

    elif plan_engine == "auto" and is_local_ai_busy() and FALLBACK_AI_RENDER_ENGINE_URL and external_engine_online:
        logger.info(f"Local AI busy. Forwarding job to fallback.")
        
        # Pre-register job locally so the monitor poller sees it immediately with its ID
        with ai_queue_lock:
             active_convert_day_jobs[job_id] = {
                "status": "forwarded",
                "display_type": _ai_display_type("convert_day"),
                "project_id": project_id,
                "gallery_id": gallery_id,
                "user_id": user_id,
                "plan_id": plan_id,
                "plan_name": plan_name,
                "queued_at": datetime.now().isoformat(),
                "progress": 0,
                "message": "Forwarding to external engine...",
                "current_step": "forwarded",
                "queue_source": "External Fallback",
                "details": {"plan_engine": plan_engine, "plan_priority": plan_priority}
            }
             
        resp = await forward_to_fallback("convert-day/", project_id, gallery_id, user_id, image.filename, contents, job_id=job_id)
        if resp is not None and resp.status_code in [200, 202]:
            try:
                # Return the response with monitor-original job ID for consistency
                response_data = resp.json()
                response_data["job_id"] = job_id
                return JSONResponse(status_code=resp.status_code, content=response_data)
            except Exception:
                pass
        logger.warning(f"Fallback forward failed (status={resp.status_code if resp else 'no response'}). Queuing locally.")

    input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
    try:
        with open(input_path, "wb") as f:
            f.write(contents)
    except Exception as exc:
        logger.error(f"Failed to write image for job {job_id}: {exc}")
        _send_status(project_id, gallery_id, user_id, job_id, "failed", "error", 0, "Internal Server Error during file save", render_type="CHATGPT_CONVERT_DAY")
        raise HTTPException(status_code=500, detail="Internal Server Error")

    # Register job FIRST with correct position, THEN put in queue (prevents race condition)
    with ai_queue_lock:
        processing_count = sum(1 for j in active_convert_day_jobs.values() if j.get("status") == "processing")
        queued_count = sum(1 for j in active_convert_day_jobs.values() if j.get("status") in ("queued", "waiting_for_engine"))
        jobs_ahead = processing_count + queued_count
        estimated_eta_minutes = ai_queue_intelligence.estimate_eta_minutes(jobs_ahead)
        queue_position = jobs_ahead + 1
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
            "message": _customer_eta_message(estimated_eta_minutes),
            "current_step": "queued",
            "details": {},
            "estimated_eta_minutes": estimated_eta_minutes,
            "estimated_wait_minutes": estimated_eta_minutes,
            "queue_position": queue_position,
        }

    convert_day_queue.put({
        "job_id": job_id,
        "type": "convert_day",
        "project_id": project_id,
        "gallery_id": gallery_id,
        "user_id": user_id,
        "plan_id": plan_id,
        "plan_name": plan_name,
        "input_image_path": input_path,
    })

    # Send queued callback immediately so external API receives the correct ETA
    _send_status(project_id, gallery_id, user_id, job_id,
                 "queued", "queued", 0,
                 _customer_eta_message(estimated_eta_minutes),
                 render_type="CHATGPT_CONVERT_DAY",
                 estimated_eta_minutes=estimated_eta_minutes,
                 details={
                     "queue_position": queue_position,
                     "estimated_eta_minutes": estimated_eta_minutes,
                     "estimated_wait_minutes": estimated_eta_minutes,
                 })

    logger.info(f"Convert-Day queued: {job_id} position={queue_position} eta={estimated_eta_minutes}m (ProjectId={project_id}, Id={gallery_id})")
    return JSONResponse(status_code=202, content={
        "success": True,
        "message": _customer_eta_message(estimated_eta_minutes),
        "job_id": job_id,
        "status": "queued",
        "project_id": project_id,
        "gallery_id": gallery_id,
        "user_id": user_id,
        "queue_position": queue_position,
        "estimated_eta_minutes": estimated_eta_minutes,
        "estimated_wait_minutes": estimated_eta_minutes,
    })


@ai_router.post("/convert-day-night")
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
    filename = image.filename or "image.png"
    if not filename.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Only PNG files accepted")

    contents = await image.read()
    if len(contents) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large — max 20 MB")

    job_id = str(uuid.uuid4())

    plan_engine = _plan_engine_mode(plan_id)
    plan_priority = _plan_priority_value(plan_id)

    # Routing Logic (Same as convert-day)
    if plan_engine == "external" and FALLBACK_AI_RENDER_ENGINE_URL:
        status_msg = "OFFLINE" if not external_engine_online else "ONLINE"
        logger.info(f"Plan {plan_id} detected ({plan_name}). External engine {status_msg} — routing to External AI Queue.")
        
        input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
        with open(input_path, "wb") as f:
            f.write(contents)

        with ai_queue_lock:
            estimated_eta_minutes = ai_queue_intelligence.estimate_eta_minutes(max(0, external_forwarding_queue.qsize()))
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
                "message": _customer_eta_message(estimated_eta_minutes),
                "current_step": "queued",
                "details": {"routing": "external_queue", "plan_engine": plan_engine, "plan_priority": plan_priority},
                "estimated_eta_minutes": estimated_eta_minutes,
                "estimated_wait_minutes": estimated_eta_minutes,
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

        # Send initial status update with ETA to the monitor to ensure forwarding to customer API
        _send_status(project_id, gallery_id, user_id, job_id, 
                     "queued", "queued", 0, _customer_eta_message(estimated_eta_minutes),
                     render_type="CHATGPT_DAY_NIGHT",
                     estimated_eta_minutes=estimated_eta_minutes,
                     details={"routing": "external_queue", "plan_engine": plan_engine, "plan_priority": plan_priority})
        
        return JSONResponse(status_code=202, content={
            "success": True,
            "message": _customer_eta_message(estimated_eta_minutes),
            "job_id": job_id,
            "status": "queued",
            "estimated_eta_minutes": estimated_eta_minutes,
            "estimated_wait_minutes": estimated_eta_minutes,
        })

    elif plan_engine == "auto" and is_local_ai_busy() and FALLBACK_AI_RENDER_ENGINE_URL and external_engine_online:
        logger.info(f"Local AI busy. Forwarding job to fallback.")
        
        # Pre-register job locally so the monitor poller sees it immediately with its ID
        with ai_queue_lock:
             active_chatgpt_jobs[job_id] = {
                "status": "forwarded",
                "display_type": _ai_display_type("chatgpt_day_night"),
                "project_id": project_id,
                "gallery_id": gallery_id,
                "user_id": user_id,
                "plan_id": plan_id,
                "plan_name": plan_name,
                "queued_at": datetime.now().isoformat(),
                "progress": 0,
                "message": "Forwarding to external engine...",
                "current_step": "forwarded",
                "queue_source": "External Fallback",
                "details": {"plan_engine": plan_engine, "plan_priority": plan_priority}
            }
             
        resp = await forward_to_fallback("convert-day-night/", project_id, gallery_id, user_id, image.filename, contents, job_id=job_id)
        if resp is not None and resp.status_code in [200, 202]:
            try:
                # Return the response with monitor-original job ID for consistency
                response_data = resp.json()
                response_data["job_id"] = job_id
                return JSONResponse(status_code=resp.status_code, content=response_data)
            except Exception:
                pass
        logger.warning(f"Fallback forward failed (status={resp.status_code if resp else 'no response'}). Queuing locally.")

    input_path = os.path.join(OUTPUT_DIR, f"{job_id}_input.png")
    try:
        with open(input_path, "wb") as f:
            f.write(contents)
    except Exception as exc:
        logger.error(f"Failed to write image for job {job_id}: {exc}")
        _send_status(project_id, gallery_id, user_id, job_id, "failed", "error", 0, "Internal Server Error during file save", render_type="CHATGPT_DAY_NIGHT")
        raise HTTPException(status_code=500, detail="Internal Server Error")

    # Register job FIRST with correct position, THEN put in queue (prevents race condition)
    with ai_queue_lock:
        processing_count = sum(1 for j in active_chatgpt_jobs.values() if j.get("status") == "processing")
        queued_count = sum(1 for j in active_chatgpt_jobs.values() if j.get("status") in ("queued", "waiting_for_engine"))
        jobs_ahead = processing_count + queued_count
        estimated_eta_minutes = ai_queue_intelligence.estimate_eta_minutes(jobs_ahead)
        queue_position = jobs_ahead + 1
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
            "message": _customer_eta_message(estimated_eta_minutes),
            "current_step": "queued",
            "details": {},
            "estimated_eta_minutes": estimated_eta_minutes,
            "estimated_wait_minutes": estimated_eta_minutes,
            "queue_position": queue_position,
        }

    chatgpt_queue.put({
        "job_id": job_id,
        "type": "chatgpt_day_night",
        "project_id": project_id,
        "gallery_id": gallery_id,
        "user_id": user_id,
        "plan_id": plan_id,
        "plan_name": plan_name,
        "input_image_path": input_path,
    })

    # Send queued callback immediately so external API receives the correct ETA
    _send_status(project_id, gallery_id, user_id, job_id,
                 "queued", "queued", 0,
                 _customer_eta_message(estimated_eta_minutes),
                 render_type="CHATGPT_DAY_NIGHT",
                 estimated_eta_minutes=estimated_eta_minutes,
                 details={
                     "queue_position": queue_position,
                     "estimated_eta_minutes": estimated_eta_minutes,
                     "estimated_wait_minutes": estimated_eta_minutes,
                 })

    logger.info(f"Day/Night queued: {job_id} position={queue_position} eta={estimated_eta_minutes}m (ProjectId={project_id}, Id={gallery_id})")
    return JSONResponse(status_code=202, content={
        "success": True,
        "message": _customer_eta_message(estimated_eta_minutes),
        "job_id": job_id,
        "status": "queued",
        "project_id": project_id,
        "gallery_id": gallery_id,
        "user_id": user_id,
        "queue_position": queue_position,
        "estimated_eta_minutes": estimated_eta_minutes,
        "estimated_wait_minutes": estimated_eta_minutes,
    })
