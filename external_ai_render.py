import io
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import requests
import torch
from controlnet_aux import CannyDetector
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub import hf_hub_download
from PIL import Image
from sqlalchemy import text
from sqlalchemy.orm import Session
from typing_extensions import Annotated

from app.database import models, session
from app.routers import auth
from app.services import auth_service

load_dotenv()

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


COLOR_GREEN = "\033[92m"
COLOR_YELLOW = "\033[93m"
COLOR_RED = "\033[91m"
COLOR_RESET = "\033[0m"

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "uploads" / "ai-render" / "input"
OUTPUT_DIR = BASE_DIR / "uploads" / "ai-render" / "output"
INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = Path(
    os.getenv(
        "AI_RENDER_MODEL_PATH",
        str(BASE_DIR / "Realistic_Vision_V6.0_B1_noVAE" / "Realistic_Vision_V6.0_NV_B1_fp16.safetensors"),
    )
)
MODEL_REPO_ID = os.getenv("AI_RENDER_MODEL_REPO_ID", "SG161222/Realistic_Vision_V6.0_B1_noVAE")
MODEL_FILENAME = os.getenv("AI_RENDER_MODEL_FILENAME", "Realistic_Vision_V6.0_NV_B1_fp16.safetensors")
CONTROLNET_MODEL_ID = os.getenv("AI_RENDER_CONTROLNET_MODEL", "lllyasviel/sd-controlnet-canny")
AI_RENDER_MAX_INPUT_SIZE = int(os.getenv("AI_RENDER_MAX_INPUT_SIZE", "1024"))
AI_RENDER_TARGET_LONG_SIDE = int(os.getenv("AI_RENDER_TARGET_LONG_SIDE", "3840"))
AI_RENDER_STEPS = int(os.getenv("AI_RENDER_STEPS", "35"))
AI_RENDER_GUIDANCE_SCALE = float(os.getenv("AI_RENDER_GUIDANCE_SCALE", "5.5"))
AI_RENDER_CONTROL_SCALE = float(os.getenv("AI_RENDER_CONTROL_SCALE", "1.0"))
AI_RENDER_MAX_FILE_MB = float(os.getenv("AI_RENDER_MAX_FILE_MB", "20"))

AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "").strip('"')
AZURE_CONTAINER_NAME = os.getenv("AZURE_CONTAINER_NAME", "render-images")
AI_RENDER_BLOB_CONTAINER = os.getenv("AI_RENDER_BLOB_CONTAINER", "ai-images")
CALLBACK_API_URL = os.getenv("CALLBACK_API_URL", os.getenv("UPLOAD_API_URL", "")).strip()
UPLOAD_API_URL = os.getenv("UPLOAD_API_URL", CALLBACK_API_URL).strip()
USE_API_KEY = os.getenv("USE_API_KEY", "false").lower() == "true"
API_KEY = os.getenv("API_KEY", "")
# Keep the callback payload aligned with flow.py because the remote API
# appears to validate project/gallery rows by RenderType as well.
STATUS_RENDER_TYPE = os.getenv("AI_RENDER_TYPE", "CHATGPT_CONVERT_DAY")
AI_RENDER_QUEUE_SLOT_SECONDS = float(os.getenv("AI_RENDER_QUEUE_SLOT_SECONDS", "30"))
# Default render time in seconds. Set AI_RENDER_RENDER_SECONDS in .env to your real render time.
# This is used only until enough jobs complete to build a rolling average.
AI_RENDER_RENDER_SECONDS = float(os.getenv("AI_RENDER_RENDER_SECONDS", "120"))
AI_RENDER_MINIMUM_REMAINING_SECONDS = float(os.getenv("AI_RENDER_MINIMUM_REMAINING_SECONDS", "1"))

# Rolling average of actual render durations (self-calibrating ETA)
_render_duration_samples: list[float] = []
_render_duration_lock = threading.Lock()
_RENDER_SAMPLE_SIZE = 15


def _record_render_duration(seconds: float) -> None:
    """Record a completed render duration to improve future ETA estimates."""
    with _render_duration_lock:
        _render_duration_samples.append(seconds)
        if len(_render_duration_samples) > _RENDER_SAMPLE_SIZE:
            _render_duration_samples.pop(0)


def _get_avg_render_seconds() -> float:
    """Returns rolling average render time, falling back to env default."""
    with _render_duration_lock:
        if not _render_duration_samples:
            return AI_RENDER_RENDER_SECONDS
        return sum(_render_duration_samples) / len(_render_duration_samples)

PROMPT_PARTS = [
    "photorealistic interior photograph of the same room, convert the given 3D render into a realistic photo, realistic lighting, global illumination, natural shadows, DSLR interior photography",
    "same layout, same camera angle, same furniture, same objects, same placement, same colors, same materials, same textures, no design changes",
    "window is the only daylight source, cloudy sky outside, soft clouds, tall trees visible outside window, trees positioned beyond window only",
    "sunlight filtered through tree leaves, volumetric light rays entering room, visible beams, dust interaction, strong shadows",
    "only existing lamps emit light, realistic falloff, illuminating nearby surfaces",
    "clear shadows, physically correct lighting, crisp textures, high realism, ultra detailed",
]
PROMPT = ", ".join(PROMPT_PARTS)
NEGATIVE_PROMPT = """
emissive walls, glowing furniture, glowing window, fake light sources,
cartoon, cgi, render, stylized, unreal engine look,
distorted geometry, warped, blurry, soft focus,
changed layout, new furniture, removed objects, modified colors,
flat lighting, studio lighting, overexposed
""".strip()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
PIPELINE_LOCK = threading.Lock()
MODEL_SETUP_LOCK = threading.Lock()
PIPELINE: Optional[StableDiffusionControlNetPipeline] = None
CANNY_DETECTOR: Optional[CannyDetector] = None

ai_render_queue: queue.Queue[dict[str, Any]] = queue.Queue()
queue_lock = threading.Lock()
worker_start_lock = threading.Lock()
worker_thread: Optional[threading.Thread] = None
active_ai_render_jobs: dict[str, dict[str, Any]] = {}
is_shutting_down = False
is_paused = False


app = FastAPI(
    title="AI Render Backend",
    version="2.0.0",
    description="Queued AI render service with auth, status callbacks, blob upload, and final delivery link.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.include_router(auth.router, prefix="/auth", tags=["authentication"])

CurrentUser = Annotated[models.User, Depends(auth_service.get_user_from_api_key)]


@app.on_event("startup")
async def startup_event():
    models.Base.metadata.create_all(bind=session.engine)
    _ensure_model_present()
    _ensure_worker_started()


@app.on_event("shutdown")
async def shutdown_event():
    global is_shutting_down
    is_shutting_down = True


def _queue_snapshot() -> list[dict[str, Any]]:
    with queue_lock:
        return [{"job_id": job_id, **job_info} for job_id, job_info in active_ai_render_jobs.items()]


def _engine_health_payload() -> dict[str, Any]:
    jobs = _queue_snapshot()
    queued_count = sum(1 for j in jobs if j.get("status") == "queued")
    processing_count = sum(1 for j in jobs if j.get("status") == "processing")
    completed_count = sum(1 for j in jobs if j.get("status") == "completed")
    failed_count = sum(1 for j in jobs if j.get("status") == "failed")
    return {
        "status": "ok",
        "service": "ai render",
        "engine_online": True,
        "engine_url": "embedded://external_ai_render",
        "engine_last_check": datetime.now().isoformat(),
        "is_paused": is_paused,
        "queue_size": ai_render_queue.qsize(),
        "active_jobs_count": len(jobs),
        "total_jobs": len(jobs),
        "queued": queued_count,
        "processing": processing_count,
        "completed": completed_count,
        "failed": failed_count,
    }


def _ensure_worker_started() -> None:
    global worker_thread
    with worker_start_lock:
        if worker_thread and worker_thread.is_alive():
            return
        worker_thread = threading.Thread(target=_ai_render_queue_worker, daemon=True, name="ai-render-worker")
        worker_thread.start()


def _get_db():
    db = session.SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _get_database_status() -> dict[str, Any]:
    try:
        with session.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {
            "connected": True,
            "database_name": session.engine.url.database or "unknown",
            "database_url": session.engine.url.render_as_string(hide_password=True),
        }
    except Exception as exc:
        return {
            "connected": False,
            "database_name": session.engine.url.database or "unknown",
            "database_url": session.engine.url.render_as_string(hide_password=True),
            "error": str(exc),
        }


def _refresh_queue_positions_locked() -> None:
    processing_count = sum(1 for job_info in active_ai_render_jobs.values() if job_info.get("status") == "processing")
    queued_jobs = [
        (job_id, job_info)
        for job_id, job_info in active_ai_render_jobs.items()
        if job_info.get("status") in ("queued", "waiting_for_engine", "forwarded")
    ]
    queued_jobs.sort(key=lambda item: item[1].get("queued_at") or "")

    queue_position = processing_count + 1
    for _, job_info in queued_jobs:
        job_info["queue_position"] = queue_position
        estimated_eta_minutes = _estimate_eta_minutes(0, queue_position)
        job_info["estimated_eta_minutes"] = estimated_eta_minutes
        job_info["estimated_wait_minutes"] = estimated_eta_minutes
        job_info["message"] = _eta_message(estimated_eta_minutes)
        queue_position += 1


def _headers_for_callback() -> dict[str, str]:
    if USE_API_KEY and API_KEY:
        return {"ZRealtyServiceApiKey": API_KEY}
    return {}


def _estimate_eta_minutes(progress: int, queue_position: int = 1) -> float:
    """
    Estimate remaining time for AI render callbacks.
    Uses rolling average of completed render times when available,
    falling back to AI_RENDER_RENDER_SECONDS env default.
    queue_position: 1 = next to run, 2 = one job ahead, etc.
    """
    avg = _get_avg_render_seconds()
    if progress <= 0:
        remaining_seconds = max(
            AI_RENDER_MINIMUM_REMAINING_SECONDS,
            queue_position * avg,
        )
    else:
        remaining_seconds = max(
            AI_RENDER_MINIMUM_REMAINING_SECONDS,
            (100.0 - float(progress)) / 100.0 * avg,
        )
    return round(remaining_seconds / 60.0, 1)


def _eta_message(eta_minutes: float) -> str:
    if eta_minutes >= 60:
        hours = round(eta_minutes / 60.0, 1)
        return f"Your render will be ready in {hours} hrs, Access granted"

    eta_seconds = max(1, int(round(eta_minutes * 60.0)))
    if eta_seconds < 60:
        return f"Your render will be ready in {eta_seconds} sec, Access granted"

    minutes = max(1, math.ceil(eta_seconds / 60.0))
    unit = "min" if minutes == 1 else "mins"
    return f"Your render will be ready in {minutes} {unit}, Access granted"


def _resize_for_generation(image: Image.Image, max_size: int = AI_RENDER_MAX_INPUT_SIZE) -> Image.Image:
    width, height = image.size
    scale = min(max_size / max(width, height), 1.0)
    resized_width = max(8, (int(width * scale) // 8) * 8)
    resized_height = max(8, (int(height * scale) // 8) * 8)
    return image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)


def _resize_for_delivery(image: Image.Image, target_long_side: int = AI_RENDER_TARGET_LONG_SIDE) -> Image.Image:
    width, height = image.size
    long_side = max(width, height)
    if long_side >= target_long_side:
        return image

    scale = target_long_side / long_side
    output_width = max(8, int(width * scale))
    output_height = max(8, int(height * scale))
    return image.resize((output_width, output_height), Image.Resampling.LANCZOS)


def _ensure_model_present() -> Path:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists():
        return MODEL_PATH

    with MODEL_SETUP_LOCK:
        if MODEL_PATH.exists():
            return MODEL_PATH

        print(f"{COLOR_YELLOW}AI render model not found locally. Downloading it now...{COLOR_RESET}")
        try:
            downloaded_path = Path(
                hf_hub_download(
                    repo_id=MODEL_REPO_ID,
                    filename=MODEL_FILENAME,
                    local_dir=str(MODEL_PATH.parent),
                    local_dir_use_symlinks=False,
                )
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download AI render model '{MODEL_FILENAME}' from '{MODEL_REPO_ID}': {exc}"
            ) from exc

        if downloaded_path != MODEL_PATH:
            if MODEL_PATH.exists():
                MODEL_PATH.unlink()
            downloaded_path.replace(MODEL_PATH)

        print(f"{COLOR_GREEN}AI render model ready: {MODEL_PATH}{COLOR_RESET}")
        return MODEL_PATH


def _load_pipeline() -> StableDiffusionControlNetPipeline:
    global PIPELINE, CANNY_DETECTOR

    if PIPELINE is not None and CANNY_DETECTOR is not None:
        return PIPELINE

    with PIPELINE_LOCK:
        if PIPELINE is not None and CANNY_DETECTOR is not None:
            return PIPELINE

        _ensure_model_present()

        controlnet = ControlNetModel.from_pretrained(
            CONTROLNET_MODEL_ID,
            torch_dtype=TORCH_DTYPE,
        )

        pipeline = StableDiffusionControlNetPipeline.from_single_file(
            str(MODEL_PATH),
            controlnet=controlnet,
            torch_dtype=TORCH_DTYPE,
            safety_checker=None,
            local_files_only=True,
        )
        pipeline = pipeline.to(DEVICE)

        if DEVICE == "cuda":
            try:
                pipeline.enable_xformers_memory_efficient_attention()
            except Exception:
                pass

        CANNY_DETECTOR = CannyDetector()
        PIPELINE = pipeline
        return PIPELINE


def _render_image(source_image: Image.Image) -> Image.Image:
    pipeline = _load_pipeline()
    if CANNY_DETECTOR is None:
        raise RuntimeError("AI render detector not initialized")

    prepared_image = _resize_for_generation(source_image.convert("RGB"))
    control_image = CANNY_DETECTOR(prepared_image)

    with PIPELINE_LOCK:
        rendered = pipeline(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=control_image,
            num_inference_steps=AI_RENDER_STEPS,
            guidance_scale=AI_RENDER_GUIDANCE_SCALE,
            controlnet_conditioning_scale=AI_RENDER_CONTROL_SCALE,
        ).images[0]

    return _resize_for_delivery(rendered)


def _upload_to_blob_storage(file_path: str, blob_container: Optional[str] = None) -> Optional[str]:
    try:
        container_name = blob_container or AZURE_CONTAINER_NAME
        if not AZURE_STORAGE_CONNECTION_STRING:
            print(f"{COLOR_YELLOW}Azure Storage connection string not configured{COLOR_RESET}")
            return None

        from azure.storage.blob import BlobServiceClient, ContentSettings

        filename = os.path.basename(file_path)
        print(f"\n{'='*60}\nUPLOADING TO BLOB STORAGE\n{'='*60}")
        print(f"File: {file_path}")
        print(f"Container: {container_name}")
        with open(file_path, "rb") as file_handle:
            file_content = file_handle.read()
        print(f"Size: {len(file_content):,} bytes")

        blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)
        blob_client = blob_service_client.get_blob_client(container=container_name, blob=filename)
        blob_client.upload_blob(
            file_content,
            overwrite=True,
            content_settings=ContentSettings(content_type="image/png"),
        )
        blob_url = blob_client.url
        print(f"{COLOR_GREEN}Blob upload success: {blob_url}{COLOR_RESET}")
        return blob_url
    except Exception as exc:
        print(f"{COLOR_RED}Blob upload failed: {exc}{COLOR_RESET}")
        traceback.print_exc()
        return None


def _send_status_update(
    *,
    endpoint_url: str,
    project_id: int,
    gallery_id: int,
    user_id: int,
    job_id: str,
    status: str,
    step: str,
    progress: int,
    message: str,
    image_url: Optional[str] = None,
    details: Optional[dict[str, Any]] = None,
    estimated_eta_minutes: Optional[float] = None,
) -> bool:
    if not endpoint_url:
        return False

    status_code_map = {
        "queued": 1,
        "processing": 1,
        "in_progress": 1,
        "completed": 2,
        "success": 2,
        "rejected": 3,
        "failed": 4,
        "error": 4,
    }

    payload = {
        "UserId": str(user_id),
        "ProjectId": str(project_id),
        "Id": str(gallery_id),
        "RenderType": STATUS_RENDER_TYPE,
        "StatusMessage": message,
        "Status": status_code_map.get(status.lower(), 1),
        "JobId": job_id,
        "StatusText": status,
        "Step": step,
        "Progress": str(progress),
        "Timestamp": datetime.now().isoformat(),
    }

    if image_url:
        payload["ImageUrl"] = image_url
    payload_details = dict(details or {})
    if estimated_eta_minutes is not None:
        payload_details.setdefault("estimated_eta_minutes", estimated_eta_minutes)
        payload_details.setdefault("estimated_wait_minutes", estimated_eta_minutes)
    if payload_details:
        payload["Details"] = json.dumps(payload_details)

    try:
        print(f"\n{'='*60}\nSENDING STATUS UPDATE\n{'='*60}")
        print(f"Endpoint: {endpoint_url}")
        print(f"JobId: {job_id}")
        print(f"Status: {status}")
        print(f"Step: {step}")
        print(f"Progress: {progress}")
        if image_url:
            print(f"ImageUrl: {image_url}")

        response = requests.post(
            endpoint_url,
            data=payload,
            files={"UploadImage": (None, "")},
            headers=_headers_for_callback() or None,
            verify=False,
            timeout=30,
        )
        print(f"Callback response: {response.status_code}")
        if response.text:
            print(f"Callback body: {response.text[:500]}")
        return response.status_code in [200, 201, 202]
    except Exception as exc:
        print(f"{COLOR_YELLOW}Status callback failed: {exc}{COLOR_RESET}")
        traceback.print_exc()
        return False


def _save_request_log(
    db: Session,
    *,
    user_email: Optional[str],
    project_id: int,
    gallery_id: int,
    user_id: int,
    filename: str,
    status_code: int,
    response_body: str,
    duration_ms: float,
    client_host: Optional[str],
    path: str = "/ai-render/convert-day/",
) -> None:
    log = models.RequestLog(
        user_email=user_email,
        http_method="POST",
        path=path,
        query_params=f"ProjectId={project_id}&Id={gallery_id}&UserId={user_id}",
        request_body=json.dumps({"filename": filename, "user_id": user_id}),
        client_host=client_host,
        status_code=status_code,
        response_body=response_body,
        duration_ms=duration_ms,
    )
    db.add(log)
    db.commit()


def _background_ai_render_task(job_data: dict[str, Any]) -> None:
    start_time = time.monotonic()
    job_id = job_data["job_id"]
    project_id = job_data["project_id"]
    gallery_id = job_data["gallery_id"]
    user_id = job_data["user_id"]
    user_email = job_data["user_email"]
    input_path = job_data["input_path"]
    output_path = job_data["output_path"]
    original_filename = job_data["filename"]

    db = session.SessionLocal()
    try:
        with queue_lock:
            if job_id in active_ai_render_jobs:
                active_ai_render_jobs[job_id]["status"] = "processing"
                active_ai_render_jobs[job_id]["started_at"] = datetime.now().isoformat()
                active_ai_render_jobs[job_id]["progress"] = 20
                eta_minutes = _estimate_eta_minutes(20)
                active_ai_render_jobs[job_id]["estimated_eta_minutes"] = eta_minutes
                active_ai_render_jobs[job_id]["estimated_wait_minutes"] = eta_minutes
                active_ai_render_jobs[job_id]["message"] = _eta_message(eta_minutes)
                active_ai_render_jobs[job_id]["current_step"] = "rendering"
                active_ai_render_jobs[job_id]["queue_position"] = 0
                _refresh_queue_positions_locked()

        eta_minutes = _estimate_eta_minutes(20)
        _send_status_update(
            endpoint_url=CALLBACK_API_URL,
            project_id=project_id,
            gallery_id=gallery_id,
            user_id=user_id,
            job_id=job_id,
            status="processing",
            step="rendering",
            progress=20,
            message=_eta_message(eta_minutes),
            estimated_eta_minutes=eta_minutes,
            details={
                "estimated_eta_minutes": eta_minutes,
                "estimated_wait_minutes": eta_minutes,
                "progress_note": "rendering",
            },
        )

        source_image = Image.open(input_path).convert("RGB")
        rendered_image = _render_image(source_image)
        rendered_image.save(output_path, format="PNG")
        print(f"{COLOR_GREEN}AI render saved: {output_path}{COLOR_RESET}")

        with queue_lock:
            if job_id in active_ai_render_jobs:
                active_ai_render_jobs[job_id]["progress"] = 80
                eta_minutes = _estimate_eta_minutes(80)
                active_ai_render_jobs[job_id]["estimated_eta_minutes"] = eta_minutes
                active_ai_render_jobs[job_id]["estimated_wait_minutes"] = eta_minutes
                active_ai_render_jobs[job_id]["message"] = _eta_message(eta_minutes)
                active_ai_render_jobs[job_id]["current_step"] = "uploading"

        eta_minutes = _estimate_eta_minutes(80)
        _send_status_update(
            endpoint_url=CALLBACK_API_URL,
            project_id=project_id,
            gallery_id=gallery_id,
            user_id=user_id,
            job_id=job_id,
            status="processing",
            step="uploading",
            progress=80,
            message=_eta_message(eta_minutes),
            estimated_eta_minutes=eta_minutes,
            details={
                "estimated_eta_minutes": eta_minutes,
                "estimated_wait_minutes": eta_minutes,
                "progress_note": "uploading",
            },
        )

        blob_url = _upload_to_blob_storage(output_path, blob_container=AI_RENDER_BLOB_CONTAINER)
        if not blob_url:
            raise RuntimeError("Failed to upload rendered image to blob storage")

        with queue_lock:
            if job_id in active_ai_render_jobs:
                active_ai_render_jobs[job_id]["status"] = "completed"
                active_ai_render_jobs[job_id]["completed_at"] = datetime.now().isoformat()
                active_ai_render_jobs[job_id]["progress"] = 100
                active_ai_render_jobs[job_id]["message"] = "AI render completed successfully."
                active_ai_render_jobs[job_id]["current_step"] = "completed"
                active_ai_render_jobs[job_id]["image_url"] = blob_url

        _send_status_update(
            endpoint_url=UPLOAD_API_URL,
            project_id=project_id,
            gallery_id=gallery_id,
            user_id=user_id,
            job_id=job_id,
            status="completed",
            step="completed",
            progress=100,
            message="AI render completed successfully.",
            image_url=blob_url,
        )

        response_body = json.dumps(
            {
                "status": "completed",
                "job_id": job_id,
                "ProjectId": project_id,
                "Id": gallery_id,
                "UserId": user_id,
                "ImageUrl": blob_url,
                "output_filename": os.path.basename(output_path),
            }
        )
        _save_request_log(
            db,
            user_email=user_email,
            project_id=project_id,
            gallery_id=gallery_id,
            user_id=user_id,
            filename=original_filename,
            status_code=200,
            response_body=response_body,
            duration_ms=round((time.monotonic() - start_time) * 1000, 3),
            client_host=job_data.get("client_host"),
            path="/ai-render/convert-day/background",
        )
    except Exception as exc:
        error_message = str(exc)
        print(f"{COLOR_RED}AI render background task failed: {error_message}{COLOR_RESET}")
        traceback.print_exc()
        with queue_lock:
            if job_id in active_ai_render_jobs:
                active_ai_render_jobs[job_id]["status"] = "failed"
                active_ai_render_jobs[job_id]["failed_at"] = datetime.now().isoformat()
                active_ai_render_jobs[job_id]["progress"] = 0
                active_ai_render_jobs[job_id]["message"] = error_message
                active_ai_render_jobs[job_id]["current_step"] = "error"
                active_ai_render_jobs[job_id]["error"] = error_message

        _send_status_update(
            endpoint_url=UPLOAD_API_URL or CALLBACK_API_URL,
            project_id=project_id,
            gallery_id=gallery_id,
            user_id=user_id,
            job_id=job_id,
            status="error",
            step="error",
            progress=0,
            message=f"AI render failed: {error_message}",
        )

        _save_request_log(
            db,
            user_email=user_email,
            project_id=project_id,
            gallery_id=gallery_id,
            user_id=user_id,
            filename=original_filename,
            status_code=500,
            response_body=json.dumps({"status": "failed", "job_id": job_id, "error": error_message}),
            duration_ms=round((time.monotonic() - start_time) * 1000, 3),
            client_host=job_data.get("client_host"),
            path="/ai-render/convert-day/background",
        )
    finally:
        db.close()


def _ai_render_queue_worker() -> None:
    print(f"{COLOR_GREEN}AI Render Queue Worker Started{COLOR_RESET}")
    while not is_shutting_down:
        try:
            if is_paused:
                time.sleep(1)
                continue
            try:
                job_data = ai_render_queue.get(timeout=1)
            except queue.Empty:
                continue
            render_start = time.monotonic()
            _background_ai_render_task(job_data)
            render_duration = time.monotonic() - render_start
            # Only record duration for jobs that actually completed (not failed)
            with queue_lock:
                job_info = active_ai_render_jobs.get(job_data.get("job_id", ""), {})
                if job_info.get("status") == "completed":
                    _record_render_duration(render_duration)
            ai_render_queue.task_done()
        except Exception as exc:
            print(f"{COLOR_RED}AI render worker error: {exc}{COLOR_RESET}")
            try:
                ai_render_queue.task_done()
            except Exception:
                pass


@app.get("/")
async def root():
    return {
        "message": "AI render service is online.",
        "database": _get_database_status(),
        "blob_container": AI_RENDER_BLOB_CONTAINER,
        "auth_endpoints": {
            "register": "/auth/register",
            "token": "/auth/token",
            "api_key": "/auth/api-key",
            "me": "/auth/me",
        },
        "workflow": [
            "request accepted",
            "queued",
            "status callback",
            "background render",
            "blob upload",
            "final link callback",
        ],
    }


@app.get("/ai-render/convert-day")
async def ai_render_info():
    return {
        "service": "ai render",
        "database": _get_database_status(),
        "blob_container": AI_RENDER_BLOB_CONTAINER,
        "callback_api_url": CALLBACK_API_URL,
        "upload_api_url": UPLOAD_API_URL,
        "authentication": {
            "type": "X-API-Key header",
            "register": "/auth/register",
            "token": "/auth/token",
            "api_key": "/auth/api-key",
            "me": "/auth/me",
        },
        "required_query": ["ProjectId", "Id", "UserId"],
        "required_form_data": ["image"],
        "accepted_image_type": "image/png",
        "status_endpoint": "/job-status/{job_id}",
        "queue_endpoint": "/queue-status",
        "endpoint": "/ai-render/convert-day/",
    }


@app.get("/ai-render/")
def ai_render_root():
    return _engine_health_payload()


@app.get("/health")
def health():
    return _engine_health_payload()


@app.get("/ai-render/health")
def ai_render_health():
    return _engine_health_payload()


@app.get("/job-status/{job_id}")
def get_job_status(job_id: str, current_user: CurrentUser):
    with queue_lock:
        job_info = active_ai_render_jobs.get(job_id)
        if not job_info:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        response = dict(job_info)

    response["job_id"] = job_id
    response["current_queue_size"] = ai_render_queue.qsize()
    return JSONResponse(status_code=200, content=response)


@app.get("/ai-render/job-status/{job_id}")
def get_ai_render_job_status(job_id: str, current_user: CurrentUser):
    return get_job_status(job_id, current_user)


@app.get("/queue-status")
def get_queue_status(current_user: CurrentUser):
    return JSONResponse(
        status_code=200,
        content={
            "queue_size": ai_render_queue.qsize(),
            "active_jobs_count": len(_queue_snapshot()),
            "jobs": _queue_snapshot(),
            "is_paused": is_paused,
        },
    )


@app.get("/queue-status-public")
def get_queue_status_public():
    return get_queue_status_public_alias()


@app.get("/ai-render/queue-status-public")
def get_queue_status_public_alias():
    return JSONResponse(
        status_code=200,
        content={
            "queue_size": ai_render_queue.qsize(),
            "active_jobs_count": len(_queue_snapshot()),
            "jobs": _queue_snapshot(),
            "is_paused": is_paused,
        },
    )


@app.get("/ai-render/queue-status")
def get_ai_render_queue_status():
    return get_queue_status_public_alias()


@app.post("/admin/toggle-pause")
def toggle_pause(current_user: CurrentUser):
    global is_paused
    with queue_lock:
        is_paused = not is_paused
    status_text = "PAUSED" if is_paused else "ACTIVE"
    return {"status": "success", "is_paused": is_paused, "message": f"Engine is now {status_text}"}


@app.post("/convert-day/")
@app.post("/convert-day")
@app.post("/ai-render/convert-day/")
@app.post("/ai-render/convert-day")
async def ai_render(
    request: Request,
    current_user: CurrentUser,
    project_id: int = Query(..., alias="ProjectId", description="The master Project ID"),
    id: int = Query(..., alias="Id", description="The specific gallery item ID"),
    user_id: int = Query(..., alias="UserId", description="The user ID"),
    image: UploadFile = File(..., description="PNG image file to convert"),
    db: Session = Depends(_get_db),
):
    _ensure_worker_started()

    if image.content_type not in {"image/png", "image/x-png"}:
        raise HTTPException(status_code=400, detail="Only PNG image uploads are supported for ai render.")
    if not image.filename:
        raise HTTPException(status_code=400, detail="Image filename is required.")

    file_bytes = await image.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    file_size_mb = len(file_bytes) / (1024 * 1024)
    if file_size_mb > AI_RENDER_MAX_FILE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File size ({file_size_mb:.2f} MB) exceeds maximum allowed size of {AI_RENDER_MAX_FILE_MB:.0f} MB",
        )

    try:
        Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid PNG image: {exc}") from exc

    job_id = str(uuid.uuid4())
    input_path = INPUT_DIR / f"{job_id}_{Path(image.filename).stem}.png"
    output_path = OUTPUT_DIR / f"{job_id}_render.png"
    input_path.write_bytes(file_bytes)
    processing_count = sum(1 for job in active_ai_render_jobs.values() if job.get("status") == "processing")
    waiting_count = sum(
        1
        for job in active_ai_render_jobs.values()
        if job.get("status") in ("queued", "waiting_for_engine", "forwarded")
    )
    initial_queue_position = processing_count + waiting_count + 1
    initial_eta_minutes = _estimate_eta_minutes(0, initial_queue_position)

    with queue_lock:
        active_ai_render_jobs[job_id] = {
            "status": "queued",
            "project_id": project_id,
            "gallery_id": id,
            "user_id": user_id,
            "user_email": current_user.email,
            "queued_at": datetime.now().isoformat(),
            "progress": 0,
            "message": _eta_message(initial_eta_minutes),
            "current_step": "queued",
            "input_filename": image.filename,
            "output_filename": output_path.name,
            "queue_position": initial_queue_position,
        }
        _refresh_queue_positions_locked()
        queue_position = active_ai_render_jobs[job_id]["queue_position"]
        estimated_eta_minutes = _estimate_eta_minutes(0, queue_position)
        active_ai_render_jobs[job_id]["estimated_eta_minutes"] = estimated_eta_minutes
        active_ai_render_jobs[job_id]["estimated_wait_minutes"] = estimated_eta_minutes
        active_ai_render_jobs[job_id]["message"] = _eta_message(estimated_eta_minutes)

    job_data = {
        "job_id": job_id,
        "project_id": project_id,
        "gallery_id": id,
        "user_id": user_id,
        "user_email": current_user.email,
        "filename": image.filename,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "client_host": request.client.host if request.client else None,
    }
    ai_render_queue.put(job_data)

    _send_status_update(
        endpoint_url=CALLBACK_API_URL,
        project_id=project_id,
        gallery_id=id,
        user_id=user_id,
        job_id=job_id,
        status="queued",
        step="queued",
        progress=0,
        message=_eta_message(estimated_eta_minutes),
        estimated_eta_minutes=estimated_eta_minutes,
        details={
            "queue_position": queue_position,
            "estimated_eta_minutes": estimated_eta_minutes,
            "estimated_wait_minutes": estimated_eta_minutes,
        },
    )

    accepted_response = {
        "success": True,
        "message": _eta_message(estimated_eta_minutes),
        "job_id": job_id,
        "status": "queued",
        "ProjectId": project_id,
        "Id": id,
        "UserId": user_id,
        "queue_position": queue_position,
        "estimated_eta_minutes": estimated_eta_minutes,
        "estimated_wait_minutes": estimated_eta_minutes,
    }

    _save_request_log(
        db,
        user_email=current_user.email,
        project_id=project_id,
        gallery_id=id,
        user_id=user_id,
        filename=image.filename,
        status_code=202,
        response_body=json.dumps(accepted_response),
        duration_ms=0,
        client_host=request.client.host if request.client else None,
    )

    return JSONResponse(status_code=202, content=accepted_response)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)