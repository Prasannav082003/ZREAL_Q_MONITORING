import asyncio
import os
import logging
import httpx
import re
import heapq
import math
from dataclasses import dataclass
from fastapi import FastAPI, HTTPException, BackgroundTasks, Body, Depends, Query, Header, status, Form
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, List, Any
from dotenv import load_dotenv
from uuid import uuid4
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
import zipfile
import io
import shutil
import json
from pathlib import Path
from threading import Lock

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Import App Modules for DB and Models
from app.database import models, session
from app.routers import auth as auth_router

# --- Shared Services ---
from app.services.lock_manager import render_lock_manager
from app.services.ai_queue_intelligence import ai_queue_intelligence

# Load configuration
load_dotenv()

MONITOR_PORT = int(os.getenv("MONITOR_PORT", 8000))
DASHBOARD_URL = os.getenv("DASHBOARD_URL", "http://localhost:3000")
UPLOAD_API_URL = os.getenv("UPLOAD_API_URL", "").strip()
VIDEO_UPLOAD_API_URL = os.getenv("VIDEO_UPLOAD_API_URL", "").strip()
STATUS_API_KEY = os.getenv("API_KEY", "").strip()
USE_STATUS_API_KEY = os.getenv("USE_API_KEY", "false").strip().lower() in {"1", "true", "yes", "on"}
STATUS_API_KEY_HEADER = os.getenv("STATUS_API_KEY_HEADER", "ZRealtyServiceApiKey").strip() or "ZRealtyServiceApiKey"
SUGGESTION_DIR = os.getenv("SUGGESTION_DIR", "suggestion").strip() or "suggestion"


def _plan_priority_value(plan_id: int) -> int:
    """
    Reads the plan queue priority from .env.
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

# AI Render Engine Configuration
AI_RENDER_ENGINE_URL = os.getenv("AI_RENDER_ENGINE_URL", f"http://localhost:{MONITOR_PORT}").strip().rstrip("/")
AI_RENDER_ENGINE_API_KEY = os.getenv("AI_RENDER_ENGINE_API_KEY", "").strip()
AI_RENDER_POLL_INTERVAL = max(5, int(os.getenv("AI_RENDER_POLL_INTERVAL", "10")))
EXTERNAL_AI_RENDER_ENGINE_URL = os.getenv("FALLBACK_AI_RENDER_ENGINE_URL", "").strip().rstrip("/")
EXTERNAL_AI_RENDER_ENGINE_API_KEY = os.getenv("FALLBACK_AI_RENDER_ENGINE_API_KEY", "").strip()
SUGGESTION_REPORT_FILENAME = "suggestion_report.pdf"
SUGGESTION_WAIT_THRESHOLD_MINUTES = max(
    1.0,
    float(os.getenv("SUGGESTION_WAIT_THRESHOLD_MINUTES", "5")),
)
SUGGESTION_TARGET_UTILIZATION = min(
    0.95,
    max(0.55, float(os.getenv("SUGGESTION_TARGET_UTILIZATION", "0.8"))),
)

DEFAULT_DURATION_SECONDS = {
    "image": 4 * 60.0,
    "video": 8 * 60.0,
    "ai_render": 3 * 60.0,
}
START_TIME_BUFFER_SECONDS = {
    "image": 5 * 60.0,
    "video": 7 * 60.0,
    "ai_render": 2 * 60.0,
}
MINIMUM_REMAINING_SECONDS = 30.0
REPORT_FALLBACK_SAMPLE_COUNT = 15
IMAGE_QUALITY_FACTORS = {
    "FAST_PREVIEW": 0.45,
    "LOW": 0.55,
    "MEDIUM": 0.7,
    "HD": 0.9,
    "FULL HD": 1.05,
    "FULLHD": 1.05,
    "2K": 1.15,
    "QUAD HD": 1.2,
    "QUADHD": 1.2,
    "4K": 1.4,
    "6K": 1.8,
    "8K": 2.2,
    "12K": 3.0,
}

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Monitor")

FAILED_RENDER_MESSAGE = "Sorry, render failed"


def format_render_eta(minutes: float) -> str:
    total_minutes = max(0, int(round(minutes)))

    if total_minutes == 0:
        return "0 min"

    def _plural(value: int, singular: str, plural: Optional[str] = None) -> str:
        suffix = singular if value == 1 else (plural or f"{singular}s")
        return f"{value} {suffix}"

    if total_minutes >= 24 * 60:
        days, remainder = divmod(total_minutes, 24 * 60)
        hours, mins = divmod(remainder, 60)
        parts = [_plural(days, "day")]
        if hours:
            parts.append(_plural(hours, "hr"))
        if mins:
            parts.append(_plural(mins, "min"))
        return " ".join(parts)

    if total_minutes >= 60:
        hours, mins = divmod(total_minutes, 60)
        parts = [_plural(hours, "hr")]
        if mins:
            parts.append(_plural(mins, "min"))
        return " ".join(parts)

    return _plural(total_minutes, "min")

def _normalize_engine_4k_ai_url(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if not url:
        return ""
    return url[:-len("/ai-render")] if url.endswith("/ai-render") else url


def load_engine_configs() -> List[Dict[str, str]]:
    """
    Loads engine configs from environment variables.
    Priority:
      1) ENGINES_JSON (list of {name,url,api_key,ai_url,ai_key})
      2) Indexed vars: 
         - ENGINE_N_URL or ENGINE_N_4K_URL, ENGINE_N_API_KEY or ENGINE_N_4K_KEY
         - ENGINE_N_AI_URL, ENGINE_N_AI_KEY
      3) Legacy vars: A5000_SERVER_SERVICE_URL / ADA4000_SERVER_SERVICE_URL
    """
    configs: List[Dict[str, str]] = []
    seen_4k_urls: set = set()
    seen_ai_urls: set = set()

    def add_config(name: str, url_4k: str, key_4k: str, url_ai: str, key_ai: str):
        if not url_4k and not url_ai:
            return
        
        config = {"name": name}
        
        if url_4k:
            norm_4k = url_4k.rstrip("/")
            if norm_4k in seen_4k_urls:
                logger.warning(f"Duplicate 4K engine URL ignored: {url_4k}")
            else:
                seen_4k_urls.add(norm_4k)
                config.update({
                    "url": url_4k, # Legacy compatibility
                    "api_key": key_4k or "", # Legacy compatibility
                    "4k_url": url_4k,
                    "4k_key": key_4k or ""
                })
        
        if url_ai:
            norm_ai = url_ai.rstrip("/")
            if norm_ai in seen_ai_urls:
                logger.warning(f"Duplicate AI engine URL ignored: {url_ai}")
            else:
                seen_ai_urls.add(norm_ai)
                config.update({
                    "ai_url": url_ai,
                    "ai_key": key_ai or key_4k or ""
                })
        
        configs.append(config)

    # 1) JSON list config
    engines_json = os.getenv("ENGINES_JSON", "").strip()
    if engines_json:
        try:
            data = json.loads(engines_json)
            if isinstance(data, list):
                for i, item in enumerate(data):
                    if not isinstance(item, dict):
                        continue
                    name = (item.get("name") or f"Engine {i+1}").strip()
                    url_4k = (item.get("4k_url") or item.get("url") or "").strip()
                    key_4k = (item.get("4k_key") or item.get("api_key") or "").strip()
                    url_ai = (item.get("ai_url") or "").strip()
                    key_ai = (item.get("ai_key") or "").strip()
                    if not url_ai and url_4k:
                        url_ai = _normalize_engine_4k_ai_url(url_4k)
                    add_config(name, url_4k, key_4k, url_ai, key_ai)
        except Exception as e:
            logger.warning(f"Failed to parse ENGINES_JSON: {e}")

    # 2) Indexed vars (ENGINE_1_URL, ENGINE_2_URL, ...)
    indexed_indices = set()
    for key in os.environ.keys():
        match = re.match(r"^ENGINE_(\d+)_(URL|4K_URL|AI_URL)$", key)
        if match:
            indexed_indices.add(int(match.group(1)))

    for idx in sorted(list(indexed_indices)):
        name = os.getenv(f"ENGINE_{idx}_NAME", "").strip() or f"Engine {idx}"
        url_4k = (os.getenv(f"ENGINE_{idx}_4K_URL") or os.getenv(f"ENGINE_{idx}_URL", "")).strip()
        key_4k = (os.getenv(f"ENGINE_{idx}_4K_KEY") or os.getenv(f"ENGINE_{idx}_API_KEY", "")).strip()
        url_ai = os.getenv(f"ENGINE_{idx}_AI_URL", "").strip()
        key_ai = os.getenv(f"ENGINE_{idx}_AI_KEY", "").strip()
        if not url_ai and url_4k:
            url_ai = _normalize_engine_4k_ai_url(url_4k)
            if not key_ai:
                key_ai = key_4k
        add_config(name, url_4k, key_4k, url_ai, key_ai)

    # 3) Legacy vars (backwards compatibility)
    a5000_url_env = os.getenv("A5000_SERVER_SERVICE_URL")
    if a5000_url_env is not None:
        add_config(
            "A5000 Server",
            a5000_url_env.strip(),
            os.getenv("A5000_ENGINE_API_KEY", "").strip(),
            "", ""
        )
    elif not configs:
        # No local engines by default anymore. 4K engines must be explicitly configured.
        pass

    ada_url_env = os.getenv("ADA4000_SERVER_SERVICE_URL")
    if ada_url_env is not None:
        add_config(
            "Ada 4000 Server",
            ada_url_env.strip(),
            os.getenv("ADA4000_ENGINE_API_KEY", "").strip(),
            "", ""
        )

    return configs

# Engine Configs
ENGINES_CONFIG = load_engine_configs()

if not EXTERNAL_AI_RENDER_ENGINE_URL:
    for cfg in ENGINES_CONFIG:
        derived_ai_url = (cfg.get("ai_url") or "").strip() or _normalize_engine_4k_ai_url(cfg.get("url", ""))
        if derived_ai_url:
            EXTERNAL_AI_RENDER_ENGINE_URL = derived_ai_url.rstrip("/")
            EXTERNAL_AI_RENDER_ENGINE_API_KEY = (
                cfg.get("ai_key")
                or cfg.get("4k_key")
                or cfg.get("api_key")
                or ""
            ).strip()
            break

if not ENGINES_CONFIG:
    logger.warning("No engines configured. The queue will accept jobs but nothing will process them.")
else:
    logger.info(f"Loaded {len(ENGINES_CONFIG)} engine(s) from environment.")
    for cfg in ENGINES_CONFIG:
        logger.info(f"Engine: {cfg.get('name')} -> {cfg.get('url')}")

app = FastAPI(title="Render Monitor System")

# Include Auth Router
app.include_router(auth_router.router, prefix="/auth", tags=["authentication"])

# Include embedded AI Render Engine
import ai_render_worker
app.include_router(ai_render_worker.ai_router)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Data Models ---
class RenderJob(BaseModel):
    id: str
    type: str  # 'video' or 'image'
    project_id: int
    gallery_id: int
    user_id: int
    payload: Dict[str, Any] = Field(default_factory=dict)
    status: str  # 'queued', 'processing', 'completed', 'failed'
    created_at: str
    plan_id: int = 1
    plan_name: str = "Free"
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    queue_position: Optional[int] = None
    estimated_wait_minutes: Optional[float] = None
    estimated_duration_minutes: Optional[float] = None
    estimated_completion_minutes: Optional[float] = None
    estimated_wait_min_minutes: Optional[float] = None
    estimated_wait_max_minutes: Optional[float] = None
    estimated_duration_min_minutes: Optional[float] = None
    estimated_duration_max_minutes: Optional[float] = None
    last_external_status_signature: Optional[str] = None
    result: Optional[Dict[str, Any]] = None



class LoginSchema(BaseModel):
    username: str
    password: str

# --- Constants ---
TEMP_JOB_DIR = "temp_endpoints"
os.makedirs(TEMP_JOB_DIR, exist_ok=True)
os.makedirs(SUGGESTION_DIR, exist_ok=True)


class QueueIntelligence:
    def __init__(self):
        self.samples: List[Dict[str, Any]] = []
        self.sample_keys: set[str] = set()
        self._lock = Lock()

    @staticmethod
    def _parse_timestamp(value: Optional[str]) -> Optional[datetime]:
        if not value or value == "-":
            return None
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None

    @staticmethod
    def _safe_seconds(start: Optional[datetime], end: Optional[datetime]) -> Optional[float]:
        if not start or not end:
            return None
        return max(0.0, (end - start).total_seconds())

    @staticmethod
    def _estimated_start_buffer_seconds(job_type: str) -> float:
        return START_TIME_BUFFER_SECONDS.get((job_type or "").lower(), 0.0)

    @staticmethod
    def _format_clock_time(value: datetime) -> str:
        return value.strftime("%I:%M %p").lstrip("0") or value.strftime("%I:%M %p")

    def _append_sample(self, sample: Dict[str, Any]):
        sample_key = sample["job_id"]
        with self._lock:
            if sample_key in self.sample_keys:
                return
            self.sample_keys.add(sample_key)
            self.samples.append(sample)
            self.samples = self.samples[-500:]

    def load_history_from_artifacts(self, temp_job_dir: str):
        details_paths = Path(temp_job_dir).glob("*/details.txt")
        for details_path in details_paths:
            parsed = self._parse_details_file(details_path)
            if parsed:
                self._append_sample(parsed)

    def _parse_details_file(self, details_path: Path) -> Optional[Dict[str, Any]]:
        try:
            raw = details_path.read_text(encoding="utf-8")
        except OSError:
            return None

        parsed: Dict[str, str] = {}
        for line in raw.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            parsed[key.strip().lower().replace(" ", "_")] = value.strip()

        job_id = parsed.get("job_id")
        job_type = (parsed.get("type") or "").lower()
        status_value = (parsed.get("status") or "").lower()
        if not job_id or job_type not in DEFAULT_DURATION_SECONDS:
            return None

        queued_at = self._parse_timestamp(parsed.get("queued_at"))
        started_at = self._parse_timestamp(parsed.get("started_at"))
        completed_at = self._parse_timestamp(parsed.get("completed_at"))

        return {
            "job_id": job_id,
            "type": job_type,
            "status": status_value or "unknown",
            "queued_at": queued_at.isoformat() if queued_at else None,
            "started_at": started_at.isoformat() if started_at else None,
            "wait_seconds": self._safe_seconds(queued_at, started_at),
            "processing_seconds": self._safe_seconds(started_at, completed_at),
            "turnaround_seconds": self._safe_seconds(queued_at, completed_at),
            "completed_at": completed_at.isoformat() if completed_at else None,
        }

    def record_terminal_job(self, job: RenderJob):
        queued_at = self._parse_timestamp(job.created_at)
        started_at = self._parse_timestamp(job.started_at)
        completed_at = self._parse_timestamp(job.completed_at)
        sample = {
            "job_id": job.id,
            "type": job.type.lower(),
            "status": job.status.lower(),
            "queued_at": queued_at.isoformat() if queued_at else None,
            "started_at": started_at.isoformat() if started_at else None,
            "wait_seconds": self._safe_seconds(queued_at, started_at),
            "processing_seconds": self._safe_seconds(started_at, completed_at),
            "turnaround_seconds": self._safe_seconds(queued_at, completed_at),
            "completed_at": completed_at.isoformat() if completed_at else None,
        }
        self._append_sample(sample)

    def snapshot_samples(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.samples)

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _parse_json_like(value: Any) -> Any:
        if isinstance(value, (dict, list)):
            return value
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return None
        return None

    def _count_nested_nodes(self, value: Any, depth: int = 0) -> int:
        if depth > 8:
            return 0
        if isinstance(value, dict):
            return len(value) + sum(self._count_nested_nodes(v, depth + 1) for v in value.values())
        if isinstance(value, list):
            return len(value) + sum(self._count_nested_nodes(v, depth + 1) for v in value)
        return 1

    def _scene_complexity_factor(self, payload: Dict[str, Any]) -> float:
        floor_plan = self._parse_json_like(payload.get("floor_plan_data"))
        camera_data = self._parse_json_like(payload.get("threejs_camera")) or payload.get("threejs_camera")
        node_count = self._count_nested_nodes(floor_plan) if floor_plan is not None else 0
        camera_points = self._count_nested_nodes(camera_data) if camera_data is not None else 0
        script_length = len(str(payload.get("blender_script", "")))
        complexity_score = (
            min(2.0, node_count / 180.0)
            + min(0.4, camera_points / 80.0)
            + min(0.6, script_length / 15000.0)
        )
        return 1.0 + complexity_score

    def estimate_job_duration_range_seconds(self, job_type: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
        normalized = (job_type or "").lower()
        payload = payload or {}
        historical_center = self.estimate_duration_seconds(normalized)

        if normalized == "video":
            animation = payload.get("video_animation") or {}
            duration_seconds = max(1.0, self._safe_float(animation.get("duration_seconds"), 5.0))
            fps = max(1.0, self._safe_float(animation.get("fps"), 30.0))
            quality = str(payload.get("render_quality", "HD")).upper().strip()
            quality_factor = IMAGE_QUALITY_FACTORS.get(quality, 1.0)
            video_workload = duration_seconds * (fps / 24.0) * quality_factor
            payload_center = max(DEFAULT_DURATION_SECONDS["video"], video_workload * 10.0)
            min_seconds = payload_center * 0.75
            max_seconds = payload_center * 1.35
        else:
            quality = str(payload.get("render_quality", "HD")).upper().strip()
            quality_factor = IMAGE_QUALITY_FACTORS.get(quality, 1.0)
            aspect_ratio = str(payload.get("aspect_ratio", "16:9")).strip()
            aspect_factor = 1.15 if aspect_ratio in {"9:16", "1:1"} else 1.0
            complexity_factor = self._scene_complexity_factor(payload)
            payload_center = DEFAULT_DURATION_SECONDS["image"] * quality_factor * aspect_factor * complexity_factor
            min_seconds = payload_center * 0.72
            max_seconds = payload_center * 1.38

        blended_center = max(
            MINIMUM_REMAINING_SECONDS,
            (historical_center * 0.55) + (payload_center * 0.45),
        )
        min_seconds = max(MINIMUM_REMAINING_SECONDS, min(min_seconds, blended_center * 0.9))
        max_seconds = max(blended_center * 1.15, max_seconds)

        return {
            "min_seconds": round(min_seconds, 2),
            "expected_seconds": round(blended_center, 2),
            "max_seconds": round(max_seconds, 2),
        }

    def estimate_duration_seconds(self, job_type: str) -> float:
        normalized = (job_type or "").lower()
        default_value = DEFAULT_DURATION_SECONDS.get(normalized, DEFAULT_DURATION_SECONDS["image"])

        with self._lock:
            exact_matches = [
                sample["processing_seconds"]
                for sample in self.samples
                if sample.get("type") == normalized
                and sample.get("status") == "completed"
                and sample.get("processing_seconds")
            ]
            global_matches = [
                sample["processing_seconds"]
                for sample in self.samples
                if sample.get("status") == "completed" and sample.get("processing_seconds")
            ]

        selected = exact_matches[-25:] or global_matches[-25:]
        if not selected:
            return default_value

        arr = np.array(selected, dtype=float)
        weights = np.linspace(1.0, 2.2, num=len(arr))
        weighted_average = float(np.average(arr, weights=weights))
        return max(MINIMUM_REMAINING_SECONDS, weighted_average)

    def estimate_remaining_seconds(self, job: RenderJob) -> float:
        estimated_total = self.estimate_job_duration_range_seconds(job.type, job.payload)["expected_seconds"]
        started_at = self._parse_timestamp(job.started_at)
        if not started_at:
            return estimated_total

        elapsed = max(0.0, (datetime.now() - started_at).total_seconds())
        progress_value = 0
        if job.result:
            try:
                progress_value = int(job.result.get("progress", 0) or 0)
            except (TypeError, ValueError):
                progress_value = 0

        if 0 < progress_value < 100 and elapsed > 0:
            progress_projection = elapsed * ((100 - progress_value) / progress_value)
            average_projection = max(MINIMUM_REMAINING_SECONDS, estimated_total - elapsed)
            return max(
                MINIMUM_REMAINING_SECONDS,
                min(progress_projection, average_projection * 1.5),
            )

        return max(MINIMUM_REMAINING_SECONDS, estimated_total - elapsed)

    def estimate_remaining_range_seconds(self, job: RenderJob) -> Dict[str, float]:
        duration_range = self.estimate_job_duration_range_seconds(job.type, job.payload)
        started_at = self._parse_timestamp(job.started_at)
        if not started_at:
            return duration_range

        elapsed = max(0.0, (datetime.now() - started_at).total_seconds())
        progress_value = 0.0
        if job.result:
            progress_value = self._safe_float(job.result.get("progress", 0), 0.0)

        def _remaining(total_seconds: float) -> float:
            if 0 < progress_value < 100:
                projected = elapsed * ((100.0 - progress_value) / progress_value)
                return max(MINIMUM_REMAINING_SECONDS, min(projected, max(MINIMUM_REMAINING_SECONDS, total_seconds - elapsed) * 1.6))
            return max(MINIMUM_REMAINING_SECONDS, total_seconds - elapsed)

        return {
            "min_seconds": round(_remaining(duration_range["min_seconds"]), 2),
            "expected_seconds": round(_remaining(duration_range["expected_seconds"]), 2),
            "max_seconds": round(_remaining(duration_range["max_seconds"]), 2),
        }

    def build_queue_predictions(
        self,
        queued_jobs: List[RenderJob],
        active_jobs: List[RenderJob],
        engine_capacity: int,
    ) -> Dict[str, Dict[str, Any]]:
        predictions: Dict[str, Dict[str, Any]] = {}
        capacity = max(1, engine_capacity)

        min_heap: List[float] = []
        expected_heap: List[float] = []
        max_heap: List[float] = []
        busy_slots = min(len(active_jobs), capacity)
        for active_job in active_jobs[:busy_slots]:
            remaining = self.estimate_remaining_range_seconds(active_job)
            heapq.heappush(min_heap, remaining["min_seconds"])
            heapq.heappush(expected_heap, remaining["expected_seconds"])
            heapq.heappush(max_heap, remaining["max_seconds"])

        idle_slots = max(0, capacity - busy_slots)
        for _ in range(idle_slots):
            heapq.heappush(min_heap, 0.0)
            heapq.heappush(expected_heap, 0.0)
            heapq.heappush(max_heap, 0.0)

        if not expected_heap:
            heapq.heappush(min_heap, 0.0)
            heapq.heappush(expected_heap, 0.0)
            heapq.heappush(max_heap, 0.0)

        for index, queued_job in enumerate(queued_jobs):
            estimated_wait_min_seconds = heapq.heappop(min_heap)
            estimated_wait_seconds = heapq.heappop(expected_heap)
            estimated_wait_max_seconds = heapq.heappop(max_heap)
            duration_range = self.estimate_job_duration_range_seconds(queued_job.type, queued_job.payload)
            heapq.heappush(min_heap, estimated_wait_min_seconds + duration_range["min_seconds"])
            heapq.heappush(expected_heap, estimated_wait_seconds + duration_range["expected_seconds"])
            heapq.heappush(max_heap, estimated_wait_max_seconds + duration_range["max_seconds"])

            start_buffer_seconds = self._estimated_start_buffer_seconds(queued_job.type)
            buffered_wait_min_seconds = estimated_wait_min_seconds + start_buffer_seconds
            buffered_wait_seconds = estimated_wait_seconds + start_buffer_seconds
            buffered_wait_max_seconds = estimated_wait_max_seconds + start_buffer_seconds

            wait_minutes = round(buffered_wait_seconds / 60.0, 1)
            wait_min_minutes = round(buffered_wait_min_seconds / 60.0, 1)
            wait_max_minutes = round(buffered_wait_max_seconds / 60.0, 1)
            duration_minutes = round(duration_range["expected_seconds"] / 60.0, 1)
            duration_min_minutes = round(duration_range["min_seconds"] / 60.0, 1)
            duration_max_minutes = round(duration_range["max_seconds"] / 60.0, 1)
            completion_min_minutes = round((buffered_wait_min_seconds + duration_range["min_seconds"]) / 60.0, 1)
            completion_minutes = round((buffered_wait_seconds + duration_range["expected_seconds"]) / 60.0, 1)
            completion_max_minutes_raw = round((buffered_wait_max_seconds + duration_range["max_seconds"]) / 60.0, 1)
            completion_max_minutes = max(completion_min_minutes, completion_max_minutes_raw)
            current_time = datetime.now()
            start_at = current_time + timedelta(seconds=buffered_wait_seconds)
            if _is_ai_render_type(queued_job.type):
                message = "AI render queued."
            else:
                message = f"Your render will be ready in {format_render_eta(completion_minutes)}"

            predictions[queued_job.id] = {
                "queue_position": index + 1,
                "jobs_ahead": index,
                "plan_id": queued_job.plan_id,
                "plan_name": queued_job.plan_name,
                "estimated_wait_min_seconds": round(buffered_wait_min_seconds, 2),
                "estimated_wait_seconds": round(buffered_wait_seconds, 2),
                "estimated_wait_max_seconds": round(buffered_wait_max_seconds, 2),
                "estimated_wait_min_minutes": wait_min_minutes,
                "estimated_wait_minutes": wait_minutes,
                "estimated_wait_max_minutes": wait_max_minutes,
                "estimated_duration_min_seconds": duration_range["min_seconds"],
                "estimated_duration_seconds": duration_range["expected_seconds"],
                "estimated_duration_max_seconds": duration_range["max_seconds"],
                "estimated_duration_min_minutes": duration_min_minutes,
                "estimated_duration_minutes": duration_minutes,
                "estimated_duration_max_minutes": duration_max_minutes,
                "estimated_completion_min_minutes": completion_min_minutes,
                "estimated_completion_minutes": completion_minutes,
                "estimated_completion_max_minutes": completion_max_minutes,
                "estimated_start_at": start_at.isoformat(),
                "message": message,
                "engine_capacity": capacity,
                "render_quality": str(queued_job.payload.get("render_quality", "")).upper(),
                "subscription": f"{queued_job.plan_name} (ID: {queued_job.plan_id})",
            }

        return predictions

    def recommend_server_capacity(
        self,
        completed_samples: List[Dict[str, Any]],
        current_engines: int,
        window_minutes: int,
    ) -> Dict[str, Any]:
        effective_window_minutes = max(1, window_minutes)
        active_engines = max(1, current_engines)

        processing_minutes = np.array(
            [
                (sample.get("processing_seconds") or 0.0) / 60.0
                for sample in completed_samples
                if sample.get("processing_seconds") is not None
            ],
            dtype=float,
        )
        wait_minutes = np.array(
            [
                (sample.get("wait_seconds") or 0.0) / 60.0
                for sample in completed_samples
                if sample.get("wait_seconds") is not None
            ],
            dtype=float,
        )

        total_processing_minutes = float(processing_minutes.sum()) if processing_minutes.size else 0.0
        utilization = total_processing_minutes / max(1.0, effective_window_minutes * active_engines)
        recommended_total_servers = max(
            1,
            math.ceil(total_processing_minutes / max(1.0, effective_window_minutes * SUGGESTION_TARGET_UTILIZATION)),
        ) if total_processing_minutes > 0 else active_engines

        average_wait = float(wait_minutes.mean()) if wait_minutes.size else 0.0
        max_wait = float(wait_minutes.max()) if wait_minutes.size else 0.0
        extra_servers = max(0, recommended_total_servers - active_engines)

        if (
            max_wait > SUGGESTION_WAIT_THRESHOLD_MINUTES
            and extra_servers == 0
            and utilization >= 0.9
        ):
            recommended_total_servers += 1
            extra_servers = 1

        return {
            "total_processing_minutes": round(total_processing_minutes, 1),
            "utilization": round(utilization * 100.0, 1),
            "average_wait_minutes": round(average_wait, 1),
            "max_wait_minutes": round(max_wait, 1),
            "recommended_total_servers": recommended_total_servers,
            "extra_servers_needed": extra_servers,
        }


queue_intelligence = QueueIntelligence()

def save_job_artifacts(job: RenderJob):
    """Saves input payload and details to a temp folder for the job."""
    try:
        job_dir = os.path.join(TEMP_JOB_DIR, job.id)
        os.makedirs(job_dir, exist_ok=True)
        
        # 1. Save Input JSON
        with open(os.path.join(job_dir, "input.json"), "w", encoding="utf-8") as f:
            json.dump(job.payload, f, indent=2)
            
        # 2. Save Details TXT
        with open(os.path.join(job_dir, "details.txt"), "w", encoding="utf-8") as f:
            f.write(f"Job ID: {job.id}\n")
            f.write(f"Type: {job.type}\n")
            f.write(f"Project ID: {job.project_id}\n")
            f.write(f"Gallery ID: {job.gallery_id}\n")
            f.write(f"User ID: {job.user_id}\n")
            f.write(f"Subscription: {job.plan_name} (ID: {job.plan_id})\n")
            f.write(f"Queued At: {job.created_at}\n")
            f.write(f"Started At: {job.started_at or '-'}\n")
            f.write(f"Completed At: {job.completed_at or '-'}\n")
            f.write(f"Status: {job.status}\n")
            f.write(f"Queue Position: {job.queue_position if job.queue_position is not None else '-'}\n")
            f.write(
                f"Estimated Wait Minutes: "
                f"{job.estimated_wait_minutes if job.estimated_wait_minutes is not None else '-'}\n"
            )
            f.write(
                f"Estimated Wait Range Minutes: "
                f"{job.estimated_wait_min_minutes if job.estimated_wait_min_minutes is not None else '-'} - "
                f"{job.estimated_wait_max_minutes if job.estimated_wait_max_minutes is not None else '-'}\n"
            )
            f.write(
                f"Estimated Render Range Minutes: "
                f"{job.estimated_duration_min_minutes if job.estimated_duration_min_minutes is not None else '-'} - "
                f"{job.estimated_duration_max_minutes if job.estimated_duration_max_minutes is not None else '-'}\n"
            )
            f.write(
                f"Estimated Completion Minutes: "
                f"{job.estimated_completion_minutes if job.estimated_completion_minutes is not None else '-'}\n"
            )
            f.write(f"Progress: {job.result.get('progress', 0) if job.result else 0}%\n")
            f.write(f"Message: {job.result.get('message', '') if job.result else ''}\n")
            f.write(f"Current Step: {job.result.get('step', '') if job.result else ''}\n")
            if job.result and 'image_url' in job.result:
                f.write(f"Output URL: {job.result['image_url']}\n")
            if job.payload and 'input_image_path' in job.payload:
                f.write(f"Input Path: {job.payload['input_image_path']}\n")
            if job.result and 'engine_name' in job.result:
                f.write(f"Engine: {job.result['engine_name']}\n")

        # 3. Save Log JSON (Results)
        if job.result:
            with open(os.path.join(job_dir, "log.json"), "w", encoding="utf-8") as f:
                json.dump(job.result, f, indent=2)

        # 4. Fetch Engine Log (if available and job is terminal)
        if job.status in ["completed", "failed"]:
            try:
                import httpx
                # Find which engine processed this job
                engine_name = job.result.get("engine_name")
                engine_config = next((cfg for cfg in ENGINES_CONFIG if cfg["name"] == engine_name), None)
                
                if engine_config and engine_config["url"]:
                    # Build engine log URL
                    engine_log_url = f"{engine_config['url'].rstrip('/')}/logs/{job.id}"
                    with httpx.Client(timeout=10.0) as client_http:
                        headers = {}
                        if engine_config["api_key"]:
                            headers["X-API-Key"] = engine_config["api_key"]
                            
                        response = client_http.get(engine_log_url, headers=headers)
                        if response.status_code == 200:
                            with open(os.path.join(job_dir, "engine_render.json"), "w", encoding="utf-8") as f:
                                f.write(response.text)
                            logger.info(f"Engine log successfully fetched for job {job.id} from {engine_name}")
                else:
                    logger.warning(f"Could not determine engine URL for job {job.id} (Engine: {engine_name})")

            except Exception as le:
                logger.warning(f"Engine log fetch skipped for {job.id}: {le}")
    except Exception as e:
        logger.error(f"Failed to save artifacts for job {job.id}: {e}")


# --- State ---
job_queue = asyncio.PriorityQueue()
queue_counter = 0 # Tie-breaker for same priority jobs 
job_history: List[RenderJob] = []
is_monitor_paused = False
SERVER_STARTED_AT = datetime.now()

# --- AI Render Engine State ---
@dataclass
class AiRenderMirrorState:
    online: bool = False
    is_paused: bool = False
    last_check: datetime = datetime.min


ai_render_jobs: Dict[str, Dict[str, Any]] = {}  # Mirrors the embedded AI engine's active jobs
external_ai_render_jobs: Dict[str, Dict[str, Any]] = {}  # Mirrors the external SD engine's active jobs
ai_render_state = AiRenderMirrorState()
external_ai_render_state = AiRenderMirrorState()
ai_render_lock = Lock()
external_ai_render_lock = Lock()
# Legacy aliases kept for the embedded mirror loop and existing status code.
ai_render_engine_online = False
ai_render_engine_last_check = datetime.min


def _terminal_job_history_snapshot(limit: int = 50) -> List[RenderJob]:
    """Return the most recent terminal jobs, de-duplicated by job id.
    Includes both 4K Unreal render jobs and AI render jobs.
    """
    latest_by_id: Dict[str, RenderJob] = {}
    now = datetime.now()

    # 1. Standard 4K Engine Jobs
    for job in job_history:
        if (job.status or "").lower() not in {"completed", "failed"}:
            continue
        completed_at = queue_intelligence._parse_timestamp(job.completed_at or job.started_at or job.created_at)
        if completed_at and completed_at < SERVER_STARTED_AT:
            continue
        latest_by_id[str(job.id)] = job

    # 2. Local AI Engine Jobs
    for jid, aj in ai_render_jobs.items():
        if (aj.get("status") or "").lower() in {"completed", "failed", "error"}:
            rj = RenderJob(
                id=jid,
                type=aj.get("type", "ai_render"),
                status=aj.get("status", "completed"),
                project_id=aj.get("project_id", 0),
                gallery_id=aj.get("gallery_id", 0),
                user_id=aj.get("user_id", 0),
                payload=aj.get("payload") or {},
                created_at=aj.get("queued_at") or now.isoformat(),
                started_at=aj.get("started_at"),
                completed_at=aj.get("completed_at") or aj.get("failed_at") or now.isoformat(),
            )
            rj.result = {
                "message": aj.get("message", ""),
                "progress": 100 if rj.status == "completed" else 0,
                "image_url": aj.get("image_url") or aj.get("day_url")
            }
            latest_by_id[jid] = rj

    # 3. External AI Engine Jobs
    for jid, aj in external_ai_render_jobs.items():
        if (aj.get("status") or "").lower() in {"completed", "failed", "error"}:
            rj = RenderJob(
                id=jid,
                type="sd_airender",
                status=aj.get("status", "completed"),
                project_id=aj.get("project_id", 0),
                gallery_id=aj.get("gallery_id", 0),
                user_id=aj.get("user_id", 0),
                payload=aj.get("payload") or {},
                created_at=aj.get("queued_at") or now.isoformat(),
                started_at=aj.get("started_at"),
                completed_at=aj.get("completed_at") or aj.get("failed_at") or now.isoformat(),
            )
            rj.result = {
                "message": aj.get("message", ""),
                "progress": 100 if rj.status == "completed" else 0,
                "image_url": aj.get("image_url")
            }
            latest_by_id[jid] = rj

    ordered_jobs = sorted(
        latest_by_id.values(),
        key=lambda job: queue_intelligence._parse_timestamp(job.completed_at or job.started_at) or datetime.min,
        reverse=True,
    )
    return ordered_jobs[:limit]


def _status_code_for(status_name: str) -> int:
    normalized = (status_name or "").lower()
    if normalized in {"completed", "success"}:
        return 2
    if normalized == "rejected":
        return 3
    if normalized in {"failed", "error"}:
        return 4
    return 1


def _callback_url_for_job(job: RenderJob) -> str:
    return VIDEO_UPLOAD_API_URL if job.type.lower() == "video" else UPLOAD_API_URL


def _is_ai_render_type(render_type: str) -> bool:
    normalized = (render_type or "").strip().lower()
    return "chatgpt" in normalized or "ai" in normalized or "sd_" in normalized


def _format_ai_eta_message(eta_minutes: float) -> str:
    if eta_minutes >= 60:
        return f"Your render will be ready in {round(eta_minutes / 60.0, 1)} hrs, Access granted"

    eta_seconds = max(1, int(round(eta_minutes * 60.0)))
    if eta_seconds < 60:
        return f"Your render will be ready in {eta_seconds} sec, Access granted"

    minutes = max(1, int((eta_seconds + 59) // 60))
    unit = "min" if minutes == 1 else "mins"
    return f"Your render will be ready in {minutes} {unit}, Access granted"


def _eta_minutes_from_details(details: Optional[Dict[str, Any]]) -> Optional[float]:
    if not details:
        return None
    for key in ("estimated_eta_minutes", "estimated_wait_minutes"):
        value = details.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


async def push_external_status_update(
    job: RenderJob,
    status_name: str,
    step: str,
    progress: int,
    message: str,
    details: Optional[Dict[str, Any]] = None,
):
    callback_url = _callback_url_for_job(job)
    if not callback_url:
        return

    payload_details = dict(details or {})

    # For AI render jobs: the per-job ETA comes from Details (set by ai_render_worker).
    # Do NOT overwrite it with job.estimated_wait_minutes which is the 4K queue ETA
    # shared across all jobs — that's why all AI jobs showed the same ETA.
    is_ai_job = _is_ai_render_type(job.type)
    if not is_ai_job:
        if job.estimated_wait_minutes is not None:
            payload_details.setdefault("estimated_wait_minutes", job.estimated_wait_minutes)
            payload_details.setdefault("estimated_eta_minutes", job.estimated_wait_minutes)
        if job.estimated_wait_min_minutes is not None:
            payload_details.setdefault("estimated_wait_min_minutes", job.estimated_wait_min_minutes)
        if job.estimated_wait_max_minutes is not None:
            payload_details.setdefault("estimated_wait_max_minutes", job.estimated_wait_max_minutes)
        if job.estimated_duration_minutes is not None:
            payload_details.setdefault("estimated_duration_minutes", job.estimated_duration_minutes)
        if job.estimated_completion_minutes is not None:
            payload_details.setdefault("estimated_completion_minutes", job.estimated_completion_minutes)
        if job.estimated_duration_min_minutes is not None:
            payload_details.setdefault("estimated_duration_min_minutes", job.estimated_duration_min_minutes)
        if job.estimated_duration_max_minutes is not None:
            payload_details.setdefault("estimated_duration_max_minutes", job.estimated_duration_max_minutes)
    if job.result and job.result.get("engine_name"):
        payload_details.setdefault("engine_name", job.result.get("engine_name"))

    display_message = message

    signature_payload = {
        "status": status_name.lower(),
        "step": step,
        "progress": progress,
        "message": display_message,
        "details": payload_details,
    }
    signature = json.dumps(signature_payload, sort_keys=True, default=str)
    if job.last_external_status_signature == signature:
        return
    job.last_external_status_signature = signature

    effective_render_type = (job.type or "").strip().upper()
    if job.result:
        if job.result.get("video_url"):
            effective_render_type = "VIDEO"
        elif job.result.get("image_url"):
            effective_render_type = "IMAGE"
    if not effective_render_type or effective_render_type == "AI_RENDER":
        effective_render_type = "IMAGE" if job.result and job.result.get("image_url") else "IMAGE"

    form_payload = {
        "UserId": str(job.user_id),
        "ProjectId": str(job.project_id),
        "Id": str(job.gallery_id),
        "RenderType": effective_render_type,
        "StatusMessage": display_message,
        "Status": str(_status_code_for(status_name)),
        "JobId": job.id,
        "StatusText": status_name,
        "Step": step,
        "Progress": str(progress),
        "Timestamp": datetime.now().isoformat(),
    }

    # Ensure output URLs are also explicitly in the Details JSON field as requested for both AI and 4K renders
    if job.result:
        if job.result.get("video_url"):
            payload_details["video_url"] = job.result["video_url"]
            payload_details["output_url"] = job.result["video_url"]
            payload_details["OUTPUT VIDEO URL"] = job.result["video_url"]
        if job.result.get("image_url"):
            payload_details["image_url"] = job.result["image_url"]
            payload_details["output_url"] = job.result["image_url"]
            payload_details["OUTPUT IMAGE URL"] = job.result["image_url"]
            
        # Ensure it's in form_payload["Details"]
        form_payload["Details"] = json.dumps(payload_details)


    if job.result:
        if job.result.get("video_url"):
            form_payload["VideoUrl"] = job.result["video_url"]
        if job.result.get("image_url"):
            form_payload["ImageUrl"] = job.result["image_url"]


    headers: Dict[str, str] = {}
    if USE_STATUS_API_KEY and STATUS_API_KEY:
        headers[STATUS_API_KEY_HEADER] = STATUS_API_KEY

    try:
        async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
            response = await client.post(
                callback_url,
                data=form_payload,
                files={"UploadImage": (None, "")},
                headers=headers,
            )
        if response.status_code not in {200, 201, 202}:
            logger.warning(
                "External status update returned %s for job %s: %s",
                response.status_code,
                job.id,
                response.text[:250],
            )
    except Exception as exc:
        logger.warning("External status push failed for job %s: %s", job.id, exc)


def _current_engine_capacity() -> int:
    online_engines = [engine for engine in engines if engine.online]
    if online_engines:
        return len(online_engines)
    return max(1, len(engines))


def _get_priority_sorted_jobs() -> List[RenderJob]:
    """Helper to extract and sort jobs from PriorityQueue by priority and counter."""
    raw_queue = list(getattr(job_queue, "_queue", []))
    # Tuple format is (priority, counter, job)
    # Sort by priority first, then counter for FIFO within same priority
    sorted_items = sorted(raw_queue, key=lambda x: (x[0], x[1]) if isinstance(x, tuple) and len(x) >= 2 else (0, 0))
    return [item[2] if (isinstance(item, tuple) and len(item) >= 3) else (item[1] if isinstance(item, tuple) else item) for item in sorted_items]

async def refresh_queue_intelligence(reason: str):
    # Extract jobs from PriorityQueue tuples and sort by priority for accurate predictions
    queued_jobs = _get_priority_sorted_jobs()
    
    active_processing_jobs = [
        engine.active_job
        for engine in engines
        if engine.active_job and engine.active_job.status == "processing"
    ]
    predictions = queue_intelligence.build_queue_predictions(
        queued_jobs=queued_jobs,
        active_jobs=active_processing_jobs,
        engine_capacity=_current_engine_capacity(),
    )

    for queued_job in queued_jobs:
        prediction = predictions.get(queued_job.id)
        if not prediction:
            continue

        queued_job.queue_position = prediction["queue_position"]
        queued_job.estimated_wait_minutes = prediction["estimated_wait_minutes"]
        queued_job.estimated_duration_minutes = prediction["estimated_duration_minutes"]
        queued_job.estimated_completion_minutes = prediction["estimated_completion_minutes"]
        queued_job.estimated_wait_min_minutes = prediction["estimated_wait_min_minutes"]
        queued_job.estimated_wait_max_minutes = prediction["estimated_wait_max_minutes"]
        queued_job.estimated_duration_min_minutes = prediction["estimated_duration_min_minutes"]
        queued_job.estimated_duration_max_minutes = prediction["estimated_duration_max_minutes"]
        if not queued_job.result:
            queued_job.result = {}
        queued_job.result.update(
            {
                "step": "queue_wait",
                "progress": 0,
                "message": prediction["message"],
                "queue_reason": reason,
                "estimated_start_at": prediction["estimated_start_at"],
                "estimated_wait_min_minutes": prediction["estimated_wait_min_minutes"],
                "estimated_wait_max_minutes": prediction["estimated_wait_max_minutes"],
                "estimated_duration_min_minutes": prediction["estimated_duration_min_minutes"],
                "estimated_duration_max_minutes": prediction["estimated_duration_max_minutes"],
                "estimated_completion_minutes": prediction["estimated_completion_minutes"],
                "estimated_completion_min_minutes": prediction["estimated_completion_min_minutes"],
                "estimated_completion_max_minutes": prediction["estimated_completion_max_minutes"],
            }
        )
        detail_payload = {
            key: value
            for key, value in prediction.items()
            if key not in {"queue_position", "jobs_ahead"}
        }
        asyncio.create_task(
            push_external_status_update(
                queued_job,
                status_name="queued",
                step="queue_wait",
                progress=0,
                message=prediction["message"],
                details={
                    "reason": reason,
                    **detail_payload,
                },
            )
        )

    if reason in {"job_queued", "job_started", "job_finalized", "job_terminal_status", "dispatch_retry", "startup"}:
        asyncio.create_task(update_suggestion_report(reason))


def _generate_suggestion_report_sync() -> Optional[str]:
    queued_jobs = _get_priority_sorted_jobs()
    active_jobs = [engine.active_job for engine in engines if engine.active_job]
    active_processing_jobs = [job for job in active_jobs if job and job.status == "processing"]
    queue_predictions = queue_intelligence.build_queue_predictions(
        queued_jobs=queued_jobs,
        active_jobs=active_processing_jobs,
        engine_capacity=_current_engine_capacity(),
    )

    def _job_time_label(value: Optional[str]) -> str:
        parsed = queue_intelligence._parse_timestamp(value)
        return parsed.strftime("%H:%M:%S") if parsed else "-"

    def _format_detail(value: Optional[float]) -> str:
        return format_render_eta(value) if value is not None else "-"

    def _build_queue_snapshot() -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []

        for job in active_processing_jobs:
            if not job:
                continue
            remaining = queue_intelligence.estimate_remaining_range_seconds(job)
            expected_remaining_minutes = round(remaining["expected_seconds"] / 60.0, 1)
            queued_minutes = 0.0
            started_at = queue_intelligence._parse_timestamp(job.started_at)
            if job.created_at and job.started_at:
                created_at = queue_intelligence._parse_timestamp(job.created_at)
                if created_at and started_at:
                    queued_minutes = round(max(0.0, (started_at - created_at).total_seconds() / 60.0), 1)
            live_message = "-"
            if job.result:
                live_message = job.result.get("message") or job.result.get("step") or "-"
            render_elapsed_minutes = 0.0
            if started_at:
                render_elapsed_minutes = round(max(0.0, (datetime.now() - started_at).total_seconds() / 60.0), 1)
            progress_value = 0
            step_value = "-"
            message_value = live_message
            if job.result:
                progress_value = int(job.result.get("progress", 0) or 0)
                step_value = job.result.get("step") or "-"
            render_minutes = round(job.estimated_duration_minutes or expected_remaining_minutes, 1)
            rows.append(
                {
                    "id": str(job.id),
                    "id_short": str(job.id)[:8],
                    "type": (job.type or "job").title(),
                    "project_id": job.project_id,
                    "gallery_id": job.gallery_id,
                    "status": "PROCESSING",
                    "position": "-",
                    "progress": progress_value,
                    "step": step_value,
                    "wait_minutes": queued_minutes,
                    "duration_minutes": render_elapsed_minutes or render_minutes,
                    "remaining_minutes": round(queued_minutes + (render_elapsed_minutes or render_minutes), 1),
                    "started_at": job.started_at or "-",
                    "completed_at": job.completed_at or "-",
                    "message": message_value,
                    "detail": f"Started {_job_time_label(job.started_at)} | {live_message}",
                }
            )

        for job in queued_jobs:
            prediction = queue_predictions.get(job.id, {})
            wait_minutes = round(float(prediction.get("estimated_wait_minutes") or 0.0), 1)
            duration_minutes = round(float(prediction.get("estimated_duration_minutes") or 0.0), 1)
            completion_minutes = round(float(prediction.get("estimated_completion_minutes") or (wait_minutes + duration_minutes)), 1)
            rows.append(
                {
                    "id": str(job.id),
                    "id_short": str(job.id)[:8],
                    "type": (job.type or "job").title(),
                    "project_id": job.project_id,
                    "gallery_id": job.gallery_id,
                    "status": "QUEUED",
                    "position": prediction.get("queue_position", "-"),
                    "progress": 0,
                    "step": "queue_wait",
                    "wait_minutes": wait_minutes,
                    "duration_minutes": duration_minutes,
                    "remaining_minutes": completion_minutes,
                    "started_at": "-",
                    "completed_at": "-",
                    "message": prediction.get("message") or "-",
                    "detail": f"Queued {_job_time_label(job.created_at)} | {prediction.get('message') or '-'}",
                }
            )

        def _sort_key(item: Dict[str, Any]):
            status_rank = 0 if item["status"] == "PROCESSING" else 1
            position = item["position"]
            if position == "-":
                position = 0
            return (status_rank, position, item["id_short"])

        rows.sort(key=_sort_key)
        return rows

    live_rows = _build_queue_snapshot()
    history_job_objects = _terminal_job_history_snapshot()

    def _build_history_row_from_job(job: RenderJob) -> Dict[str, Any]:
        queued_at = queue_intelligence._parse_timestamp(job.created_at)
        started_at = queue_intelligence._parse_timestamp(job.started_at)
        completed_at = queue_intelligence._parse_timestamp(job.completed_at)
        queue_minutes = round(max(0.0, ((started_at - queued_at).total_seconds() / 60.0) if queued_at and started_at else 0.0), 1)
        render_minutes = round(max(0.0, ((completed_at - started_at).total_seconds() / 60.0) if started_at and completed_at else 0.0), 1)
        total_minutes = round(max(0.0, ((completed_at - queued_at).total_seconds() / 60.0) if queued_at and completed_at else queue_minutes + render_minutes), 1)
        result = job.result or {}
        return {
            "id": str(job.id),
            "id_short": str(job.id)[:8],
            "type": (job.type or "job").title(),
            "status": (job.status or "completed").upper(),
            "project_id": job.project_id,
            "gallery_id": job.gallery_id,
            "user_id": job.user_id,
            "queue_minutes": queue_minutes,
            "render_minutes": render_minutes,
            "total_minutes": total_minutes,
            "progress": result.get("progress", 0),
            "step": result.get("step") or "-",
            "message": result.get("message") or "-",
            "engine_name": result.get("engine_name") or "-",
            "started_at": job.started_at or "-",
            "completed_at": job.completed_at or "-",
            "detail": f"Completed {_job_time_label(job.completed_at)} | {result.get('message') or result.get('step') or 'done'}",
        }

    def _build_history_row_from_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
        queued_at = queue_intelligence._parse_timestamp(sample.get("queued_at"))
        started_at = queue_intelligence._parse_timestamp(sample.get("started_at"))
        completed_at = queue_intelligence._parse_timestamp(sample.get("completed_at"))
        queue_minutes = round(max(0.0, ((started_at - queued_at).total_seconds() / 60.0) if queued_at and started_at else 0.0), 1)
        render_minutes = round(max(0.0, ((completed_at - started_at).total_seconds() / 60.0) if started_at and completed_at else 0.0), 1)
        total_minutes = round(max(0.0, ((completed_at - queued_at).total_seconds() / 60.0) if queued_at and completed_at else queue_minutes + render_minutes), 1)
        return {
            "id": str(sample.get("job_id", "")),
            "id_short": str(sample.get("job_id", ""))[:8],
            "type": (sample.get("type") or "job").title(),
            "status": (sample.get("status") or "completed").upper(),
            "project_id": sample.get("project_id", "-"),
            "gallery_id": sample.get("gallery_id", "-"),
            "user_id": sample.get("user_id", "-"),
            "queue_minutes": queue_minutes,
            "render_minutes": render_minutes,
            "total_minutes": total_minutes,
            "progress": sample.get("progress", 0),
            "step": sample.get("step") or "-",
            "message": sample.get("message") or "-",
            "engine_name": sample.get("engine_name") or "-",
            "started_at": sample.get("started_at") or "-",
            "completed_at": sample.get("completed_at") or "-",
            "detail": f"Completed {_job_time_label(sample.get('completed_at'))} | {sample.get('message') or sample.get('status') or 'done'}",
        }

    def _build_history_rows() -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for job in history_job_objects:
            rows.append(_build_history_row_from_job(job))
        return rows

    history_rows = _build_history_rows()
    live_job_count = len(live_rows)
    history_job_count = len(history_rows)
    frontend_rows: List[Dict[str, Any]] = []
    frontend_seen_ids: set[str] = set()
    for row in live_rows + history_rows:
        row_id = str(row.get("id") or row.get("id_short") or "")
        if not row_id or row_id in frontend_seen_ids:
            continue
        frontend_seen_ids.add(row_id)
        frontend_rows.append(row)

    def _frontend_sort_key(row: Dict[str, Any]):
        status = str(row.get("status") or "").upper()
        order = {"PROCESSING": 0, "QUEUED": 1, "COMPLETED": 2, "FAILED": 3}.get(status, 4)
        return (
            order,
            str(row.get("position") if row.get("position") not in {None, "-"} else "0"),
            str(row.get("id_short") or ""),
        )

    frontend_rows.sort(key=_frontend_sort_key)

    def _type_rows(kind: str) -> List[Dict[str, Any]]:
        return [row for row in history_rows if row["type"].lower() == kind.lower()]

    def _mean(values: List[float]) -> float:
        return round(sum(values) / len(values), 1) if values else 0.0

    def _type_summary(kind: str) -> Dict[str, Any]:
        rows = _type_rows(kind)
        queue_values = [float(row.get("queue_minutes", row.get("wait_minutes", 0.0)) or 0.0) for row in rows]
        render_values = [float(row.get("render_minutes", row.get("duration_minutes", 0.0)) or 0.0) for row in rows]
        total_values = [float(row.get("total_minutes", row.get("remaining_minutes", 0.0)) or 0.0) for row in rows]
        return {
            "type": kind.title(),
            "jobs": len(rows),
            "avg_queue_minutes": _mean(queue_values),
            "avg_render_minutes": _mean(render_values),
            "avg_total_minutes": _mean(total_values),
        }

    average_source_rows = history_rows or live_rows
    overall_queue_minutes = _mean([float(row.get("queue_minutes", row.get("wait_minutes", 0.0)) or 0.0) for row in average_source_rows])
    overall_render_minutes = _mean([float(row.get("render_minutes", row.get("duration_minutes", 0.0)) or 0.0) for row in average_source_rows])
    overall_total_minutes = _mean([float(row.get("total_minutes", row.get("remaining_minutes", 0.0)) or 0.0) for row in average_source_rows])
    image_summary = _type_summary("Image")
    video_summary = _type_summary("Video")
    engine_capacity = max(1, len(engines))
    queue_size = len([row for row in live_rows if row["status"] == "QUEUED"])
    processing_count = len([row for row in live_rows if row["status"] == "PROCESSING"])
    total_queue_minutes = round(sum(float(row["wait_minutes"] or 0.0) for row in live_rows), 1)
    total_render_minutes = round(sum(float(row["duration_minutes"] or 0.0) for row in live_rows), 1)
    total_time_minutes = round(sum(float(row["remaining_minutes"] or 0.0) for row in live_rows), 1)
    suggested_total_servers = max(
        engine_capacity,
        math.ceil(total_time_minutes / max(1.0, SUGGESTION_WAIT_THRESHOLD_MINUTES)),
    ) if live_job_count else engine_capacity
    extra_servers_needed = max(0, suggested_total_servers - engine_capacity)

    summary_fig, summary_ax = plt.subplots(figsize=(16, 10))
    summary_fig.patch.set_facecolor("#f5f3ee")
    summary_ax.set_facecolor("#ffffff")
    summary_ax.axis("off")
    summary_ax.set_title("Queue Suggestion Report", fontsize=20, color="#111827", pad=20)

    summary_lines = [
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "Scope: live queue + render history",
        f"Live jobs: {live_job_count}",
        f"Historical renders: {history_job_count}",
        f"Processing jobs: {processing_count}",
        f"Queued jobs: {queue_size}",
        f"Configured engines: {engine_capacity}",
        f"Live queue time: {total_queue_minutes:.1f} min",
        f"Live render time: {total_render_minutes:.1f} min",
        f"Live total time: {total_time_minutes:.1f} min",
        f"Recommended total servers: {suggested_total_servers}",
        f"Extra servers needed: {extra_servers_needed}",
    ]
    summary_ax.text(
        0.02,
        0.95,
        "\n".join(summary_lines),
        va="top",
        fontsize=11,
        color="#111827",
    )

    averages_title = "Average Time by Render Type"
    average_rows = [
        [
            image_summary["type"],
            str(image_summary["jobs"]),
            format_render_eta(image_summary["avg_queue_minutes"]),
            format_render_eta(image_summary["avg_render_minutes"]),
            format_render_eta(image_summary["avg_total_minutes"]),
        ],
        [
            video_summary["type"],
            str(video_summary["jobs"]),
            format_render_eta(video_summary["avg_queue_minutes"]),
            format_render_eta(video_summary["avg_render_minutes"]),
            format_render_eta(video_summary["avg_total_minutes"]),
        ],
        [
            "All",
            str(history_job_count or live_job_count),
            format_render_eta(overall_queue_minutes),
            format_render_eta(overall_render_minutes),
            format_render_eta(overall_total_minutes),
        ],
    ]
    average_table = summary_ax.table(
        cellText=average_rows,
        colLabels=["Type", "Jobs", "Avg Queue", "Avg Render", "Avg Total"],
        loc="lower center",
        cellLoc="left",
        bbox=[0.02, 0.06, 0.96, 0.28],
    )
    average_table.auto_set_font_size(False)
    average_table.set_fontsize(10)
    average_table.scale(1, 1.3)
    for (row_index, col_index), cell in average_table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row_index == 0:
            cell.set_facecolor("#e2e8f0")
            cell.set_text_props(weight="bold", color="#111827")
        elif row_index % 2 == 0:
            cell.set_facecolor("#f8fafc")
    summary_ax.text(
        0.02,
        0.38,
        averages_title,
        transform=summary_ax.transAxes,
        fontsize=12,
        weight="bold",
        color="#111827",
    )

    queue_notes = [
        "No charts are included in this PDF.",
        "The report keeps completed render history and the current live queue.",
        f"Average queue time is {format_render_eta(overall_queue_minutes)} across history.",
        f"Average render time is {format_render_eta(overall_render_minutes)} across history.",
        f"Average total time is {format_render_eta(overall_total_minutes)} across history.",
    ]
    if extra_servers_needed > 0:
        queue_notes.append(f"Live workload suggests {extra_servers_needed} extra server(s).")
    else:
        queue_notes.append("Current engine count looks sufficient for the live queue.")
    summary_ax.text(
        0.55,
        0.38,
        "\n".join([f"- {line}" for line in queue_notes]),
        transform=summary_ax.transAxes,
        fontsize=10.5,
        color="#374151",
        va="top",
    )
    summary_fig.tight_layout(rect=[0, 0, 1, 0.98])

    output_path = os.path.join(SUGGESTION_DIR, SUGGESTION_REPORT_FILENAME)
    columns = [
        "Job ID",
        "Type",
        "Project / Gallery",
        "Status",
        "Progress",
        "Step",
        "Started",
        "Completed",
        "Queue Time",
        "Render Time",
        "Total Time",
        "Message",
    ]
    rows_per_page = 10

    with PdfPages(output_path) as pdf:
        pdf.savefig(summary_fig, bbox_inches="tight")

        if frontend_rows:
            for start in range(0, len(frontend_rows), rows_per_page):
                page_rows = frontend_rows[start : start + rows_per_page]
                detail_fig, detail_ax = plt.subplots(figsize=(16, max(6, 0.65 * len(page_rows) + 3)))
                detail_fig.patch.set_facecolor("#f5f3ee")
                detail_ax.set_facecolor("#ffffff")
                detail_ax.axis("off")
                detail_ax.set_title("Frontend Render Details", fontsize=18, color="#111827", pad=20)
                detail_ax.text(
                    0.0,
                    1.04,
                    f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
                    f"Live jobs: {live_job_count} | Historical renders: {history_job_count}",
                    transform=detail_ax.transAxes,
                    fontsize=10.5,
                    color="#374151",
                )
                table_rows = [
                    [
                        row["id_short"],
                        row["type"],
                        f"P: {row.get('project_id', '-') } | G: {row.get('gallery_id', '-') }",
                        row["status"],
                        f"{row.get('progress', 0)}%",
                        str(row.get("step", "-")),
                        str(row.get("started_at", "-")),
                        str(row.get("completed_at", "-")),
                        _format_detail(row.get("queue_minutes", row.get("wait_minutes", 0.0))),
                        _format_detail(row.get("render_minutes", row.get("duration_minutes", 0.0))),
                        _format_detail(row.get("total_minutes", row.get("remaining_minutes", 0.0))),
                        str(row.get("message", row.get("detail", "-"))),
                    ]
                    for row in page_rows
                ]
                table = detail_ax.table(
                    cellText=table_rows,
                    colLabels=columns,
                    loc="center",
                    cellLoc="left",
                )
                table.auto_set_font_size(False)
                table.set_fontsize(9)
                table.scale(1, 1.35)
                for (row_index, col_index), cell in table.get_celld().items():
                    cell.set_edgecolor("#cbd5e1")
                    if row_index == 0:
                        cell.set_facecolor("#e2e8f0")
                        cell.set_text_props(weight="bold", color="#111827")
                    elif row_index % 2 == 0:
                        cell.set_facecolor("#f8fafc")
                detail_fig.tight_layout(rect=[0, 0, 1, 0.96])
                pdf.savefig(detail_fig, bbox_inches="tight")
                plt.close(detail_fig)
        else:
            detail_fig, detail_ax = plt.subplots(figsize=(16, 6))
            detail_fig.patch.set_facecolor("#f5f3ee")
            detail_ax.set_facecolor("#ffffff")
            detail_ax.axis("off")
            detail_ax.set_title("Frontend Render Details", fontsize=18, color="#111827", pad=20)
            detail_ax.text(
                0.5,
                0.5,
                "No active, queued, or historical jobs are currently available.",
                ha="center",
                va="center",
                fontsize=12,
                color="#374151",
            )
            detail_fig.tight_layout(rect=[0, 0, 1, 0.96])
            pdf.savefig(detail_fig, bbox_inches="tight")
            plt.close(detail_fig)

        if history_rows:
            for start in range(0, len(history_rows), rows_per_page):
                page_rows = history_rows[start : start + rows_per_page]
                history_fig, history_ax = plt.subplots(figsize=(16, max(6, 0.65 * len(page_rows) + 3)))
                history_fig.patch.set_facecolor("#f5f3ee")
                history_ax.set_facecolor("#ffffff")
                history_ax.axis("off")
                history_ax.set_title("Completed Render History", fontsize=18, color="#111827", pad=20)
                history_ax.text(
                    0.0,
                    1.04,
                    f"Historical renders: {history_job_count}",
                    transform=history_ax.transAxes,
                    fontsize=10.5,
                    color="#374151",
                )
                table_rows = [
                    [
                        row["id_short"],
                        row["type"],
                        row["status"],
                        format_render_eta(row["queue_minutes"]),
                        format_render_eta(row["render_minutes"]),
                        format_render_eta(row["total_minutes"]),
                        row["detail"],
                    ]
                    for row in page_rows
                ]
                table = history_ax.table(
                    cellText=table_rows,
                    colLabels=["Job ID", "Type", "Status", "Queue Time", "Render Time", "Total Time", "Detail"],
                    loc="center",
                    cellLoc="left",
                )
                table.auto_set_font_size(False)
                table.set_fontsize(9)
                table.scale(1, 1.35)
                for (row_index, col_index), cell in table.get_celld().items():
                    cell.set_edgecolor("#cbd5e1")
                    if row_index == 0:
                        cell.set_facecolor("#e2e8f0")
                        cell.set_text_props(weight="bold", color="#111827")
                    elif row_index % 2 == 0:
                        cell.set_facecolor("#f8fafc")
                history_fig.tight_layout(rect=[0, 0, 1, 0.96])
                pdf.savefig(history_fig, bbox_inches="tight")
                plt.close(history_fig)

    plt.close(summary_fig)
    return output_path


SUGGESTION_REPORT_UPDATE_LOCK = Lock()


async def update_suggestion_report(reason: str):
    if reason not in {"job_queued", "job_started", "job_finalized", "job_terminal_status", "dispatch_retry", "startup"}:
        return

    if not SUGGESTION_REPORT_UPDATE_LOCK.acquire(blocking=False):
        return

    try:
        report_path = await asyncio.to_thread(_generate_suggestion_report_sync)
        if report_path:
            logger.info("Suggestion report saved: %s", report_path)
    except Exception as exc:
        logger.warning("Suggestion report generation failed: %s", exc)
    finally:
        SUGGESTION_REPORT_UPDATE_LOCK.release()


async def queue_prediction_refresh_loop():
    while True:
        await asyncio.sleep(QUEUE_PREDICTION_REFRESH_INTERVAL_SECONDS)
        if job_queue.empty() and not any(engine.active_job for engine in engines):
            continue
        try:
            await refresh_queue_intelligence("timer_refresh")
        except Exception as exc:
            logger.warning("Queue ETA refresh failed: %s", exc)

# --- AUTHENTICATION ---
from fastapi.security import APIKeyHeader

api_key_header_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)

def get_db():
    db = session.SessionLocal()
    try:
        yield db
    finally:
        db.close()

def verify_api_key(
    x_api_key: str = Depends(api_key_header_scheme),
    db: Session = Depends(get_db)
):
    """
    Verifies the API Key against the Users table in the database.
    Replicates logic from auth_service.py.
    """
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required. Please provide X-API-Key header.",
        )
    
    # We query all users with an API key and verify
    # Optimization: In a huge DB this is slow, but for now it matches existing service logic.
    users = db.query(models.User).filter(models.User.hashed_api_key.isnot(None)).all()
    
    for user in users:
        if user.verify_api_key(x_api_key):
            return user
            
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid API key",
    )

# --- WORKER ---
# --- CONFIGURATION ---
POLL_INTERVAL_IDLE = 10  # Reduced for faster pickup
POLL_INTERVAL_BUSY = 5   
POLL_INTERVAL_ERROR = 30
QUEUE_PREDICTION_REFRESH_INTERVAL_SECONDS = max(15, int(os.getenv("QUEUE_PREDICTION_REFRESH_INTERVAL_SECONDS", "30")))

class EngineMonitor:
    def __init__(self, name: str, url: str, api_key: str):
        self.name = name
        self.url = url
        self.api_key = api_key
        self.online = False
        self.last_check = datetime.min
        self.active_job: Optional[RenderJob] = None
        self.logger = logging.getLogger(f"Monitor_{name.replace(' ', '_')}")

    async def process_queue(self):
        if not self.url:
            self.logger.warning("No URL configured. Worker stopping.")
            return

        self.logger.info(f"Worker started. Engine at: {self.url}")
        
        # Headers for all Engine calls
        headers = {}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
            headers["x-api-key"] = self.api_key
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            while True:
                try:
                    # 0. Check Engine Status FIRST (Before taking any job)
                    try:
                        base_url = self.url.rstrip('/')
                        status_res = await client.get(f"{base_url}/engine-status", headers=headers)
                        
                        if status_res.status_code == 200:
                            self.online = True
                            self.last_check = datetime.now()
                        else:
                            self.online = False
                            # self.logger.warning(f"Engine health check failed: {status_res.status_code}")
                    except Exception as e:
                        self.online = False
                        # self.logger.error(f"Could not connect to Engine (Check): {e}")

                    if not self.online:
                        # Engine is offline, do NOT take jobs.
                        await asyncio.sleep(POLL_INTERVAL_ERROR)
                        continue

                    # 2. Get Job (Queue is not empty and Engine is Online)
                    engine_host = render_lock_manager.get_hostname(self.url)
                    
                    # GPU Mutual Exclusion Check
                    if render_lock_manager.is_host_busy(engine_host):
                        # Host busy with another render (AI or 4K)
                        await asyncio.sleep(5)
                        continue

                    try:
                        # PriorityQueue returns (priority, counter, job) tuple
                        p_tuple = job_queue.get_nowait()
                        if isinstance(p_tuple, tuple):
                            if len(p_tuple) == 3:
                                job: RenderJob = p_tuple[2]
                            else:
                                job: RenderJob = p_tuple[1]
                        else:
                            job: RenderJob = p_tuple
                    except asyncio.QueueEmpty:
                        await asyncio.sleep(1)
                        continue

                    # Mark GPU as busy BEFORE dispatching
                    render_lock_manager.lock_host(engine_host, job.id)

                    self.active_job = job
                    job.status = "processing"
                    job.started_at = datetime.now().isoformat()
                    job.queue_position = None
                    job.estimated_wait_minutes = 0.0
                    job.estimated_wait_min_minutes = 0.0
                    job.estimated_wait_max_minutes = 0.0
                    duration_range = queue_intelligence.estimate_job_duration_range_seconds(job.type, job.payload)
                    job.estimated_duration_minutes = round(duration_range["expected_seconds"] / 60.0, 1)
                    job.estimated_duration_min_minutes = round(duration_range["min_seconds"] / 60.0, 1)
                    job.estimated_duration_max_minutes = round(duration_range["max_seconds"] / 60.0, 1)
                    job.estimated_completion_minutes = job.estimated_duration_minutes
                    # Add engine metadata to job execution result
                    if not job.result:
                        job.result = {}
                    job.result["engine_name"] = self.name
                    job.result["step"] = "dispatching"
                    job.result["progress"] = 5
                    job.result["message"] = f"Job allocated to engine {self.name}"
                    
                    self.logger.info(f"Allocating job {job.id} ({job.type}) to Engine {self.name}")
                    await refresh_queue_intelligence("job_started")
                    asyncio.create_task(
                        push_external_status_update(
                            job,
                            status_name="processing",
                            step="dispatching",
                            progress=5,
                            message=f"Job allocated to engine {self.name}",
                            details={"engine_name": self.name, "event": "job_started"},
                        )
                    )
                    
                    # 4. Dispatch
                    # MOCK / SIMULATION 
                    if "mock_data" in job.payload:
                        self.logger.info(f"Simulating Job {job.id}...")
                        steps = ["Starting Unreal", "Loading Level", "Rendering Frame 1/60", "Rendering Frame 30/60", "Rendering Frame 60/60", "Encoding Video", "Uploading"]
                        for i, step in enumerate(steps):
                            await asyncio.sleep(2)
                            progress = int((i / len(steps)) * 100)
                            job.result.update({"step": step, "progress": progress, "message": f"Simulating: {step}"})
                        
                        job.status = "completed"
                        job.completed_at = datetime.now().isoformat()
                        job.result.update({"step": "Completed", "progress": 100, "message": "Render completed successfully"})
                        queue_intelligence.record_terminal_job(job)
                        asyncio.create_task(
                            push_external_status_update(
                                job,
                                status_name="completed",
                                step="completed",
                                progress=100,
                                message="Render completed successfully",
                                details={"engine_name": self.name, "event": "mock_completed"},
                            )
                        )
                        render_lock_manager.unlock_host(engine_host, job.id)
                        await asyncio.sleep(1)
                        continue

                    try:
                        query_params = f"?ProjectId={job.project_id}&Id={job.gallery_id}&UserId={job.user_id}&JobId={job.id}"
                        base_url = self.url.rstrip('/')
                        
                        if job.type == 'video':
                            endpoint = f"{base_url}/generate-4k-video/{query_params}"
                        else:
                            endpoint = f"{base_url}/generate-4k-render/{query_params}"
                        
                        try:
                            response = await client.post(endpoint, json=job.payload, headers=headers)
                        except httpx.RequestError as re:
                            self.logger.warning(f"Engine connection failed during dispatch: {re}")
                            self.online = False
                            # Re-queue job with priority
                            job.status = "queued"
                            job.started_at = None
                            job.result["message"] = "Waiting for an available engine after dispatch retry"
                            
                            # Determine priority based on plan
                            # Plan 3 (Pro Plus): Priority 1, Plan 2 (Pro): Priority 2, Plan 1 (Free): Priority 3
                            priority = _plan_priority_value(job.plan_id)

                            global queue_counter
                            queue_counter += 1
                            await job_queue.put((priority, queue_counter, job))
                            await refresh_queue_intelligence("dispatch_retry")
                            render_lock_manager.unlock_host(engine_host, job.id)
                            continue
                        
                        if response.status_code in [200, 202]:
                            self.logger.info(f"Job {job.id} accepted. Entering BUSY monitoring loop.")
                            await asyncio.sleep(2) 
                            
                            # --- BUSY WAIT LOOP ---
                            engine_retry_count = 0
                            MAX_BUSY_RETRIES = 12 
                            
                            while True:
                                # Check webhook status
                                if job.status in ["completed", "failed"]:
                                    self.logger.info(f"Job {job.id} finalized via webhook. Breaking.")
                                    break

                                await asyncio.sleep(POLL_INTERVAL_BUSY)
                                
                                try:
                                    status_res = await client.get(f"{base_url}/engine-status", headers=headers)
                                    if status_res.status_code == 200:
                                        self.online = True
                                        self.last_check = datetime.now()
                                        engine_retry_count = 0
                                        
                                        status_data = status_res.json()
                                        if "active_job" in status_data and status_data["active_job"]:
                                            aj = status_data["active_job"]
                                            if aj.get("id") == job.id:
                                                step_info = aj.get("current_step") or aj.get("step") or "Processing"
                                                progress_info = aj.get("progress", 0)
                                                msg_info = aj.get("message") or ""
                                                
                                                job.result.update({
                                                    "step": step_info,
                                                    "progress": progress_info,
                                                    "message": msg_info
                                                })
                                        
                                        if not status_data.get("is_busy"):
                                            if job.status != "failed":
                                                # Job finished implicitly
                                                self.logger.info(f"Engine reports IDLE. Marking job {job.id} as completed.")
                                                job.status = "completed"
                                                job.completed_at = datetime.now().isoformat()
                                                job.result.update({
                                                    "progress": 100,
                                                    "step": "Completed",
                                                    "message": job.result.get("message") or "Render completed successfully",
                                                })
                                                asyncio.create_task(
                                                    push_external_status_update(
                                                        job,
                                                        status_name="completed",
                                                        step="completed",
                                                        progress=100,
                                                        message=job.result.get("message") or "Render completed successfully",
                                                        details={"engine_name": self.name, "event": "implicit_completion"},
                                                    )
                                                )
                                            break
                                    else:
                                        self.online = False
                                        engine_retry_count += 1
                                        
                                except Exception as e:
                                    self.online = False
                                    engine_retry_count += 1
                                    self.logger.warning(f"Poll failed ({engine_retry_count}): {e}")
                                    
                                    if engine_retry_count >= MAX_BUSY_RETRIES:
                                        job.status = "failed"
                                        if not job.result:
                                            job.result = {}
                                        job.result["message"] = FAILED_RENDER_MESSAGE
                                        job.result["error"] = "Engine Connection Lost"
                                        job.completed_at = datetime.now().isoformat()
                                        asyncio.create_task(
                                            push_external_status_update(
                                                job,
                                                status_name="failed",
                                                step="engine_connection_lost",
                                                progress=job.result.get("progress", 0),
                                                message=FAILED_RENDER_MESSAGE,
                                                details={"engine_name": self.name, "event": "poll_failure"},
                                            )
                                        )
                                        break
                                    
                        else:
                            self.logger.error(f"Engine rejected job: {response.text}")
                            job.status = "failed"
                            job.completed_at = datetime.now().isoformat()
                            job.result = {
                                "error": response.text,
                                "message": FAILED_RENDER_MESSAGE,
                                "engine_name": self.name,
                            }
                            asyncio.create_task(
                                push_external_status_update(
                                    job,
                                    status_name="failed",
                                    step="dispatch_rejected",
                                    progress=0,
                                    message=FAILED_RENDER_MESSAGE,
                                    details={"engine_name": self.name, "error": response.text},
                                )
                            )

                    except Exception as e:
                        self.logger.error(f"Job execution failed: {e}")
                        job.status = "failed"
                        job.completed_at = datetime.now().isoformat()
                        job.result = {
                            "error": str(e),
                            "message": FAILED_RENDER_MESSAGE,
                            "engine_name": self.name,
                        }
                        asyncio.create_task(
                            push_external_status_update(
                                job,
                                status_name="failed",
                                step="monitor_exception",
                                progress=job.result.get("progress", 0),
                                message=FAILED_RENDER_MESSAGE,
                                details={"engine_name": self.name, "error": str(e)},
                            )
                        )
                    
                    finally:
                        render_lock_manager.unlock_host(engine_host, job.id)
                        if job.status not in ["queued", "processing"]:
                            queue_intelligence.record_terminal_job(job)
                            job_history.append(job)
                            save_job_artifacts(job)
                        self.active_job = None
                        job_queue.task_done()
                        await refresh_queue_intelligence("job_finalized")
                
                except Exception as outer_e:
                    self.logger.error(f"Worker Loop Error: {outer_e}")
                    await asyncio.sleep(POLL_INTERVAL_ERROR)

# =====================================================================
# AI RENDER ENGINE MONITOR
# =====================================================================

class AiRenderEngineMonitor:
    """Polls the AI Render Engine (ChatGPT Day/Night) for queue status
    and mirrors job state into the monitor so the dashboard can display it."""

    def __init__(self, url: str, api_key: str):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.online = False
        self.is_paused = False
        self.last_check = datetime.min
        self.logger = logging.getLogger("AI_Render_Monitor")

        # GPU host lock coordination for shared engine usage
        self.host = render_lock_manager.get_hostname(self.url)
        self.current_lock_id: Optional[str] = None

    async def _headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    async def poll_loop(self):
        """Continuously poll the AI Render Engine for engine-status and queue status.

        Uses unauthenticated endpoints so no API key registration in the AI
        engine's database is required:
          - GET /engine-status        -> liveness / is_paused  (no auth)
          - GET /queue-status-public -> full job list         (no auth)
        Falls back to the authenticated /queue-status if the public endpoint
        is not available (older engine version).
        """
        self.logger.info(f"AI Render Monitor started.  Engine at: {self.url}")
        async with httpx.AsyncClient(timeout=15.0) as client:
            while True:
                try:
                    headers = await self._headers()

                    # 1. Status check — prefer /engine-status (no auth)
                    try:
                        status_res = await client.get(f"{self.url}/engine-status", headers=headers)
                        if status_res.status_code == 200:
                            self.online = True
                            self.last_check = datetime.now()
                            try:
                                health_data = status_res.json()
                                self.is_paused = health_data.get("is_paused", False)
                            except Exception:
                                pass
                        else:
                            self.online = False
                    except Exception:
                        self.online = False

                    if not self.online:
                        if self.current_lock_id:
                            render_lock_manager.unlock_host(self.host, self.current_lock_id)
                            self.current_lock_id = None

                        with ai_render_lock:
                            global ai_render_engine_online, ai_render_engine_last_check
                            ai_render_engine_online = False
                            ai_render_engine_last_check = self.last_check
                        await asyncio.sleep(AI_RENDER_POLL_INTERVAL)
                        continue

                    # 2. Poll queue status. Try public endpoint first (no auth),
                    #    fall back to authenticated /queue-status.
                    try:
                        queue_res = await client.get(f"{self.url}/queue-status-public", headers=headers)
                        if queue_res.status_code in {401, 403, 404}:
                            # Older engine — use authenticated endpoint
                            queue_res = await client.get(
                                f"{self.url}/queue-status", headers=headers
                            )
                        if queue_res.status_code == 200:
                            data = queue_res.json()
                            self.is_paused = data.get("is_paused", False)
                            jobs_list = data.get("jobs", [])

                            # Host-level mutual exclusion: if AI engine has an active processing job,
                            # lock the host so 4K engine monitors don’t dispatch to the same host.
                            processing_jobs = [
                                rjob for rjob in jobs_list
                                if rjob.get("status") in ("queued", "processing", "waiting_for_engine", "forwarded")
                            ]
                            if processing_jobs:
                                if not render_lock_manager.is_host_busy(self.host):
                                    self.current_lock_id = f"ai-render-{self.host}"
                                    render_lock_manager.lock_host(self.host, self.current_lock_id)
                            elif self.current_lock_id:
                                render_lock_manager.unlock_host(self.host, self.current_lock_id)
                                self.current_lock_id = None

                            with ai_render_lock:
                                ai_render_engine_online = True
                                ai_render_engine_last_check = datetime.now()
                                # Sync jobs into ai_render_jobs dict
                                remote_ids = set()
                                for rjob in jobs_list:
                                    jid = rjob.get("job_id", "")
                                    if not jid:
                                        continue
                                    remote_ids.add(jid)
                                    ai_render_jobs[jid] = {
                                        "job_id": jid,
                                        "type": rjob.get("type", "ai_render"),
                                        "status": rjob.get("status", "unknown"),
                                        "project_id": rjob.get("project_id", 0),
                                        "gallery_id": rjob.get("gallery_id", 0),
                                        "user_id": rjob.get("user_id", 0),
                                        "progress": rjob.get("progress", 0),
                                        "message": rjob.get("message", ""),
                                        "current_step": rjob.get("current_step", ""),
                                        "queued_at": rjob.get("queued_at"),
                                        "started_at": rjob.get("started_at"),
                                        "completed_at": rjob.get("completed_at"),
                                        "failed_at": rjob.get("failed_at"),
                                        "error": rjob.get("error"),
                                        "image_url": rjob.get("image_url"),
                                        "day_url": rjob.get("day_url"),
                                        "night_url": rjob.get("night_url"),
                                        "details": rjob.get("details") or {k: v for k, v in rjob.items() if k not in {
                                            "job_id", "type", "status", "project_id", "gallery_id", "user_id", "progress",
                                            "message", "current_step", "queued_at", "started_at", "completed_at", "failed_at",
                                            "error", "image_url", "day_url", "night_url"
                                        }},
                                        "engine_url": AI_RENDER_ENGINE_URL,
                                        "is_ai_render": True,
                                    }
                                # Remove jobs that are no longer reported
                                # (keep completed/failed for 10 minutes)
                                stale_ids = []
                                for existing_id, existing_job in ai_render_jobs.items():
                                    if existing_id not in remote_ids:
                                        s = existing_job.get("status", "")
                                        if s in ("completed", "failed"):
                                            completed_at = existing_job.get("completed_at") or existing_job.get("failed_at")
                                            if completed_at:
                                                try:
                                                    ts = datetime.fromisoformat(completed_at)
                                                    if (datetime.now() - ts).total_seconds() > 600:
                                                        stale_ids.append(existing_id)
                                                except Exception:
                                                    pass
                                        else:
                                            stale_ids.append(existing_id)
                                for sid in stale_ids:
                                    ai_render_jobs.pop(sid, None)
                        else:
                            self.logger.warning(
                                f"AI Render queue-status returned {queue_res.status_code}"
                            )
                    except Exception as qe:
                        self.logger.warning(f"AI Render queue poll error: {qe}")

                except Exception as outer:
                    self.logger.error(f"AI Render Monitor loop error: {outer}")

                await asyncio.sleep(AI_RENDER_POLL_INTERVAL)

# --- GLOBAL STATE ---
engines: List[EngineMonitor] = []
ai_render_monitors: List[AiRenderEngineMonitor] = []
ai_render_monitor: Optional[AiRenderEngineMonitor] = None # Legacy singleton alias for local embedded monitor


@app.on_event("startup")
async def startup_event():
    global SERVER_STARTED_AT, ai_render_monitor, ai_render_monitors
    SERVER_STARTED_AT = datetime.now()
    
    # Initialize Engine Monitors (4K)
    for cfg in ENGINES_CONFIG:
        if cfg.get("4k_url"): 
            monitor = EngineMonitor(cfg["name"], cfg["4k_url"], cfg["4k_key"])
            engines.append(monitor)
            asyncio.create_task(monitor.process_queue())
        
        # Initialize AI Engine Monitors
        if cfg.get("ai_url"):
            ai_mon = AiRenderEngineMonitor(cfg["ai_url"], cfg["ai_key"])
            ai_render_monitors.append(ai_mon)
            asyncio.create_task(ai_mon.poll_loop())
            logger.info(f"AI Render Engine monitor started for {cfg['name']} -> {cfg['ai_url']}")

    asyncio.create_task(update_suggestion_report("startup"))
    asyncio.create_task(queue_prediction_refresh_loop())

    # Start embedded AI Render Engine workers
    ai_render_worker.start_workers()
    logger.info("Embedded AI Render Engine workers started")

    # Start AI Render Engine Monitor for the local embedded worker if configured specifically
    if AI_RENDER_ENGINE_URL:
        # Check if we already added it via ENGINES_CONFIG (avoid double polling)
        if not any(m.url == AI_RENDER_ENGINE_URL.rstrip("/") for m in ai_render_monitors):
            ai_render_monitor = AiRenderEngineMonitor(
                url=AI_RENDER_ENGINE_URL,
                api_key=AI_RENDER_ENGINE_API_KEY,
            )
            ai_render_monitors.append(ai_render_monitor)
            asyncio.create_task(ai_render_monitor.poll_loop())
            logger.info(
                f"AI Render Engine monitor started (Default/Local) -> {AI_RENDER_ENGINE_URL}"
            )
        else:
            # Find the one we already created
            ai_render_monitor = next((m for m in ai_render_monitors if m.url == AI_RENDER_ENGINE_URL.rstrip("/")), None)

    # External fallback mirror (legacy/fixed endpoint support)
    if EXTERNAL_AI_RENDER_ENGINE_URL:
        if not any(m.url == EXTERNAL_AI_RENDER_ENGINE_URL.rstrip("/") for m in ai_render_monitors):
            asyncio.create_task(_poll_external_ai_render_engine())
            logger.info(
                f"External AI Render Engine mirror started (Legacy/Static) -> {EXTERNAL_AI_RENDER_ENGINE_URL}"
            )

async def _poll_external_ai_render_engine() -> None:
    """Mirror the external SD AI render engine into the monitor state."""
    if not EXTERNAL_AI_RENDER_ENGINE_URL:
        return

    logger_ext = logging.getLogger("AI_Render_External_Mirror")
    logger_ext.info(f"External AI render mirror started. Engine at: {EXTERNAL_AI_RENDER_ENGINE_URL}")

    headers: Dict[str, str] = {}
    if EXTERNAL_AI_RENDER_ENGINE_API_KEY:
        headers["X-API-Key"] = EXTERNAL_AI_RENDER_ENGINE_API_KEY

    async with httpx.AsyncClient(timeout=15.0) as client:
        while True:
            try:
                try:
                    status_res = await client.get(f"{EXTERNAL_AI_RENDER_ENGINE_URL}/engine-status", headers=headers)
                    if status_res.status_code == 200:
                        with external_ai_render_lock:
                            external_ai_render_state.online = True
                            external_ai_render_state.last_check = datetime.now()
                        try:
                            health_data = status_res.json()
                            with external_ai_render_lock:
                                external_ai_render_state.is_paused = health_data.get("is_paused", False)
                        except Exception:
                            pass
                    else:
                        with external_ai_render_lock:
                            external_ai_render_state.online = False
                except Exception:
                    with external_ai_render_lock:
                        external_ai_render_state.online = False

                if not external_ai_render_state.online:
                    await asyncio.sleep(AI_RENDER_POLL_INTERVAL)
                    continue

                try:
                    queue_res = await client.get(f"{EXTERNAL_AI_RENDER_ENGINE_URL}/queue-status-public", headers=headers)
                    if queue_res.status_code in {401, 403, 404}:
                        queue_res = await client.get(
                            f"{EXTERNAL_AI_RENDER_ENGINE_URL}/queue-status",
                            headers=headers,
                        )
                    if queue_res.status_code == 200:
                        data = queue_res.json()
                        jobs_list = data.get("jobs", [])

                        with external_ai_render_lock:
                            external_ai_render_state.online = True
                            external_ai_render_state.last_check = datetime.now()
                            external_ai_render_state.is_paused = data.get("is_paused", False)

                            remote_ids = set()
                            for rjob in jobs_list:
                                jid = rjob.get("job_id", "")
                                if not jid:
                                    continue
                                remote_ids.add(jid)
                                external_ai_render_jobs[jid] = {
                                    "job_id": jid,
                                    "type": rjob.get("type", "convert_day"),
                                    "display_type": rjob.get("display_type", "sd_airender"),
                                    "render_type": rjob.get("render_type", "sd_airender"),
                                    "status": rjob.get("status", "unknown"),
                                    "project_id": rjob.get("project_id", 0),
                                    "gallery_id": rjob.get("gallery_id", 0),
                                    "user_id": rjob.get("user_id", 0),
                                    "progress": rjob.get("progress", 0),
                                    "message": rjob.get("message", ""),
                                    "current_step": rjob.get("current_step", ""),
                                    "queued_at": rjob.get("queued_at"),
                                    "started_at": rjob.get("started_at"),
                                    "completed_at": rjob.get("completed_at"),
                                    "failed_at": rjob.get("failed_at"),
                                    "error": rjob.get("error"),
                                    "image_url": rjob.get("image_url"),
                                    "day_url": rjob.get("day_url"),
                                    "night_url": rjob.get("night_url"),
                                    "details": rjob.get("details") or {k: v for k, v in rjob.items() if k not in {
                                        "job_id", "type", "status", "project_id", "gallery_id", "user_id", "progress",
                                        "message", "current_step", "queued_at", "started_at", "completed_at", "failed_at",
                                        "error", "image_url", "day_url", "night_url"
                                    }},
                                    "engine_name": "sd_airender",
                                    "source_engine": "sd_airender",
                                    "engine_url": EXTERNAL_AI_RENDER_ENGINE_URL or ai_render_worker.FALLBACK_AI_RENDER_ENGINE_URL or "",
                                    "is_ai_render": True,
                                }
                                # If terminal, add to history if not there
                                if rjob.get("status") in ("completed", "failed", "error"):
                                    if not any(hj.id == jid for hj in job_history):
                                        hist_job = RenderJob(
                                            id=jid,
                                            status=rjob.get("status"),
                                            project_id=rjob.get("project_id"),
                                            gallery_id=rjob.get("gallery_id"),
                                            user_id=rjob.get("user_id"),
                                            type="ai_render",
                                            result={"image_url": rjob.get("image_url") or rjob.get("day_url")},
                                            details=external_ai_render_jobs[jid]["details"]
                                        )
                                        hist_job.completed_at = datetime.now().isoformat()
                                        job_history.append(hist_job)

                            stale_ids = []
                            for existing_id, existing_job in list(external_ai_render_jobs.items()):
                                if existing_id not in remote_ids:
                                    s = existing_job.get("status", "")
                                    if s in ("completed", "failed"):
                                        completed_at = existing_job.get("completed_at") or existing_job.get("failed_at")
                                        if completed_at:
                                            try:
                                                ts = datetime.fromisoformat(completed_at)
                                                if (datetime.now() - ts).total_seconds() > 600:
                                                    stale_ids.append(existing_id)
                                            except Exception:
                                                pass
                                    else:
                                        stale_ids.append(existing_id)
                            for sid in stale_ids:
                                external_ai_render_jobs.pop(sid, None)
                    else:
                        logger_ext.warning(f"External AI render queue-status returned {queue_res.status_code}")
                except Exception as qe:
                    logger_ext.warning(f"External AI render queue poll error: {qe}")
            except Exception as outer:
                logger_ext.error(f"External AI render mirror loop error: {outer}")

            await asyncio.sleep(AI_RENDER_POLL_INTERVAL)

# --- ENDPOINTS (Reflecting Middleware Requirements) ---

@app.get("/")
def read_root():
    any_active = any(e.active_job is not None for e in engines)
    return {"status": "Monitor Online", "active_jobs": any_active, "queue_size": job_queue.qsize()}

@app.get("/status")
def get_status():
    from urllib.parse import urlparse
    def _host(u):
        try:
            return urlparse(u).hostname or ""
        except:
            return ""
            
    ai_hosts = set()
    if AI_RENDER_ENGINE_URL:
        ai_hosts.add(_host(AI_RENDER_ENGINE_URL))
        
    fallback_url = os.getenv("FALLBACK_AI_RENDER_ENGINE_URL", "")
    if fallback_url:
        ai_hosts.add(_host(fallback_url))

    # Aggregate AI stats from mirrored states
    ai_processing = sum(1 for j in ai_render_jobs.values() if j.get("status") == "processing")
    ai_ext_processing = sum(1 for j in external_ai_render_jobs.values() if j.get("status") == "processing")
    
    ai_completed = sum(1 for j in ai_render_jobs.values() if j.get("status") == "completed")
    ai_ext_completed = sum(1 for j in external_ai_render_jobs.values() if j.get("status") == "completed")
    # Count by unique job_id to prevent double-counting forwarded jobs
    all_ai_jobs = {**ai_render_jobs, **external_ai_render_jobs}
    ai_queued = sum(1 for j in all_ai_jobs.values() if j.get("status") in ("queued", "waiting_for_engine"))
    ai_processing = sum(1 for j in all_ai_jobs.values() if j.get("status") == "processing")
    ai_completed = sum(1 for j in all_ai_jobs.values() if j.get("status") == "completed")
    ai_failed = sum(1 for j in all_ai_jobs.values() if j.get("status") in ("failed", "error"))

    waiting_jobs = _get_priority_sorted_jobs()
    processing_jobs = [e.active_job for e in engines if e.active_job]

    # Breakdown for UI separation
    queue_size_4k = len(waiting_jobs)
    queue_size_ai = ai_queued or 0
    processing_count_4k = len(processing_jobs)
    processing_count_ai = ai_processing or 0
    
    # Accurate completed/failed counts by splitting history
    # Terminal history already includes live AI jobs from mirrors and handles de-duplication
    terminal_snaps = _terminal_job_history_snapshot(limit=1000)
    completed_count_4k = len([j for j in terminal_snaps if (j.status or "").lower() == 'completed' and not _is_ai_render_type(j.type)])
    completed_count_ai = len([j for j in terminal_snaps if (j.status or "").lower() == 'completed' and _is_ai_render_type(j.type)])
    failed_count_4k = len([j for j in terminal_snaps if (j.status or "").lower() in ('failed', 'error') and not _is_ai_render_type(j.type)])
    failed_count_ai = len([j for j in terminal_snaps if (j.status or "").lower() in ('failed', 'error') and _is_ai_render_type(j.type)])
    queue_size = queue_size_4k + queue_size_ai
    processing_count = processing_count_4k + processing_count_ai
    completed_count = completed_count_4k + completed_count_ai
    failed_count = failed_count_4k + failed_count_ai
    
    # Check if ANY AI engine is online
    # Note: ai_render_monitors should be defined globally or in the current context
    # If not, we use any_ai_online fallback
    any_ai_online = (not ai_render_worker.is_paused) or \
                    any(m.online for m in ai_render_monitors) if 'ai_render_monitors' in globals() else False or \
                    external_ai_render_state.online

    engine_statuses = []
    
    # 1. First, add standard engines from the monitor list
    for e in engines:
        is_ai_host = _host(e.url) in ai_hosts
        
        # Find if there is a corresponding AI monitor for this engine
        matching_ai_mon = next((m for m in ai_render_monitors if _host(m.url) == _host(e.url)), None) if 'ai_render_monitors' in globals() else None
        
        caps = ["4K Render"]
        if is_ai_host or matching_ai_mon:
            caps.append("AI Render")
            
        ai_status = {
            "online": (matching_ai_mon.online if matching_ai_mon else False) or (not ai_render_worker.is_paused if is_ai_host else False),
            "supported": True if (is_ai_host or matching_ai_mon) else False,
            "url": matching_ai_mon.url if matching_ai_mon else (f"{e.url}/ai-render" if is_ai_host else None)
        }

        engine_statuses.append({
            "name": e.name,
            "url": e.url,
            "online": e.online, # 4K status
            "last_check": e.last_check.isoformat() if e.last_check != datetime.min else None,
            "active_job": e.active_job, 
            "capabilities": caps,
            "ai_render": ai_status
        })

    # 2. Add any AI-only engines that aren't in the 4K list
    if 'ai_render_monitors' in globals():
        for am in ai_render_monitors:
            if not any(_host(es["url"]) == _host(am.url) for es in engine_statuses):
                engine_statuses.append({
                    "name": f"AI Engine {_host(am.url)}",
                    "url": am.url,
                    "online": None, # No 4K support on this engine
                    "last_check": am.last_check.isoformat() if am.last_check != datetime.min else None,
                    "active_job": None,
                    "capabilities": ["AI Render"],
                    "ai_render": {
                        "online": am.online,
                        "supported": True,
                        "url": am.url
                    }
                })

        
    # Estimate AI job wait/ETA in /status for dashboard parity with 4K engine
    all_ai_jobs_list = list(ai_render_jobs.values()) + list(external_ai_render_jobs.values())
    processing_ai_count = sum(1 for j in all_ai_jobs_list if j.get("status") == "processing")
    queued_ai_jobs = [j for j in all_ai_jobs_list if j.get("status") in ("queued", "waiting_for_engine", "forwarded")]
    queued_ai_sorted = sorted(queued_ai_jobs, key=lambda j: j.get("queued_at") or "")
    for idx, j in enumerate(queued_ai_sorted):
        estimated = ai_queue_intelligence.estimate_eta_minutes(processing_ai_count + idx)
        j["estimated_wait_minutes"] = estimated
        j["estimated_eta_minutes"] = estimated

    for j in all_ai_jobs_list:
        if j.get("status") == "processing":
            progress = float(j.get("progress", 0) or 0)
            avg_sec = ai_queue_intelligence.get_average_duration()
            if progress <= 0:
                remaining_seconds = avg_sec
            else:
                remaining_seconds = max(1.0, (100.0 - progress) / 100.0 * avg_sec)
            estimated = round(remaining_seconds / 60.0, 1)
            j["estimated_wait_minutes"] = estimated
            j["estimated_eta_minutes"] = estimated

    # Aggregate active jobs for listing (including AI renders for "Current Process" box)
    active_jobs_list = []
    
    # Add 4K render processing jobs
    for job in processing_jobs:
        active_jobs_list.append({
            "id": job.id,
            "type": job.type,
            "project_id": job.project_id,
            "gallery_id": job.gallery_id,
            "user_id": job.user_id,
            "plan_id": job.plan_id,
            "plan_name": job.plan_name,
            "status": job.status,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "estimated_wait_minutes": job.estimated_wait_minutes,
            "estimated_eta_minutes": job.estimated_wait_minutes,
            "result": job.result
        })
    
    # Mirror AI processing jobs into the active jobs list so dashboard displays them
    for jid, aj in ai_render_jobs.items():
        if aj.get("status") == "processing":
            active_jobs_list.append({
                "id": jid,
                "type": aj.get("type", "ai_render"),
                "project_id": aj.get("project_id"),
                "gallery_id": aj.get("gallery_id"),
                "user_id": aj.get("user_id"),
                "plan_id": aj.get("plan_id", 1),
                "plan_name": aj.get("plan_name", "Free"),
                "status": aj.get("status"),
                "estimated_wait_minutes": aj.get("estimated_wait_minutes"),
                "estimated_eta_minutes": aj.get("estimated_eta_minutes") or aj.get("estimated_wait_minutes"),
                "result": {
                    "progress": aj.get("progress", 0),
                    "step": aj.get("current_step", "Processing"),
                    "message": aj.get("message", "Processing AI render..."),
                    "image_url": aj.get("image_url") or aj.get("day_url"),
                    "details": aj.get("details")
                }
            })
            
    for jid, aj in external_ai_render_jobs.items():
        if aj.get("status") == "processing":
            active_jobs_list.append({
                "id": jid,
                "type": aj.get("type", "sd_airender"),
                "project_id": aj.get("project_id"),
                "gallery_id": aj.get("gallery_id"),
                "user_id": aj.get("user_id"),
                "plan_id": aj.get("plan_id", 1),
                "plan_name": aj.get("plan_name", "Free"),
                "status": "processing",
                "estimated_wait_minutes": aj.get("estimated_wait_minutes"),
                "estimated_eta_minutes": aj.get("estimated_eta_minutes") or aj.get("estimated_wait_minutes"),
                "result": {
                    "progress": aj.get("progress", 0),
                    "step": aj.get("current_step", "Processing"),
                    "message": aj.get("message", ""),
                    "image_url": aj.get("image_url"),
                    "details": aj.get("details")
                }
            })

    return {
        "active_jobs": active_jobs_list, 
        "queue_size": queue_size,
        "queue_size_4k": queue_size_4k,
        "queue_size_ai": queue_size_ai,
        "processing_count": processing_count,
        "processing_count_4k": processing_count_4k,
        "processing_count_ai": processing_count_ai,
        "completed_count": completed_count,
        "completed_count_4k": completed_count_4k,
        "completed_count_ai": completed_count_ai,
        "failed_count": failed_count,
        "failed_count_4k": failed_count_4k,
        "failed_count_ai": failed_count_ai,
        "is_busy": is_monitor_paused,
        "ai_render_engine_online": any_ai_online,
        "queued_jobs": [
            {
                "id": j.id,
                "type": j.type,
                "project_id": j.project_id,
                "gallery_id": j.gallery_id,
                "user_id": j.user_id,
                "plan_id": j.plan_id,
                "plan_name": j.plan_name,
                "status": j.status,
                "created_at": j.created_at,
                "started_at": j.started_at,
                "estimated_wait_minutes": j.estimated_wait_minutes,
                "estimated_eta_minutes": j.estimated_wait_minutes,
                "result": j.result
            }
            for j in waiting_jobs
        ] + [
            {
                "id": aj.get("job_id"),
                "type": aj.get("display_type") or aj.get("type", "ai_render"),
                "project_id": aj.get("project_id"),
                "gallery_id": aj.get("gallery_id"),
                "user_id": aj.get("user_id"),
                "plan_id": aj.get("plan_id", 1),
                "plan_name": aj.get("plan_name", "Free"),
                "status": aj.get("status", "queued"),
                "created_at": aj.get("queued_at"),
                "started_at": aj.get("started_at"),
                "estimated_wait_minutes": aj.get("estimated_wait_minutes"),
                "estimated_eta_minutes": aj.get("estimated_eta_minutes"),
                "result": {
                    "progress": aj.get("progress", 0),
                    "step": aj.get("current_step", "Queued"),
                    "message": aj.get("message", "Waiting in AI queue..."),
                    "details": aj.get("details")
                }
            }
            for aj in queued_ai_sorted
        ],
        "engines": engine_statuses, 
        "history": [
            {
                "id": hj.id,
                "type": hj.type,
                "project_id": hj.project_id,
                "gallery_id": hj.gallery_id,
                "user_id": hj.user_id,
                "plan_id": hj.plan_id,
                "plan_name": hj.plan_name,
                "status": hj.status,
                "created_at": hj.created_at,
                "completed_at": hj.completed_at,
                "result": hj.result
            }
            for hj in _terminal_job_history_snapshot()
        ],
        # --- AI Render Engine Section ---
        "ai_render_engine": {
            "online": (not ai_render_worker.is_paused) or (ai_render_monitor.online if ai_render_monitor else False) or external_ai_render_state.online,
            "local_online": not ai_render_worker.is_paused,
            "external_online": (ai_render_monitor.online if ai_render_monitor else False) or external_ai_render_state.online,
            "url": AI_RENDER_ENGINE_URL,
            "external_url": EXTERNAL_AI_RENDER_ENGINE_URL or None,
            "last_check": (ai_render_monitor.last_check if ai_render_monitor else ai_render_engine_last_check).isoformat()
            if (ai_render_monitor.last_check if ai_render_monitor else ai_render_engine_last_check) != datetime.min
            else None,
            "external_last_check": external_ai_render_state.last_check.isoformat() if external_ai_render_state.last_check != datetime.min else None,
            "is_paused": ai_render_worker.is_paused,
            "jobs_count": len(ai_render_jobs) + (len(external_ai_render_jobs) if 'external_ai_render_jobs' in globals() else 0),
            "busy_hosts": render_lock_manager.get_all_busy_hosts()
        },
    }


@app.get("/history")
def get_history():
    return _terminal_job_history_snapshot()


@app.get("/queue-status")
@app.get("/queue-status-public")
def get_monitor_queue_status():
    """
    Returns the current status of all AI render jobs being tracked by the monitor.
    This fulfills the engine status requirement when the monitor acts as its own AI engine.
    """
    all_jobs = []
    # Add local AI jobs
    for jid, aj in ai_render_jobs.items():
        all_jobs.append({
            "job_id": jid,
            **aj
        })
    # Add external AI jobs
    for jid, aj in external_ai_render_jobs.items():
        if jid not in [j["job_id"] for j in all_jobs]:
            all_jobs.append({
                "job_id": jid,
                **aj
            })
            
    return {
        "queue_size": sum(1 for j in all_jobs if j.get("status") in ("queued", "waiting_for_engine")),
        "active_jobs_count": len(all_jobs),
        "jobs": all_jobs,
        "is_paused": ai_render_worker.is_paused or is_monitor_paused,
        "busy_hosts": render_lock_manager.get_all_busy_hosts(),
        "shared_engine_busy": bool(render_lock_manager.get_all_busy_hosts()),
    }




@app.post("/dashboard/login")
def dashboard_login(creds: LoginSchema):
    env_user = os.getenv("DASHBOARD_USERNAME", "admin")
    env_pass = os.getenv("DASHBOARD_PASSWORD", "admin")
    
    if creds.username == env_user and creds.password == env_pass:
        return {"status": "success", "token": "mock-session-token"} # Simple auth for now
    raise HTTPException(status_code=401, detail="Invalid credentials")

@app.get("/suggestion-report")
async def get_suggestion_report():
    report_path = os.path.join(SUGGESTION_DIR, SUGGESTION_REPORT_FILENAME)
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail="Suggestion report not generated yet.")
    return FileResponse(
        report_path, 
        media_type="application/pdf", 
        filename=SUGGESTION_REPORT_FILENAME
    )


@app.get("/download-job/{job_id}")
def download_job(job_id: str):
    """Zips the job artifacts and returns them."""
    job_dir = os.path.join(TEMP_JOB_DIR, job_id)
    if not os.path.exists(job_dir):
        raise HTTPException(status_code=404, detail="Job artifacts not found")
        
    # Create in-memory zip
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for root, dirs, files in os.walk(job_dir):
            for file in files:
                file_path = os.path.join(root, file)
                zip_file.write(file_path, os.path.basename(file_path))
                
    zip_buffer.seek(0)
    
    return StreamingResponse(
        zip_buffer, 
        media_type="application/zip", 
        headers={"Content-Disposition": f"attachment; filename=job_{job_id}_details.zip"}
    )


# 1. Video Endpoint
@app.post("/generate-4k-video/")
async def queue_video(
    project_id: int = Query(..., alias="ProjectId"),
    gallery_id: int = Query(..., alias="Id"),
    user_id: int = Query(0, alias="UserId"),
    plan_id: int = Query(1, alias="PlanId"),
    plan_name: str = Query("Free", alias="PlanName"),
    payload: Dict[str, Any] = Body(...),
    current_user: models.User = Depends(verify_api_key)
):
    # Priority Logic:
    # Plan 3 (Pro Plus): Priority 1
    # Unknown Plans: Priority 1
    # Plan 2 (Pro): Priority 2
    # Plan 1 (Free): Priority 3
    priority = _plan_priority_value(plan_id)

    job_id = str(uuid4())
    job = RenderJob(
        id=job_id,
        type="video",
        project_id=project_id,
        gallery_id=gallery_id,
        user_id=user_id,
        plan_id=plan_id,
        plan_name=plan_name,
        payload=payload,
        status="queued",
        created_at=datetime.now().isoformat()
    )
    save_job_artifacts(job)
    
    global queue_counter
    queue_counter += 1
    await job_queue.put((priority, queue_counter, job))
    await refresh_queue_intelligence("job_queued")
    
    # Peek at queue for prediction
    queued_jobs = _get_priority_sorted_jobs()
    
    prediction = queue_intelligence.build_queue_predictions(
        queued_jobs=queued_jobs,
        active_jobs=[engine.active_job for engine in engines if engine.active_job and engine.active_job.status == "processing"],
        engine_capacity=_current_engine_capacity(),
    ).get(job.id, {})
    return {
        "status": "queued",
        "message": prediction.get("message", "Video render initialized"),
        "job_id": job_id,
        "estimated_wait_min_minutes": prediction.get("estimated_wait_min_minutes"),
        "estimated_wait_minutes": prediction.get("estimated_wait_minutes"),
        "estimated_wait_max_minutes": prediction.get("estimated_wait_max_minutes"),
        "estimated_duration_min_minutes": prediction.get("estimated_duration_min_minutes"),
        "estimated_duration_minutes": prediction.get("estimated_duration_minutes"),
        "estimated_duration_max_minutes": prediction.get("estimated_duration_max_minutes"),
        "estimated_completion_minutes": prediction.get("estimated_completion_minutes"),
        "estimated_start_at": prediction.get("estimated_start_at"),
        "estimated_completion_min_minutes": prediction.get("estimated_completion_min_minutes"),
        "estimated_completion_max_minutes": prediction.get("estimated_completion_max_minutes"),
    }

@app.post("/api/status-update")
async def receive_status_update(
    JobId: str = Form(...),
    Status: int = Form(...),
    StatusText: str = Form(...),
    Step: str = Form(...),
    Progress: str = Form(...),
    StatusMessage: str = Form(""),
    ProjectId: str = Form(""),
    Id: str = Form(""),
    UserId: str = Form(""),
    RenderType: str = Form("IMAGE"),
    # Accept common aliases via Form for flexibility
    ImageUrl: Optional[str] = Form(None),
    image_url: Optional[str] = Form(None),
    VideoUrl: Optional[str] = Form(None),
    video_url: Optional[str] = Form(None),
    Details: Optional[str] = Form(None),
):
    """
    Receives real-time status updates pushed by the Engine.
    """
    final_image_url = ImageUrl or image_url
    final_video_url = VideoUrl or video_url
    
    # Check Details for URLs if still missing
    parsed_details = {}
    if Details:
        try:
            parsed_details = json.loads(Details)
            if not final_image_url:
                final_image_url = parsed_details.get("image_url") or parsed_details.get("ImageUrl") or parsed_details.get("output_url")
            if not final_video_url:
                final_video_url = parsed_details.get("video_url") or parsed_details.get("VideoUrl") or parsed_details.get("output_url")
        except json.JSONDecodeError:
            pass

    render_type_is_ai = _is_ai_render_type(RenderType)
    incoming_status_text = (StatusText or "").strip().lower()
    if not incoming_status_text:
        incoming_status_text = "completed" if Status == 2 else "failed" if Status == 4 else "processing"

    def _is_terminal_status(value: Optional[str]) -> bool:
        return str(value or "").strip().lower() in {"completed", "failed", "error", "cancelled"}

    # 1. Update in-memory job if active
    # Find which engine is running this job
    target_job = None
    target_engine = None
    ai_job_data: Optional[Dict[str, Any]] = None
    
    for engine in engines:
        if engine.active_job and engine.active_job.id == JobId:
            target_job = engine.active_job
            target_engine = engine
            break

    # If Not Found in Unreal Engine monitors, check AI render job dictionaries
    if not target_job:
        with ai_render_worker.ai_queue_lock:
            # Check both internal and external-mirrored AI job lists
            ai_job_data = ai_render_worker.active_chatgpt_jobs.get(JobId) or ai_render_worker.active_convert_day_jobs.get(JobId)
            if not ai_job_data:
                ai_job_data = ai_render_jobs.get(JobId) or external_ai_render_jobs.get(JobId)
            
            if ai_job_data:
                # Wrap AI job in a RenderJob-like object for push_external_status_update
                target_job = RenderJob(
                    id=JobId,
                    type=ai_job_data.get("type", "ai_render"),
                    project_id=int(ProjectId) if ProjectId else ai_job_data.get("project_id", 0),
                    gallery_id=int(Id) if Id else ai_job_data.get("gallery_id", 0),
                    user_id=int(UserId) if UserId else ai_job_data.get("user_id", 0),
                    payload={},
                    status=ai_job_data.get("status", "processing"),
                    created_at=ai_job_data.get("queued_at") or datetime.now().isoformat(),
                    plan_id=ai_job_data.get("plan_id", 1),
                    plan_name=ai_job_data.get("plan_name", "Free")
                )
                # Sync results and other metadata
                target_job.result = {
                    "message": ai_job_data.get("message", ""),
                    "progress": ai_job_data.get("progress", 0),
                    "step": ai_job_data.get("current_step", ""),
                    "image_url": ai_job_data.get("image_url") or ai_job_data.get("day_url")
                }
                # Preserve existing signature to avoid duplicate pushes
                target_job.last_external_status_signature = ai_job_data.get("last_external_status_signature")
            
    if target_job:
        current_status_text = str(getattr(target_job, "status", "") or "").strip().lower()
        if _is_terminal_status(current_status_text) and incoming_status_text != current_status_text:
            # Preserve terminal state against late "processing" / ETA updates.
            if final_image_url or final_video_url or parsed_details:
                if not target_job.result:
                    target_job.result = {}
                if final_image_url:
                    target_job.result["image_url"] = final_image_url
                if final_video_url:
                    target_job.result["video_url"] = final_video_url
                if parsed_details:
                    target_job.result["details"] = parsed_details
            return {"status": "received", "ignored": True, "reason": "terminal_state_preserved"}

        # Map numeric status code to text status
        if Status == 4:  # Error/Failed
            target_job.status = "failed"
        elif Status == 2:  # Completed
            target_job.status = "completed"
        elif Status == 1:  # Processing
            target_job.status = "processing"
        else:
            # Fallback to StatusText if provided
            target_job.status = StatusText.lower() if StatusText else "processing"
        
        if not target_job.result:
            target_job.result = {}
            
        target_job.result["step"] = Step
        target_job.result["progress"] = int(Progress) if Progress else 0
        if final_image_url:
            target_job.result["image_url"] = final_image_url
        if final_video_url:
            target_job.result["video_url"] = final_video_url

        if target_job.status == "completed":
            target_job.result["message"] = StatusMessage or "Your render is ready!"
        elif target_job.status == "failed":

             target_job.result["message"] = FAILED_RENDER_MESSAGE
        else:
             target_job.result["message"] = StatusMessage or Step or "Processing update received"

        # Merge parsed details with engine name
        extra_details = parsed_details or {}
        if target_engine:
            extra_details.setdefault("engine_name", target_engine.name)
        if RenderType:
            target_job.result["render_type"] = RenderType
        if extra_details:
            target_job.result["details"] = extra_details

        # Keep the shared GPU/engine slot aligned across 4K and AI jobs.
        shared_engine_url = ""
        if target_engine:
            shared_engine_url = target_engine.url
        elif render_type_is_ai:
            if ai_job_data:
                shared_engine_url = (
                    str(ai_job_data.get("engine_url") or "")
                    or str((ai_job_data.get("details") or {}).get("engine_url") or "")
                ).strip()
            if not shared_engine_url:
                shared_engine_url = (
                    EXTERNAL_AI_RENDER_ENGINE_URL
                    if JobId in external_ai_render_jobs
                    else ai_render_worker.AI_RENDER_ENGINE_URL
                ).strip()

        if shared_engine_url:
            shared_host = render_lock_manager.get_hostname(shared_engine_url)
            active_lock_states = {
                "queued",
                "processing",
                "starting",
                "rendering",
                "encoding",
                "uploading",
                "initializing",
                "waiting_for_engine",
                "forwarded",
            }
            terminal_lock_states = {"completed", "failed", "error", "rejected", "cancelled"}
            if target_job.status in active_lock_states:
                render_lock_manager.lock_host(shared_host, JobId)
            elif target_job.status in terminal_lock_states:
                render_lock_manager.unlock_host(shared_host, JobId)
        
        # Save artifacts periodically or on final states
        if target_job.status in ["completed", "failed"]:
            target_job.completed_at = datetime.now().isoformat()
            queue_intelligence.record_terminal_job(target_job)
            save_job_artifacts(target_job)
            # Add to main job history so it shows up in the dashboard table
            if not any(hj.id == target_job.id for hj in job_history):
                job_history.append(target_job)
            await refresh_queue_intelligence("job_terminal_status")

        # Forward the status synchronously so terminal updates cannot be
        # reordered behind stale in-flight "processing" callbacks.
        await push_external_status_update(
            target_job,
            status_name=target_job.status,
            step=Step or target_job.result.get("step", "processing"),
            progress=int(Progress) if Progress else target_job.result.get("progress", 0),
            message=target_job.result["message"],
            details=extra_details,
        )
        
        # If this was an AI job, mirror the final signature back to the dictionary to avoid duplicates
        if render_type_is_ai:
            with ai_render_worker.ai_queue_lock:
                ai_job_data = ai_render_worker.active_chatgpt_jobs.get(JobId) or ai_render_worker.active_convert_day_jobs.get(JobId)
                if not ai_job_data:
                    ai_job_data = ai_render_jobs.get(JobId) or external_ai_render_jobs.get(JobId)
                if ai_job_data:
                    ai_job_data["last_external_status_signature"] = target_job.last_external_status_signature
                    # Also update mirrored status/progress if it came from an external update
                    ai_job_data["status"] = target_job.status
                    ai_job_data["progress"] = target_job.result["progress"]
                    ai_job_data["message"] = target_job.result["message"]
                    ai_job_data["current_step"] = Step or target_job.result.get("step")
                    
                    # Sync URLs and Details for frontend display
                    if final_image_url:
                        ai_job_data["image_url"] = final_image_url
                    if final_video_url:
                        ai_job_data["video_url"] = final_video_url
                    if "day_url" in target_job.result:
                        ai_job_data["day_url"] = target_job.result["day_url"]
                    if "night_url" in target_job.result:
                        ai_job_data["night_url"] = target_job.result["night_url"]
                    
                    # Ensure Details are synced back to the AI job dictionary
                    if extra_details:
                        ai_job_data["details"] = extra_details
                    elif "details" in target_job.result:
                        ai_job_data["details"] = target_job.result["details"]
            
    return {"status": "received"}

# 2. Image Endpoint
@app.post("/generate-4k-render/")
async def queue_image(
    project_id: int = Query(..., alias="ProjectId"),
    gallery_id: int = Query(..., alias="Id"),
    user_id: int = Query(0, alias="UserId"),
    plan_id: int = Query(1, alias="PlanId"),
    plan_name: str = Query("Free", alias="PlanName"),
    payload: Dict[str, Any] = Body(...),
    current_user: models.User = Depends(verify_api_key)
):
    # Priority Logic (Same as video)
    priority = _plan_priority_value(plan_id)

    job_id = str(uuid4())
    job = RenderJob(
        id=job_id,
        type="image", 
        project_id=project_id,
        gallery_id=gallery_id,
        user_id=user_id,
        plan_id=plan_id,
        plan_name=plan_name,
        payload=payload,
        status="queued",
        created_at=datetime.now().isoformat()
    )
    save_job_artifacts(job)
    
    global queue_counter
    queue_counter += 1
    await job_queue.put((priority, queue_counter, job))
    await refresh_queue_intelligence("job_queued")
    
    # Peek at queue for prediction
    queued_jobs = _get_priority_sorted_jobs()
    
    prediction = queue_intelligence.build_queue_predictions(
        queued_jobs=queued_jobs,
        active_jobs=[engine.active_job for engine in engines if engine.active_job and engine.active_job.status == "processing"],
        engine_capacity=_current_engine_capacity(),
    ).get(job.id, {})
    return {
        "status": "queued",
        "message": prediction.get("message", "Render initialized"),
        "job_id": job_id,
        "estimated_wait_min_minutes": prediction.get("estimated_wait_min_minutes"),
        "estimated_wait_minutes": prediction.get("estimated_wait_minutes"),
        "estimated_wait_max_minutes": prediction.get("estimated_wait_max_minutes"),
        "estimated_duration_min_minutes": prediction.get("estimated_duration_min_minutes"),
        "estimated_duration_minutes": prediction.get("estimated_duration_minutes"),
        "estimated_duration_max_minutes": prediction.get("estimated_duration_max_minutes"),
        "estimated_completion_minutes": prediction.get("estimated_completion_minutes"),
        "estimated_start_at": prediction.get("estimated_start_at"),
        "estimated_completion_min_minutes": prediction.get("estimated_completion_min_minutes"),
        "estimated_completion_max_minutes": prediction.get("estimated_completion_max_minutes"),
    }


# =====================================================================
# AI RENDER ENGINE STATUS (reads from embedded ai_render_worker)
# =====================================================================

@app.get("/ai-render-status")
def get_ai_render_status():
    """Returns the live AI Render Engine status and all tracked AI render jobs.
    Reads directly from the embedded ai_render_worker module."""
    jobs_snapshot = ai_render_worker.get_all_jobs_snapshot()

    queued_count = sum(1 for j in jobs_snapshot if j.get("status") == "queued")
    processing_count = sum(1 for j in jobs_snapshot if j.get("status") == "processing")
    completed_count = sum(1 for j in jobs_snapshot if j.get("status") == "completed")
    failed_count = sum(1 for j in jobs_snapshot if j.get("status") == "failed")

    ai_jobs_data = []
    # queue position computed by get_all_jobs_snapshot now, keep fallback for any missing
    processing_job_count = sum(1 for job in jobs_snapshot if job.get("status") == "processing")
    for job in jobs_snapshot:
        raw_type = job.get("type", "ai_render")
        is_premium = (raw_type == "chatgpt_day_night")

        # ensure ETA exists for all jobs
        estimated_eta = job.get("estimated_eta_minutes")
        if estimated_eta is None:
            if job.get("status") in ("queued", "waiting_for_engine", "forwarded"):
                queue_position = job.get("queue_position", 0)
                jobs_ahead = max(0, processing_job_count + max(0, queue_position - 1))
                estimated_eta = ai_queue_intelligence.estimate_eta_minutes(jobs_ahead)
            elif job.get("status") == "processing":
                progress = float(job.get("progress", 0) or 0)
                avg_sec = ai_queue_intelligence.get_average_duration()
                remaining_seconds = avg_sec if progress <= 0 else max(1.0, (100.0 - progress) / 100.0 * avg_sec)
                estimated_eta = round(remaining_seconds / 60.0, 1)
            else:
                estimated_eta = 0.0

        source = job.get("queue_source", "Local Engine" if not job.get("external_job_id") else "External Fallback")

        enriched_job = {
            **job,
            "is_premium": is_premium,
            "estimated_eta_minutes": estimated_eta,
            "estimated_wait_minutes": estimated_eta,
            "queue_source": source,
            "display_priority": "Premium" if is_premium else "Standard"
        }
        ai_jobs_data.append(enriched_job)

    return {
        "engine_online": True,  # Embedded — always online when monitor is running
        "engine_url": "embedded://ai-render-worker",
        "engine_name": "Embedded AI Engine",
        "queued": queued_count,
        "processing": processing_count,
        "completed": completed_count,
        "failed": failed_count,
        "is_paused": ai_render_worker.is_paused,
        "jobs": ai_jobs_data,
        "ai_avg_duration_seconds": ai_queue_intelligence.get_average_duration(),
        "busy_hosts": render_lock_manager.get_all_busy_hosts()
    }


@app.get("/ai-render-status-merged")
def get_ai_render_status_merged():
    """Returns a merged AI render feed for the dashboard."""
    embedded_jobs = ai_render_worker.get_all_jobs_snapshot()
    embedded_online = ai_render_monitor.online if ai_render_monitor else True
    embedded_paused = ai_render_monitor.is_paused if ai_render_monitor else ai_render_worker.is_paused
    embedded_last_check = ai_render_monitor.last_check if ai_render_monitor else datetime.now()
    with external_ai_render_lock:
        external_jobs = [{"job_id": job_id, **job_info} for job_id, job_info in external_ai_render_jobs.items()]
        external_online = external_ai_render_state.online
        external_paused = external_ai_render_state.is_paused
        external_last_check = external_ai_render_state.last_check

    # Deduplicate: if a local job has 'external_job_id', and that ID is in external_jobs, merge them.
    # We prefer the local job ID for continuity, but external job status for accuracy.
    merged_jobs = []
    mapped_external_ids = set()
    
    # 1. Map local jobs to their potential external counterparts
    for lj in embedded_jobs:
        ext_id = lj.get("external_job_id")
        if ext_id:
            # Find the corresponding external job
            matched_ext = next((ej for ej in external_jobs if ej["job_id"] == ext_id), None)
            if matched_ext:
                # Merge: Prefer external status/progress, but use local job_id
                merged = {**matched_ext, "job_id": lj["job_id"], "external_id": matched_ext["job_id"]}
                merged_jobs.append(merged)
                mapped_external_ids.add(ext_id)
                continue
        merged_jobs.append(lj)
        
    # 2. Add external jobs that aren't counterparts of local ones (orphans or manual starts)
    for ej in external_jobs:
        if ej["job_id"] not in mapped_external_ids:
            # Optional: Match by Project/Gallery/User if ID mapping is missing but metadata is identical
            metadata_match = next((j for j in merged_jobs if j.get("project_id") == ej.get("project_id") 
                                 and j.get("gallery_id") == ej.get("gallery_id")
                                 and j.get("status") in ("forwarded", "waiting_for_engine")), None)
            if metadata_match:
                 # Correlation by metadata
                 metadata_match.update({**ej, "job_id": metadata_match["job_id"], "external_id": ej["job_id"]})
                 continue
            
            merged_jobs.append(ej)

    def _normalize_ai_job(job: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(job)
        details = normalized.get("details") or {}
        if not isinstance(details, dict):
            details = {}

        image_url = (
            normalized.get("image_url")
            or normalized.get("day_url")
            or normalized.get("night_url")
            or details.get("image_url")
            or details.get("output_url")
            or details.get("blob_url")
            or details.get("day_url")
            or details.get("night_url")
        )
        if image_url:
            normalized["image_url"] = image_url

        progress = int(normalized.get("progress", 0) or 0)
        status = str(normalized.get("status") or "queued").lower()
        if normalized.get("completed_at") or status == "completed":
            normalized["status"] = "completed"
            normalized["progress"] = 100
            normalized["estimated_wait_minutes"] = 0.0
            normalized["estimated_eta_minutes"] = 0.0
            normalized["current_step"] = "completed"
            if not normalized.get("message"):
                normalized["message"] = "AI render completed successfully."
        elif image_url and progress >= 100:
            normalized["status"] = "completed"
            normalized["progress"] = 100
            normalized["current_step"] = "completed"

        return normalized

    jobs_snapshot = [_normalize_ai_job(job) for job in merged_jobs]

    queued_count = sum(1 for j in jobs_snapshot if j.get("status") == "queued")
    processing_count = sum(1 for j in jobs_snapshot if j.get("status") == "processing")
    completed_count = sum(1 for j in jobs_snapshot if j.get("status") == "completed")
    failed_count = sum(1 for j in jobs_snapshot if j.get("status") == "failed")


    # Ensure merged jobs have estimated ETA for front-end display (route brother to /ai-render-status)
    merged_jobs_with_eta = []
    processing_job_count = sum(1 for job in jobs_snapshot if job.get("status") == "processing")
    for job in jobs_snapshot:
        eta = job.get("estimated_eta_minutes")
        if eta is None:
            if job.get("status") in ("queued", "waiting_for_engine", "forwarded"):
                position = job.get("queue_position", 0)
                jobs_ahead = max(0, processing_job_count + max(0, position - 1))
                eta = ai_queue_intelligence.estimate_eta_minutes(jobs_ahead)
            elif job.get("status") == "processing":
                progress = float(job.get("progress", 0) or 0)
                avg_sec = ai_queue_intelligence.get_average_duration()
                remaining_seconds = avg_sec if progress <= 0 else max(1.0, (100.0 - progress) / 100.0 * avg_sec)
                eta = round(remaining_seconds / 60.0, 1)
            else:
                eta = 0.0
        merged_jobs_with_eta.append({**job, "estimated_eta_minutes": eta, "estimated_wait_minutes": eta})

    return {
        "engine_online": embedded_online or external_online,
        "local_engine_online": embedded_online,
        "external_engine_online": external_online,
        "engine_url": "embedded://ai-render-worker",
        "external_engine_url": EXTERNAL_AI_RENDER_ENGINE_URL or None,
        "engine_last_check": embedded_last_check.isoformat() if embedded_last_check != datetime.min else datetime.now().isoformat(),
        "external_engine_last_check": external_last_check.isoformat() if external_last_check != datetime.min else None,
        "is_paused": embedded_paused or external_paused,
        "use_chatgpt": ai_render_worker.USE_CHATGPT,
        "total_jobs": len(merged_jobs_with_eta),
        "queued": queued_count,
        "processing": processing_count,
        "completed": completed_count,
        "failed": failed_count,
        "jobs": merged_jobs_with_eta,
    }



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=MONITOR_PORT)
