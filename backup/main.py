# filename: main.py
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query, Body, Depends, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List, Set, Dict, Any
from typing_extensions import Annotated
import os
import sys
import json
import uuid
import subprocess
import requests
import tempfile
from urllib.parse import urlparse
from datetime import datetime
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, wait
import shlex
import re
import glob
from app.database import models, session
from app.services import auth_service
from app.services.render_logger import RenderLogger
from app.services.lock_manager import render_lock_manager
from threading import Lock, Thread
import queue
import signal
import asyncio
import logging
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()



map_lock = Lock()

# --- CONSOLE COLORS ---
COLOR_RESET = "\033[0m"
COLOR_GREEN = "\033[92m"
COLOR_YELLOW = "\033[93m"
COLOR_RED = "\033[91m"
COLOR_BLUE = "\033[94m"

# QuickEdit disable removed as it's less critical for a pure API service, but can be kept if desired. For now, assuming cleanup.


# --- RENDER QUEUE SYSTEM ---
# Queue to hold render jobs (processes one at a time to avoid Unreal Engine conflicts)
render_queue = queue.Queue()
queue_lock = Lock()
active_jobs = {}  # Track job status: {job_id: {"status": "queued|processing|completed|failed", "position": int}}
is_shutting_down = False  # Flag to track shutdown state


def _graceful_shutdown(signum, frame):
    """
    Graceful shutdown handler - sends error status to all active jobs.
    Called when Ctrl+C or terminal close is detected.
    """
    global is_shutting_down
    
    if is_shutting_down:
        return  # Already shutting down
    
    is_shutting_down = True
    
    print(f"\n{COLOR_YELLOW}{'='*80}")
    print(f"⚠️  SHUTDOWN SIGNAL RECEIVED - Initiating graceful shutdown...")
    print(f"{'='*80}{COLOR_RESET}\n")
    
    # 1. Stop accepting new jobs
    print(f"🛑 Stopping new job acceptance...")
    
    # Get current queue status
    with queue_lock:
        queued_jobs = [(job_id, info) for job_id, info in active_jobs.items() if info.get('status') == 'queued']
        processing_jobs = [(job_id, info) for job_id, info in active_jobs.items() if info.get('status') == 'processing']
        total_jobs = len(queued_jobs) + len(processing_jobs)
    
    # Print queue summary
    print(f"\n📊 Current Queue Status:")
    print(f"   Total Active Jobs: {total_jobs}")
    print(f"   Queued Jobs: {len(queued_jobs)}")
    print(f"   Processing Jobs: {len(processing_jobs)}")
    
    if total_jobs == 0:
        print(f"\n{COLOR_GREEN}✓ Queue: NULL (No active jobs to cancel){COLOR_RESET}\n")
    else:
        print(f"\n📋 Job Details:")
    
    # 2. Send error status to all queued jobs
    if queued_jobs:
        print(f"\n📤 Sending error status to {len(queued_jobs)} queued job(s)...")
        for job_id, job_info in queued_jobs:
            job_type = job_info.get('type', 'IMAGE').upper()
            project_id = job_info.get('project_id', 'N/A')
            gallery_id = job_info.get('gallery_id', 'N/A')
            print(f"   → Job: {job_id[:8]}... | Type: {job_type} | Project: {project_id} | Gallery: {gallery_id}")
            try:
                _send_status_update(
                    project_id=job_info.get('project_id', 0),
                    gallery_id=job_info.get('gallery_id', 0),
                    user_id=0,
                    job_id=job_id,
                    status="error",
                    step="shutdown",
                    progress=0,
                    message="Sorry, the rendering process was interrupted.",
                    render_type=job_type
                )
                print(f"     ✓ Status 4 (Error) sent successfully")
            except Exception as e:
                print(f"     ⚠️  Failed to send status: {e}")
            
            # UPDATE LOCAL STATE
            with queue_lock:
                if job_id in active_jobs:
                    active_jobs[job_id]['status'] = 'failed'
                    active_jobs[job_id]['error'] = 'Server shutdown - job cancelled'
                    active_jobs[job_id]['failed_at'] = datetime.now().isoformat()
                    active_jobs[job_id]['message'] = 'Sorry, the rendering process was interrupted.'
    
    # 3. Send error status to currently processing job
    if processing_jobs:
        print(f"\n📤 Sending error status to {len(processing_jobs)} processing job(s)...")
        for job_id, job_info in processing_jobs:
            job_type = job_info.get('type', 'IMAGE').upper()
            project_id = job_info.get('project_id', 'N/A')
            gallery_id = job_info.get('gallery_id', 'N/A')
            print(f"   → Job: {job_id[:8]}... | Type: {job_type} | Project: {project_id} | Gallery: {gallery_id}")
            try:
                _send_status_update(
                    project_id=job_info.get('project_id', 0),
                    gallery_id=job_info.get('gallery_id', 0),
                    user_id=0,
                    job_id=job_id,
                    status="error",
                    step="shutdown",
                    progress=0,
                    message="Sorry, the rendering process was interrupted.",
                    render_type=job_type
                )
                print(f"     ✓ Status 4 (Error) sent successfully")
            except Exception as e:
                print(f"     ⚠️  Failed to send status: {e}")
            
            # UPDATE LOCAL STATE to ensure monitoring dashboard sees the failure immediately
            with queue_lock:
                if job_id in active_jobs:
                    active_jobs[job_id]['status'] = 'failed'
                    active_jobs[job_id]['error'] = 'Server shutdown - render interrupted'
                    active_jobs[job_id]['failed_at'] = datetime.now().isoformat()
                    active_jobs[job_id]['message'] = 'Sorry, the rendering process was interrupted.'

    
    # 4. Terminate Unreal Engine processes
    # (Removed Unreal Engine termination logic)
    
    # 5. Signal queue worker to stop
    try:
        render_queue.put(None)  # Poison pill
    except:
        pass
    
    print(f"\n{COLOR_GREEN}✅ Graceful shutdown complete{COLOR_RESET}")
    print(f"{'='*80}\n")
    
    # Don't call sys.exit() - let the server shut down naturally
    # This prevents SystemExit from propagating through async operations

def render_queue_worker():
    """
    Background worker thread that processes render jobs one at a time from the queue.
    This prevents multiple Unreal Engine instances from running simultaneously.
    """
    print(f"\n{'='*80}\n🔄 RENDER QUEUE WORKER STARTED\n{'='*80}\n")
    
    while True:
        try:
            # Get next job from queue (blocks until a job is available)
            job_data = render_queue.get()
            
            if job_data is None:  # Poison pill to stop the worker
                print(f"{COLOR_YELLOW}🛑 Queue worker received shutdown signal{COLOR_RESET}")
                break
            
            # Check if shutting down
            if is_shutting_down:
                print(f"{COLOR_YELLOW}⚠️  Skipping job due to shutdown{COLOR_RESET}")
                render_queue.task_done()
                continue
            
            job_id = job_data['job_id']
            job_type = job_data['type']  # 'image' or 'video'
            
            # GPU Mutual Exclusion Check - prevent concurrent renders with AI render
            local_host = "localhost"  # Main render worker is always local to this process
            if render_lock_manager.is_host_busy(local_host):
                # Host busy with AI render, put job back and wait
                render_queue.put(job_data)
                time.sleep(5)
                continue
            
            # Update job status to processing
            with queue_lock:
                if job_id in active_jobs:
                    active_jobs[job_id]['status'] = 'processing'
                    active_jobs[job_id]['started_at'] = datetime.now().isoformat()
                    active_jobs[job_id]['progress'] = 0
                    active_jobs[job_id]['current_step'] = 'starting'
                    active_jobs[job_id]['message'] = 'Starting render process'
            
            print(f"\n{'='*80}\n🎬 PROCESSING JOB FROM QUEUE\n{'='*80}")
            print(f"Job ID: {job_id}")
            print(f"Type: {job_type.upper()}")
            print(f"Queue Size: {render_queue.qsize()} remaining")
            print(f"{'='*80}\n")
            
            try:
                # Lock the GPU for this render
                render_lock_manager.lock_host(local_host, job_id)
                
                # Execute the appropriate simulated render function
                print(f"👉 Starting simulated {job_type} render for Job {job_id}")
                
                if job_type == 'image':
                    _background_render_task(
                        job_data['project_id'],
                        job_data['gallery_id'],
                        job_data['payload'],
                        job_id,
                        job_data['user_id']
                    )
                elif job_type == 'video':
                    _background_video_render_task(
                        job_data['project_id'],
                        job_data['gallery_id'],
                        job_data['payload'],
                        job_id,
                        job_data['user_id']
                    )
                
                # Mark job as completed in local state if not already set by the task
                with queue_lock:
                    if job_id in active_jobs and active_jobs[job_id]['status'] not in ['completed', 'failed']:
                        active_jobs[job_id]['status'] = 'completed'
                        active_jobs[job_id]['completed_at'] = datetime.now().isoformat()
                        active_jobs[job_id]['progress'] = 100
                        active_jobs[job_id]['current_step'] = 'completed'
                        active_jobs[job_id]['message'] = 'Render completed successfully'
                
                print(f"\n{COLOR_GREEN}✅ Job {job_id} completed successfully{COLOR_RESET}\n")
                
            except Exception as e:
                # Mark job as failed
                with queue_lock:
                    if job_id in active_jobs:
                        active_jobs[job_id]['status'] = 'failed'
                        active_jobs[job_id]['error'] = str(e)
                        active_jobs[job_id]['failed_at'] = datetime.now().isoformat()
                        # Keep previous progress if available, otherwise 0
                        # But typically the specific task catches its own errors and updates status.
                        # This is a fallback for the worker loop.
                        if 'progress' not in active_jobs[job_id]:
                             active_jobs[job_id]['progress'] = 0
                        active_jobs[job_id]['current_step'] = 'failed'
                        active_jobs[job_id]['message'] = f'System failed: {str(e)}'
                
                print(f"\n{COLOR_RED}❌ Job {job_id} failed: {str(e)}{COLOR_RESET}\n")
            
            finally:
                # Unlock the GPU
                render_lock_manager.unlock_host(local_host, job_id)
                # Mark task as done in queue
                render_queue.task_done()
            

                
        except Exception as e:
            print(f"{COLOR_RED}❌ Queue worker error: {str(e)}{COLOR_RESET}")
            import traceback
            traceback.print_exc()

# Start the queue worker thread when the application starts
queue_worker_thread = Thread(target=render_queue_worker, daemon=True)
queue_worker_thread.start()

# --- GRACEFUL SHUTDOWN HANDLERS ---
# We use FastAPI's shutdown event instead of manual signal handling
# to avoid conflicts with Uvicorn's signal handling.



print(f"{COLOR_GREEN}✅ Graceful shutdown handlers registered via FastAPI{COLOR_RESET}")
print(f"   Press Ctrl+C to gracefully shutdown the server\n")

# --- DATABASE INITIALIZATION ---
# Automatically create tables if they don't exist in render_4k_blender database
try:
    print(f"📊 Initializing database: render_4k_blender")
    print(f"   Database URL: {session.DATABASE_URL}")
    models.Base.metadata.create_all(bind=session.engine)
    print(f"✅ Database tables ready (created or already exist)")
except Exception as e:
    print(f"⚠️  Warning: Could not initialize database tables: {e}")
    print(f"   You may need to run 'python init_database.py' manually")
    # Don't fail the application startup if database is not available
    # Some endpoints may still work without database

# --- APP INITIALIZATION ---
app = FastAPI(title="Z_Realty 4K Render Backend")

# --- LOGGING CONFIGURATION ---
class EndpointFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Filter out 200 OK responses for /queue-status to reduce noise
        return record.getMessage().find("GET /queue-status") == -1

@app.on_event("startup")
async def configure_logging():
    # Filter out /queue-status endpoint logs from uvicorn access logger
    logging.getLogger("uvicorn.access").addFilter(EndpointFilter())

@app.on_event("shutdown")
def shutdown_event():
    """
    Handle application shutdown.
    """
    _graceful_shutdown(None, None)

# --- Include Auth Router ---
from app.routers import auth
app.include_router(auth.router, prefix="/auth", tags=["authentication"])

# --- API Key Authentication Dependency ---
# This ensures only authenticated users with valid API keys can access render endpoints
CurrentUser = Annotated[models.User, Depends(auth_service.get_user_from_api_key)]

# --- CONFIGURATION ---
# --- CONFIGURATION ---
# Load paths from .env with fallbacks (though they must exist in .env ideally)
# --- CONFIGURATION ---
# (Removed Paths for Unreal/Blender)

# --- CREATE DIRECTORIES ---
# (Removed Directory Creation for Assets/GLB)


# --- API & TOKENS ---
# --- API & TOKENS ---
SAS_TOKEN = os.getenv("AZURE_SAS_TOKEN", "sv=2024-11-04&ss=bfqt&srt=sco&sp=rwdlacupiytfx&se=2026-11-18T20:34:53Z&st=2025-09-12T12:19:53Z&spr=https,http&sig=KNQs7rhe81AeQfnd%2BS4QMPWWo55VbNICTufFVYe5KhA%3D")
UPLOAD_API_URL = os.getenv("MONITOR_UPLOAD_API_URL", "http://localhost:4456/api/status-update")
VIDEO_UPLOAD_API_URL = os.getenv("MONITOR_VIDEO_UPLOAD_API_URL", "http://localhost:4456/api/status-update")



# --- CORS MIDDLEWARE ---
origins = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://localhost:3002",
    "http://127.0.0.1:8005",
    "http://127.0.0.1:8006",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- STATUS MONITORING API ---
# Read-only endpoints for external monitoring system
from api_status import create_status_router
status_router = create_status_router(active_jobs, render_queue, queue_lock)
app.include_router(status_router)

# --- DATA MODELS (SCHEMA) ---
class Vector3(BaseModel):
    x: float
    y: float
    z: float

class ColorRGB(BaseModel):
    r: float
    g: float
    b: float

class DirectionalLight(BaseModel):
    intensity: float
    position: Vector3
    color: ColorRGB
    target: Optional[Vector3] = None
    cast_shadow: Optional[bool] = True

class AmbientLight(BaseModel):
    intensity: float

class GenerationPayload(BaseModel):
    floor_plan_data: str
    blender_script: str
    fov: float = 45.0
    directional_light: DirectionalLight
    ambient_light: Optional[AmbientLight] = None
    aspect_ratio: str
    render_quality: str
    timestamp: int
    hdri_filename: Optional[str] = "kloppenheim_06_puresky_4k.exr"
    # Camera data fields (optional, will be extracted from JSON)
    threejs_camera: Optional[Dict[str, Any]] = None
    blender_camera: Optional[Dict[str, Any]] = None
    blender_target: Optional[Dict[str, Any]] = None
    enable_status_updates: bool = True  # If True, send status updates to UploadGallerAI endpoint at each step
    
    class Config:
        extra = "allow"  # Allow extra fields that aren't in the model

# --- VIDEO-SPECIFIC DATA MODELS ---
class VideoAnimation(BaseModel):
    duration_seconds: float = 5.0
    fps: int = 30
    camera_position_start: Optional[Vector3] = None
    camera_position_end: Optional[Vector3] = None
    camera_target_start: Optional[Vector3] = None
    camera_target_end: Optional[Vector3] = None
    # Frame-by-frame keyframes array (if provided by frontend)
    # Each keyframe: {"frame": int, "position": {"x": float, "y": float, "z": float}, "target": {"x": float, "y": float, "z": float}}
    keyframes: Optional[List[Dict[str, Any]]] = None

class VideoDirectionalLight(BaseModel):
    intensity: float = 1.0
    position: Optional[Vector3] = None
    color: Optional[ColorRGB] = None
    target: Optional[Vector3] = None
    cast_shadow: Optional[bool] = False
    shadow_map_size: Optional[int] = 512
    shadow_bias: Optional[float] = 0

class VideoGenerationPayload(BaseModel):
    """Payload model for video rendering with camera animation data."""
    video_animation: VideoAnimation
    threejs_camera: Optional[Dict[str, Any]] = None
    coordinate_system: Optional[str] = "right_handed_y_up"
    target_coordinate_system: Optional[str] = "right_handed_z_up"
    ambient_light: Optional[AmbientLight] = None
    directional_light: Optional[VideoDirectionalLight] = None
    aspect_ratio: str = "16:9"
    render_quality: str = "hd"
    timestamp: int = 0
    floor_plan_data: Optional[Dict[str, Any]] = None  # Object, not string
    enable_status_updates: bool = True  # If True, send status updates to UploadGallerAI endpoint at each step
    
    class Config:
        extra = "allow"  # Allow extra fields that aren't in the model

# --- PAYLOAD VALIDATION FUNCTIONS ---

def _validate_image_payload(payload: GenerationPayload) -> tuple[bool, str]:
    """
    Validates image generation payload to ensure all required fields are present and valid.
    
    Returns:
        (is_valid, error_message) - True if valid, False with error message if invalid
    """
    try:
        # Check required fields
        if not payload.floor_plan_data:
            return False, "Missing required field: floor_plan_data"
        
        if not payload.blender_script:
            return False, "Missing required field: blender_script"
        
        # Validate floor_plan_data is valid JSON
        try:
            if isinstance(payload.floor_plan_data, str):
                json.loads(payload.floor_plan_data)
        except json.JSONDecodeError:
            return False, "Invalid floor_plan_data: not valid JSON"
        
        # Validate directional_light
        if not payload.directional_light:
            return False, "Missing required field: directional_light"
        
        # Validate render quality
        valid_qualities = ['HD', 'FULL HD', 'FULLHD', 'QUAD HD', 'QUADHD', '2K', '4K', '6K', '8K', '12K', 'FAST_PREVIEW', 'LOW', 'MEDIUM']
        if payload.render_quality.upper() not in valid_qualities:
            return False, f"Invalid render_quality: {payload.render_quality}. Must be one of: {', '.join(valid_qualities)}"
        
        # Validate aspect ratio
        if not payload.aspect_ratio:
            return False, "Missing required field: aspect_ratio"
        
        # Validate camera data (at least one camera format should be present)
        has_camera = (
            payload.threejs_camera is not None or 
            payload.blender_camera is not None
        )
        if not has_camera:
            return False, "Missing camera data: at least one of threejs_camera or blender_camera is required"
        
        return True, ""
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"

def _validate_video_payload(payload: VideoGenerationPayload) -> tuple[bool, str]:
    """
    Validates video generation payload to ensure all required fields are present and valid.
    
    Returns:
        (is_valid, error_message) - True if valid, False with error message if invalid
    """
    try:
        # Check video_animation is present
        if not payload.video_animation:
            return False, "Missing required field: video_animation"
        
        # Validate duration and fps
        if payload.video_animation.duration_seconds <= 0:
            return False, f"Invalid duration_seconds: {payload.video_animation.duration_seconds}. Must be greater than 0"
        
        if payload.video_animation.fps <= 0:
            return False, f"Invalid fps: {payload.video_animation.fps}. Must be greater than 0"
        
        # Validate duration is reasonable (max 60 seconds)
        if payload.video_animation.duration_seconds > 60:
            return False, f"Invalid duration_seconds: {payload.video_animation.duration_seconds}. Maximum allowed is 60 seconds"
        
        # Validate fps is reasonable (max 60 fps)
        if payload.video_animation.fps > 60:
            return False, f"Invalid fps: {payload.video_animation.fps}. Maximum allowed is 60 fps"
        
        # Check for camera animation data (keyframes or start/end positions)
        has_keyframes = payload.video_animation.keyframes and len(payload.video_animation.keyframes) > 0
        has_start_end = (
            payload.video_animation.camera_position_start is not None and
            payload.video_animation.camera_position_end is not None
        )
        
        if not has_keyframes and not has_start_end:
            return False, "Missing camera animation data: either keyframes or camera_position_start/end is required"
        
        # Validate render quality
        valid_qualities = ['HD', 'FULL HD', 'FULLHD', 'QUAD HD', 'QUADHD', '2K', '4K', '6K', '8K', '12K', 'FAST_PREVIEW', 'LOW', 'MEDIUM']
        if payload.render_quality.upper() not in valid_qualities:
            return False, f"Invalid render_quality: {payload.render_quality}. Must be one of: {', '.join(valid_qualities)}"
        
        # Validate aspect ratio
        if not payload.aspect_ratio:
            return False, "Missing required field: aspect_ratio"
        
        return True, ""
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"

# --- ASSET HANDLING & URL LOCALIZATION ---

# --- REMOVED BLENDER/UNREAL/ASSET/VIDEO LOGIC ---
# The functions _load_asset_url_map, _download_asset_with_fallback, _build_base_glb, _run_unreal_render, etc.
# have been removed as per the requirement to strictly be a queue allocation and monitoring system.

def _send_status_update(
    project_id: int, 
    gallery_id: int, 
    user_id: int, 
    job_id: str,
    status: str,
    step: str,
    progress: int,
    message: str,
    render_type: str = "IMAGE",
    file_path: Optional[str] = None,
    blob_url: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    logger: Optional[RenderLogger] = None,
    api_endpoint: Optional[str] = None
) -> bool:
    """
    Sends status update to UploadGallerAI endpoint in a NON-BLOCKING background thread.
    
    Status Codes (NEW):
    - 1 = InProgress (for all steps before the last step)
    - 2 = Completed (for the last/final step)
    - 3 = Rejected (for exceptional handling/validation failures)
    - 4 = Error (for errors/exceptions)
    
    Returns:
        True immediately (queued successfully)
    """
    
    # 1. Update active_jobs dictionary details IMMEDIATELY (synchronous)
    # This ensures the local monitoring dashboard is instant
    with queue_lock:
        if job_id in active_jobs:
            active_jobs[job_id]['status'] = status
            active_jobs[job_id]['progress'] = progress
            active_jobs[job_id]['current_step'] = step
            active_jobs[job_id]['message'] = message
    


    # 3. Define the network work to be done in background
    def _network_worker():
        try:
            # Map string status to numeric status code
            status_code_map = {
                "processing": 1, "in_progress": 1, "queued": 1,
                "completed": 2, "success": 2,
                "rejected": 3,
                "failed": 4, "error": 4
            }
            status_code = status_code_map.get(status.lower(), 1)
            
            status_names = {1: "InProgress", 2: "Completed", 3: "Rejected", 4: "Error"}
            status_name = status_names.get(status_code, f"Unknown({status_code})")
            
            # Prepare payload
            status_payload_form = {
                "UserId": str(user_id),
                "ProjectId": str(project_id),
                "Id": str(gallery_id),
                "RenderType": render_type.upper(),
                "StatusMessage": message,
                "Status": status_code,
                "JobId": job_id,
                "StatusText": status,
                "Step": step,
                "Progress": str(progress),
                "Timestamp": datetime.now().isoformat()
            }
            
            if blob_url:
                url_field_name = "VideoUrl" if render_type == "VIDEO" else "ImageUrl"
                status_payload_form[url_field_name] = blob_url
            
            if details:
                status_payload_form["Details"] = json.dumps(details)
                
            # Determine endpoint
            upload_url = api_endpoint if api_endpoint else (VIDEO_UPLOAD_API_URL if render_type == "VIDEO" else UPLOAD_API_URL)
            
            print(f"\n{COLOR_BLUE}📡 [Background] Sending Status: {status_name} ({progress}%) - {message}{COLOR_RESET}")
            
            request_start_time = time.monotonic()
            
            # Send request
            files = {'UploadImage': (None, '')}
            response = requests.post(upload_url, data=status_payload_form, files=files, verify=False, timeout=60)
            
            request_duration = time.monotonic() - request_start_time
            
            if logger:
                logger.add_status_update(step, f"{status_name}({status_code})", request_duration, response.status_code)

            if response.status_code in [200, 201, 202]:
                print(f"{COLOR_GREEN}   ✓ Status sent successfully ({request_duration:.2f}s){COLOR_RESET}")
            else:
                print(f"{COLOR_YELLOW}   ⚠️ Status API returned {response.status_code}: {response.text[:100]} ({request_duration:.2f}s){COLOR_RESET}")
                
        except Exception as e:
            print(f"{COLOR_YELLOW}   ⚠️ Background status update failed: {e}{COLOR_RESET}")

    # 4. Start background thread
    try:
        t = Thread(target=_network_worker, daemon=True)
        t.start()
        return True
    except Exception as e:
        print(f"Error starting status thread: {e}")
        return False

# --- BACKGROUND RENDER TASKS (SIMULATED) ---

def _background_render_task(project_id: int, gallery_id: int, payload: GenerationPayload, job_id: str, user_id: int = 0):
    """
    Simulates the image render pipeline steps to update the dashboard.
    Does NOT run actual heavy rendering.
    """
    logger = RenderLogger(job_id)
    logger.start_process()
    logger.set_render_type("IMAGE")
    logger.set_user_details(project_id, gallery_id, user_id)
    
    enable_status_updates = getattr(payload, 'enable_status_updates', False)
    current_progress = 0
    
    try:
        print(f"\n{'='*80}\n🚀 BACKGROUND RENDER TASK STARTED (SIMULATED)\n{'='*80}\nJob ID: {job_id}\n")
        
        # Step 0: Validation
        # (Assuming payload is valid as it passed API model validation)
        
        # Step 1: Asset Processing (17%)
        current_progress = 17
        step_name = "asset_processing"
        msg = "Loading Assets: Gathering your digital treasures..."
        print(f"   Step: {msg} ({current_progress}%)")
        if enable_status_updates:
            _send_status_update(project_id, gallery_id, user_id, job_id, "processing", step_name, current_progress, msg, "IMAGE", logger=logger)
        time.sleep(2) # Simulate work

        # Step 2: GLB Creation (34%)
        current_progress = 34
        step_name = "generating_glb"
        msg = "Building Scene: Sculpting your 3D imagination..."
        print(f"   Step: {msg} ({current_progress}%)")
        if enable_status_updates:
            _send_status_update(project_id, gallery_id, user_id, job_id, "processing", step_name, current_progress, msg, "IMAGE", logger=logger)
        time.sleep(2)

        # Step 3: Camera Setup (50%)
        current_progress = 50
        step_name = "applying_camera"
        msg = "Calibrating View: Aligning the perfect perspective..."
        print(f"   Step: {msg} ({current_progress}%)")
        if enable_status_updates:
            _send_status_update(project_id, gallery_id, user_id, job_id, "processing", step_name, current_progress, msg, "IMAGE", logger=logger)
        time.sleep(2)

        # Step 4: Rendering (84% - start)
        current_progress = 84
        step_name = "rendering"
        msg = "Rendering: Breathing life into your creation..."
        print(f"   Step: {msg} ({current_progress}%)")
        if enable_status_updates:
            _send_status_update(project_id, gallery_id, user_id, job_id, "processing", step_name, current_progress, msg, "IMAGE", logger=logger)
        
        # Simulate rendering time (e.g. 5 seconds)
        time.sleep(5)
        
        # Step 5: Upload (100%)
        # Here we would normally upload the result. 
        # For simulation, we can skip or upload a placeholder if we had one.
        # We will just mark as completed.
        
        current_progress = 100
        step_name = "completed"
        msg = "Render completed successfully!"
        blob_url = "https://via.placeholder.com/3840x2160.png?text=Simulated+Render"
        
        print(f"   Step: {msg} ({current_progress}%)")
        if enable_status_updates:
            _send_status_update(project_id, gallery_id, user_id, job_id, "completed", step_name, current_progress, msg, "IMAGE", blob_url=blob_url, logger=logger)
            
        logger.end_process(success=True)

    except Exception as e:
        error_msg = f"Simulated task failed: {str(e)}"
        print(f"{COLOR_RED}❌ ERROR: {error_msg}{COLOR_RESET}")
        if enable_status_updates:
            # CRITICAL FIX: Send current_progress instead of 0
            _send_status_update(project_id, gallery_id, user_id, job_id, "error", "error", current_progress, error_msg, "IMAGE", logger=logger)
        logger.end_process(success=False, error=error_msg)
        raise e


def _background_video_render_task(project_id: int, gallery_id: int, payload: VideoGenerationPayload, job_id: str, user_id: int = 0):
    """
    Simulates the video render pipeline steps to update the dashboard.
    """
    logger = RenderLogger(job_id)
    logger.start_process()
    logger.set_render_type("VIDEO")
    logger.set_user_details(project_id, gallery_id, user_id)
    
    enable_status_updates = getattr(payload, 'enable_status_updates', False)
    current_progress = 0
    
    try:
        print(f"\n{'='*80}\n🎬 BACKGROUND VIDEO RENDER TASK STARTED (SIMULATED)\n{'='*80}\nJob ID: {job_id}\n")
        
        # Step 1: Asset Processing (25%)
        current_progress = 25
        step_name = "asset_processing"
        msg = "Loading Assets: Gathering your digital treasures..."
        print(f"   Step: {msg} ({current_progress}%)")
        if enable_status_updates:
            _send_status_update(project_id, gallery_id, user_id, job_id, "processing", step_name, current_progress, msg, "VIDEO", logger=logger)
        time.sleep(2)

        # Step 2: GLB Generation (50%)
        current_progress = 50
        step_name = "generating_glb"
        msg = "Building Scene: Sculpting the flow of your story..."
        print(f"   Step: {msg} ({current_progress}%)")
        if enable_status_updates:
            _send_status_update(project_id, gallery_id, user_id, job_id, "processing", step_name, current_progress, msg, "VIDEO", logger=logger)
        time.sleep(2)

        # Step 3: Rendering (75% - start)
        current_progress = 75
        step_name = "rendering"
        msg = "Rendering: Capturing the rhythm of your vision..."
        print(f"   Step: {msg} ({current_progress}%)")
        if enable_status_updates:
            _send_status_update(project_id, gallery_id, user_id, job_id, "processing", step_name, current_progress, msg, "VIDEO", logger=logger)
        
        # Simulate video rendering
        duration = payload.video_animation.duration_seconds
        time.sleep(duration) # Sleep for duration of video
        
        # Step 4: Completion (100%)
        current_progress = 100
        step_name = "completed"
        msg = "Video render completed successfully!"
        blob_url = "https://via.placeholder.com/1920x1080.mp4?text=Simulated+Video"
        
        print(f"   Step: {msg} ({current_progress}%)")
        if enable_status_updates:
            _send_status_update(project_id, gallery_id, user_id, job_id, "completed", step_name, current_progress, msg, "VIDEO", blob_url=blob_url, logger=logger)
            
        logger.end_process(success=True)

    except Exception as e:
        error_msg = f"Simulated video task failed: {str(e)}"
        print(f"{COLOR_RED}❌ ERROR: {error_msg}{COLOR_RESET}")
        if enable_status_updates:
            # CRITICAL FIX: Send current_progress instead of 0
            _send_status_update(project_id, gallery_id, user_id, job_id, "error", "error", current_progress, error_msg, "VIDEO", logger=logger)
        logger.end_process(success=False, error=error_msg)
        raise e


@app.get("/")
def root():
    return {"message": "Z_Realty 4K Render Backend is running"}

@app.get("/engine-status")
def get_engine_status():
    """
    Returns the current status of the engine for the external Monitor.
    """
    with queue_lock:
        # A job is actually "busy" if it's 'queued' or 'processing'
        # jobs in 'completed' or 'failed' status are finished but still in the dict
        # until the next job starts or we clear them.
        active_list = [j for j in active_jobs.values() if j.get('status') in ['queued', 'processing']]
        is_busy = len(active_list) > 0
        
        current_job = None
        if active_jobs:
            # Return the last job in the dict (the most recent one)
            job_id = list(active_jobs.keys())[-1]
            current_job = active_jobs[job_id]
            
    return {
        "is_busy": is_busy,
        "queue_size": render_queue.qsize(),
        "active_job": current_job
    }


def _normalize_active_job(job_id: Optional[str], job_info: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not job_info:
        return None

    normalized = dict(job_info)
    if job_id:
        normalized.setdefault("id", job_id)
        normalized.setdefault("job_id", job_id)
    normalized.setdefault("step", normalized.get("current_step", normalized.get("message", "")))
    normalized.setdefault("progress", normalized.get("progress", 0))
    normalized.setdefault("message", normalized.get("message", ""))
    normalized.setdefault("started_at", normalized.get("started_at") or normalized.get("queued_at"))
    normalized.setdefault("type", normalized.get("type", "image"))
    return normalized


def _build_engine_status_payload() -> Dict[str, Any]:
    with queue_lock:
        active_list = [(job_id, job) for job_id, job in active_jobs.items() if job.get("status") in ["queued", "processing"]]
        is_busy = len(active_list) > 0
        current_job = _normalize_active_job(*list(active_jobs.items())[-1]) if active_jobs else None

    return {
        "is_busy": is_busy,
        "queue_size": render_queue.qsize(),
        "active_job": current_job,
    }
def _build_ai_compat_health_payload() -> Dict[str, Any]:
    """
    Compatibility payload for callers that probe the 4K backend through
    /health or /ai-render/health.
    """
    with queue_lock:
        jobs_snapshot = list(active_jobs.values())
        current_job = dict(list(active_jobs.items())[-1][1]) if active_jobs else None

        queued_count = sum(1 for job in jobs_snapshot if job.get("status") == "queued")
        processing_count = sum(1 for job in jobs_snapshot if job.get("status") == "processing")
        completed_count = sum(1 for job in jobs_snapshot if job.get("status") == "completed")
        failed_count = sum(1 for job in jobs_snapshot if job.get("status") == "failed")

    return {
        "status": "ok",
        "service": "4k render backend",
        "engine_online": True,
        "engine_url": "embedded://4k-render-backend",
        "engine_last_check": datetime.now().isoformat(),
        "is_paused": False,
        "is_busy": (queued_count + processing_count) > 0,
        "queue_size": render_queue.qsize(),
        "active_jobs_count": len(jobs_snapshot),
        "total_jobs": len(jobs_snapshot),
        "queued": queued_count,
        "processing": processing_count,
        "completed": completed_count,
        "failed": failed_count,
        "current_job": current_job,
    }


@app.get("/health")
@app.get("/ai-render")
@app.get("/ai-render/")
@app.get("/ai-render/health")
@app.get("/ai-render/engine-status")
def ai_compat_health():
    return _build_ai_compat_health_payload()


@app.get("/ai-render/queue-status")
@app.get("/ai-render/queue-status-public")
def ai_compat_queue_status():
    with queue_lock:
        jobs = [{"job_id": job_id, **dict(job_info)} for job_id, job_info in active_jobs.items()]

    return {
        "queue_size": sum(1 for job in jobs if job.get("status") in ("queued", "processing")),
        "active_jobs_count": len(jobs),
        "jobs": jobs,
        "is_paused": False,
    }


@app.get("/ai-render/job-status/{job_id}")
def ai_compat_job_status(job_id: str):
    with queue_lock:
        job_info = active_jobs.get(job_id)
        if not job_info:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        response = dict(job_info)

    response["job_id"] = job_id
    response["current_queue_size"] = render_queue.qsize()
    return JSONResponse(status_code=200, content=response)


@app.post("/api/cancel-job/{job_id}")
async def cancel_job(job_id: str):
    """
    Cancel a specific job by marking it as failed.
    
    **No Authentication Required:** This endpoint is for internal dashboard use only.
    
    Args:
        job_id: The UUID of the job to cancel
    
    Returns:
        Success message with job details
    """
    with queue_lock:
        if job_id not in active_jobs:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        
        job = active_jobs[job_id]
        
        # Only allow cancelling queued or processing jobs
        if job["status"] not in ["queued", "processing"]:
            raise HTTPException(
                status_code=400, 
                detail=f"Cannot cancel job with status '{job['status']}'. Only queued or processing jobs can be cancelled."
            )
        
        # Mark job as failed
        job["status"] = "failed"
        job["failed_at"] = datetime.now().isoformat()
        job["error"] = "Cancelled by user"
        job["message"] = "Job Cancelled: The creation process has been gently set aside."
        job["progress"] = 0
        
        print(f"\n{'='*80}\n❌ JOB CANCELLED BY USER\n{'='*80}\nJob ID: {job_id}\nType: {job.get('type', 'unknown')}\nProject: {job.get('project_id', 'unknown')}\n{'='*80}\n")
    

    
    return JSONResponse(
        status_code=200,
        content={
            "status": "success",
            "message": f"Job {job_id} cancelled successfully",
            "job_id": job_id
        }
    )



# (Removed generate-glb-with-camera endpoint as it relied on Blender)


@app.post("/generate-4k-render/")
async def generate_4k_render_async(
    current_user: CurrentUser,
    project_id: int = Query(..., alias="ProjectId", description="The master Project ID for the render."),
    id: int = Query(..., alias="Id", description="The specific gallery item ID for this render."),
    user_id: int = Query(0, alias="UserId", description="The user ID for this render."),
    job_id_param: Optional[str] = Query(None, alias="JobId", description="Optional manual job ID."),
    payload: GenerationPayload = Body(...)
):
    """
    Accepts a render job, adds it to the queue, and immediately returns a confirmation.
    Jobs are processed ONE AT A TIME to prevent Unreal Engine conflicts.
    
    **Authentication Required:** This endpoint requires a valid API key in the X-API-Key header.
    """
    job_id = job_id_param if job_id_param else str(uuid.uuid4())
    print(f"\n{'='*80}\n🎬 NEW RENDER REQUEST RECEIVED\n{'='*80}")
    print(f"Job ID: {job_id}\nAuthenticated User: {current_user.email}\nProject ID: {project_id}\nGallery ID: {id}\nUser ID: {user_id}\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\nQuality: {payload.render_quality}\n{'='*80}")
    
    # Add job to queue
    job_data = {
        'job_id': job_id,
        'type': 'image',
        'project_id': project_id,
        'gallery_id': id,
        'user_id': user_id,
        'payload': payload
    }
    
    # Track job status
    with queue_lock:
        queue_position = render_queue.qsize() + 1  # Position in queue (1-indexed)
        active_jobs[job_id] = {
            'status': 'queued',
            'position': queue_position,
            'queued_at': datetime.now().isoformat(),
            'type': 'image',
            'project_id': project_id,
            'gallery_id': id
        }
    
    render_queue.put(job_data)
    
    # Broadcast queue update to monitoring dashboard

    
    print(f"\n{COLOR_GREEN}✅ Job added to queue (Position: {queue_position}){COLOR_RESET}")
    print(f"📊 Current queue size: {render_queue.qsize()}")
    print(f"💡 Jobs are processed ONE AT A TIME to prevent system overload\n")
    
    return JSONResponse(
        status_code=202,
        content = {
            "status": "queued",
            "message": "Job Queued: Your vision has been successfully entrusted to us. The magic begins now.",
            "job_id": job_id,
            "queue_position": queue_position,
            "queue_size": render_queue.qsize(),
            "project_id": project_id,
            "UserId": user_id,
            "RenderId": 0,
            "RenderType": "IMAGE",
    }
    )

@app.post("/generate-4k-video/")
async def generate_4k_video_async(
    current_user: CurrentUser,
    project_id: int = Query(..., alias="ProjectId", description="The master Project ID for the video render."),
    id: int = Query(..., alias="Id", description="The specific gallery item ID for this video render."),
    user_id: int = Query(0, alias="UserId", description="The user ID for this video render."),
    job_id_param: Optional[str] = Query(None, alias="JobId", description="Optional manual job ID."),
    payload: VideoGenerationPayload = Body(...)
):
    """
    Accepts a video render job with camera animation, adds it to the queue, and immediately returns a confirmation.
    Jobs are processed ONE AT A TIME to prevent Unreal Engine conflicts.
    """

    job_id = job_id_param if job_id_param else str(uuid.uuid4())
    video_animation = payload.video_animation
    duration_seconds = video_animation.duration_seconds
    fps = video_animation.fps
    
    print(f"\n{'='*80}\n🎬 NEW VIDEO RENDER REQUEST RECEIVED\n{'='*80}")
    print(f"Job ID: {job_id}\nAuthenticated User: {current_user.email}\nProject ID: {project_id}\nGallery ID: {id}\nUser ID: {user_id}\nDuration: {duration_seconds}s @ {fps}fps\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*80}")
    
    # Add job to queue
    job_data = {
        'job_id': job_id,
        'type': 'video',
        'project_id': project_id,
        'gallery_id': id,
        'user_id': user_id,
        'payload': payload
    }
    
    # Track job status
    with queue_lock:
        queue_position = render_queue.qsize() + 1  # Position in queue (1-indexed)
        active_jobs[job_id] = {
            'status': 'queued',
            'position': queue_position,
            'queued_at': datetime.now().isoformat(),
            'type': 'video',
            'project_id': project_id,
            'gallery_id': id,
            'duration': duration_seconds,
            'fps': fps
        }
    
    render_queue.put(job_data)
    
    # Broadcast queue update to monitoring dashboard

    
    print(f"\n{COLOR_GREEN}✅ Video job added to queue (Position: {queue_position}){COLOR_RESET}")
    print(f"📊 Current queue size: {render_queue.qsize()}")
    print(f"💡 Jobs are processed ONE AT A TIME to prevent system overload\n")
    
    return JSONResponse(
        status_code=202,
        content={
            "status": "queued",
            "message": "Job Queued: Your cinematic story has been accepted. Preparing the stage.",
            "job_id": job_id,
            "queue_position": queue_position,
            "queue_size": render_queue.qsize(),
            "project_id": project_id,
            "UserId": user_id,
            "RenderId": 0,
            "RenderType": "VIDEO",
            "duration_seconds": duration_seconds,
            "fps": fps
        }
    )
@app.get("/logs/{job_id}")
async def get_job_log(job_id: str):
    """
    Returns the JSON render log for a specific job ID.
    Used by the monitoring system to collect artifacts.
    """
    log_path = os.path.join("logs", f"{job_id}_render.json")
    if not os.path.exists(log_path):
        raise HTTPException(status_code=404, detail=f"Log file for job {job_id} not found")
    
    return FileResponse(log_path, media_type="application/json", filename=f"{job_id}_render.json")
