import os
import logging
from threading import Lock
from typing import List, Optional
from datetime import datetime

logger = logging.getLogger("AiQueueIntelligence")

class AiQueueIntelligence:
    """
    Tracks rolling average and ETAs for AI render jobs.
    
    default_duration is the assumed per-job time (seconds) when no history exists.
    Set AI_RENDER_DEFAULT_DURATION_SECONDS in .env to match your real render time.
    For ChatGPT image edits this is typically 60-180 seconds, not 30.
    """
    def __init__(self, sample_size: int = 15):
        self.samples: List[float] = []
        self.sample_size = sample_size
        self._lock = Lock()
        # Read from env so it can be tuned without code changes.
        # Default 90 seconds — a reasonable mid-point for ChatGPT image edits.
        self.default_duration: float = float(
            os.getenv("AI_RENDER_DEFAULT_DURATION_SECONDS", "90")
        )

    def record_render_time(self, seconds: float):
        """Records a successful render duration."""
        with self._lock:
            self.samples.append(seconds)
            if len(self.samples) > self.sample_size:
                self.samples.pop(0)
            logger.info(f"Recorded AI render time: {seconds:.1f}s. Rolling avg: {self._avg_unlocked():.1f}s")

    def _avg_unlocked(self) -> float:
        if not self.samples:
            return self.default_duration
        return sum(self.samples) / len(self.samples)

    def get_average_duration(self) -> float:
        """Returns the rolling average processing time in seconds."""
        with self._lock:
            return self._avg_unlocked()

    def estimate_eta_minutes(self, jobs_ahead: int) -> float:
        """
        Calculates ETA in minutes for a job that has `jobs_ahead` jobs in front of it.
        
        jobs_ahead = 0  -> this job starts next  -> ETA = 1 * avg
        jobs_ahead = 1  -> one job ahead          -> ETA = 2 * avg
        jobs_ahead = N  -> N jobs ahead           -> ETA = (N+1) * avg
        """
        avg = self.get_average_duration()
        total_seconds = (max(0, jobs_ahead) + 1) * avg
        return round(total_seconds / 60.0, 1)

# Singleton instance
ai_queue_intelligence = AiQueueIntelligence()