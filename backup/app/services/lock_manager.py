import logging
from threading import Lock
from typing import Dict, Optional
from urllib.parse import urlparse

logger = logging.getLogger("RenderLockManager")

class RenderLockManager:
    """
    Tracks active renders across physical hosts to prevent GPU crashes.
    Maps hostname/IP -> Job ID.
    """
    def __init__(self):
        self._busy_hosts: Dict[str, str] = {}  # hostname -> job_id
        self._lock = Lock()

    @staticmethod
    def get_hostname(url: str) -> str:
        """Extracts the hostname or IP from a URL."""
        if not url:
            return "localhost"
        try:
            parsed = urlparse(url)
            return parsed.hostname or "localhost"
        except Exception:
            return "localhost"

    def is_host_busy(self, host: str) -> bool:
        """Returns True if the host is already processing a render."""
        with self._lock:
            return host in self._busy_hosts

    def lock_host(self, host: str, job_id: str):
        """Marks a host as busy with a specific job."""
        with self._lock:
            self._busy_hosts[host] = job_id
            logger.info(f"Host {host} LOCKED by job {job_id}")

    def unlock_host(self, host: str, job_id: str):
        """Releases the lock for a host if the job_id matches."""
        with self._lock:
            if self._busy_hosts.get(host) == job_id:
                del self._busy_hosts[host]
                logger.info(f"Host {host} UNLOCKED (job {job_id} finished)")

    def get_busy_job(self, host: str) -> Optional[str]:
        """Returns the ID of the job currently occupying the host."""
        with self._lock:
            return self._busy_hosts.get(host)

    def get_all_busy_hosts(self) -> Dict[str, str]:
        """Returns a snapshot of all busy hosts and their jobs."""
        with self._lock:
            return dict(self._busy_hosts)

# Singleton instance for the entire process
render_lock_manager = RenderLockManager()
