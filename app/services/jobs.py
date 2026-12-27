# app/services/jobs.py
"""One-at-a-time background jobs, kept in memory."""
from __future__ import annotations

import logging
import threading
import uuid
from typing import Any, Callable, Dict, Optional

log = logging.getLogger(__name__)


class JobBusy(RuntimeError):
    pass


class JobRunner:
    KEEP = 5

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: Dict[str, dict] = {}

    def start(self, fn: Callable[[Callable[[str], None]], Any]) -> str:
        with self._lock:
            if any(j["status"] == "running" for j in self._jobs.values()):
                raise JobBusy("C'è già un'operazione in corso: attendi che finisca.")
            for old in list(self._jobs)[: max(0, len(self._jobs) - self.KEEP + 1)]:
                del self._jobs[old]
            job_id = uuid.uuid4().hex
            job = self._jobs[job_id] = {"status": "running", "progress": "", "result": None, "error": None}

        def run():
            try:
                job["result"] = fn(lambda msg: job.update(progress=msg))
                job["status"] = "done"
            except Exception as e:
                log.exception("Extender job failed")
                job["error"] = str(e) or type(e).__name__
                job["status"] = "error"

        threading.Thread(target=run, daemon=True).start()
        return job_id

    def running(self) -> bool:
        return any(j["status"] == "running" for j in self._jobs.values())

    def get(self, job_id: str) -> Optional[dict]:
        return self._jobs.get(job_id)
