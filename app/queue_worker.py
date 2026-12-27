from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Dict, List, Optional

from app.config import get_settings
from app.database import AuditLog, Claim, SessionLocal
from app.services.pipeline import run_claim_pipeline

logger = logging.getLogger(__name__)


class ClaimJobQueue:
    """Async in-process worker pool with retries, exponential backoff, and progress updates."""

    def __init__(self, concurrency: int = 4):
        self.concurrency = max(1, concurrency)
        self._queue: asyncio.Queue[Dict] = asyncio.Queue()
        self._workers: List[asyncio.Task] = []
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        for i in range(self.concurrency):
            task = asyncio.create_task(self._worker_loop(i), name=f"claim-worker-{i}")
            self._workers.append(task)
        logger.info("Started %d async claim workers", self.concurrency)

    async def stop(self) -> None:
        self._running = False
        for t in self._workers:
            t.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

    async def enqueue(
        self,
        claim_pk: str,
        file_urls: Optional[List[str]] = None,
        local_files: Optional[List[Path]] = None,
    ) -> None:
        await self._queue.put(
            {
                "claim_pk": claim_pk,
                "file_urls": file_urls or [],
                "local_files": local_files or [],
                "attempt": 0,
            }
        )

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()

    async def _worker_loop(self, worker_id: int) -> None:
        settings = get_settings()
        while self._running:
            try:
                job = await self._queue.get()
            except asyncio.CancelledError:
                break

            claim_pk = job["claim_pk"]
            attempt = job["attempt"] + 1
            try:
                await asyncio.to_thread(
                    self._execute_job,
                    claim_pk,
                    attempt,
                    job["file_urls"],
                    job["local_files"],
                )
            except Exception as exc:
                logger.exception("Worker %d failed claim %s (attempt %d): %s", worker_id, claim_pk, attempt, exc)
                if attempt < settings.JOB_MAX_RETRIES:
                    delay = settings.JOB_RETRY_BASE_SECONDS * (2 ** (attempt - 1))
                    self._mark_retry(claim_pk, attempt, str(exc))
                    await asyncio.sleep(delay)
                    job["attempt"] = attempt
                    await self._queue.put(job)
                else:
                    self._mark_failed(claim_pk, attempt, str(exc))
            finally:
                self._queue.task_done()

    def _execute_job(
        self,
        claim_pk: str,
        attempt: int,
        file_urls: List[str],
        local_files: List[Path],
    ) -> None:
        db = SessionLocal()
        try:
            claim = db.query(Claim).filter(Claim.id == claim_pk).first()
            if claim:
                claim.attempts = attempt
                db.commit()
            run_claim_pipeline(db, claim_pk, file_urls=file_urls, local_files=local_files)
        finally:
            db.close()

    def _mark_retry(self, claim_pk: str, attempt: int, err: str) -> None:
        db = SessionLocal()
        try:
            claim = db.query(Claim).filter(Claim.id == claim_pk).first()
            if claim:
                claim.status = "queued"
                claim.current_step = f"retrying_attempt_{attempt + 1}"
                claim.error_message = err[:500]
                claim.attempts = attempt
                db.add(
                    AuditLog(
                        claim_pk=claim_pk,
                        actor="system",
                        action="job_retry_scheduled",
                        details={"attempt": attempt, "error": err[:300]},
                    )
                )
                db.commit()
        finally:
            db.close()

    def _mark_failed(self, claim_pk: str, attempt: int, err: str) -> None:
        db = SessionLocal()
        try:
            claim = db.query(Claim).filter(Claim.id == claim_pk).first()
            if claim:
                claim.status = "failed"
                claim.current_step = "failed"
                claim.error_message = err[:1000]
                claim.attempts = attempt
                db.add(
                    AuditLog(
                        claim_pk=claim_pk,
                        actor="system",
                        action="job_failed",
                        details={"attempts": attempt, "error": err[:500]},
                    )
                )
                db.commit()
        finally:
            db.close()


_job_queue: Optional[ClaimJobQueue] = None


def get_job_queue() -> ClaimJobQueue:
    global _job_queue
    if _job_queue is None:
        _job_queue = ClaimJobQueue(concurrency=get_settings().WORKER_CONCURRENCY)
    return _job_queue
