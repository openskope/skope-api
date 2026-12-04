from abc import ABC, abstractmethod
import json
import os
import time
import math
import fcntl
import re
from pathlib import Path
from typing import Callable, TypeVar

import anyio
import redis.asyncio as redis_lib
from fastapi import Request
from redis.exceptions import WatchError

T = TypeVar("T")

_JOBS_DIR = "/tmp/skope_jobs"
_JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def valid_job_id(job_id: str) -> bool:
    return _JOB_ID.fullmatch(job_id) is not None


def _require_job_id(job_id: str) -> None:
    if not valid_job_id(job_id):
        raise ValueError("Invalid job identifier.")


def _snapshot(state: dict) -> dict[str, str]:
    return {name: json.dumps(value, sort_keys=True) for name, value in state.items()}


class JobStore(ABC):
    @abstractmethod
    async def update_job(self, job_id: str, status_data: dict) -> None: ...

    @abstractmethod
    async def get_job_status(self, job_id: str) -> dict | None: ...

    @abstractmethod
    async def atomic_extraction(
        self, job_id: str, change: Callable[[dict], T], *, read_data: bool = True
    ) -> T:
        """Serialize changes without callback I/O. With read_data=False, data is
        absent unless the callback explicitly sets or clears it."""
        ...

    async def healthcheck(self) -> None:
        return None

    async def close(self) -> None:
        return None


# Utility exposed to the app layer to clear old cache files
def cleanup_stale_jobs(max_age_hours: int = 24):
    if not os.path.exists(_JOBS_DIR):
        return
    now = time.time()
    for filename in os.listdir(_JOBS_DIR):
        filepath = os.path.join(_JOBS_DIR, filename)
        if os.path.isfile(filepath):
            retention = max_age_hours * (2 if filename.startswith(".meta-") else 1)
            if filename.endswith(".lock") or filename == ".admission.json":
                continue
            if os.stat(filepath).st_mtime < now - (retention * 3600):
                os.remove(filepath)


# File system implementation for simplicity
# Could be replaced with Redis or SQLite
class FileSystemJobStore(JobStore):
    def __init__(self, directory: str = _JOBS_DIR):
        self.directory = directory
        os.makedirs(self.directory, exist_ok=True)

    async def update_job(self, job_id: str, status_data: dict) -> None:
        _require_job_id(job_id)
        file_path = os.path.join(self.directory, f"{job_id}.json")
        temp_path = f"{file_path}.tmp"

        def _write() -> None:
            with open(temp_path, "w") as f:
                json.dump(status_data, f)
            os.replace(temp_path, file_path)

        await anyio.to_thread.run_sync(_write)

    async def get_job_status(self, job_id: str) -> dict | None:
        _require_job_id(job_id)
        file_path = os.path.join(self.directory, f"{job_id}.json")

        def _read() -> dict | None:
            if not os.path.exists(file_path):
                return None
            with open(file_path, "r") as f:
                return json.load(f)

        return await anyio.to_thread.run_sync(_read)

    async def atomic_extraction(
        self, job_id: str, change: Callable[[dict], T], *, read_data: bool = True
    ) -> T:
        _require_job_id(job_id)
        paths = {
            "data": f"{job_id}.json",
            "meta": f".meta-{job_id}.json",
            "active": ".admission.json",
        }

        retry = object()

        def transaction():
            def read(name, default):
                path = os.path.join(self.directory, name)
                if not os.path.exists(path):
                    return default
                with open(path) as handle:
                    return json.load(handle)

            state = {
                key: read(path, {} if key == "active" else None)
                for key, path in paths.items()
                if read_data or key != "data"
            }
            before = _snapshot(state)
            result = change(state)
            after = _snapshot(state)
            # Write payload before publishing SUCCESS in metadata. These file
            # replacements are serialized, but are not a crash-atomic database.
            for key, name in paths.items():
                if before.get(key) == after.get(key):
                    continue
                path = os.path.join(self.directory, name)
                if state[key] is None:
                    if os.path.exists(path):
                        os.remove(path)
                else:
                    with open(path + ".tmp", "w") as handle:
                        handle.write(after[key])
                    if (
                        key == "meta"
                        and "success_deadline" in state
                        and time.time() >= state["success_deadline"]
                    ):
                        # Still under the lock, before publishing SUCCESS. Drop
                        # the staged result and reconsider timeout vs lease loss.
                        os.remove(path + ".tmp")
                        os.remove(os.path.join(self.directory, paths["data"]))
                        return retry
                    os.replace(path + ".tmp", path)
            return result

        # A blocking flock in a worker thread ignores cancellation. Poll the
        # nonblocking lock asynchronously so the caller's deadline bounds waits.
        with open(os.path.join(self.directory, ".admission.lock"), "a") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await anyio.sleep(0.01)
            try:
                # Once writing starts, wait for it to finish before releasing
                # the lock, including on cancellation.
                while True:
                    result = await anyio.to_thread.run_sync(transaction)
                    if result is not retry:
                        return result
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


_JOB_TTL_SECONDS = 86400  # 24 hours — matches cleanup_stale_jobs default


def read_redis_password(password_file: Path | None) -> str:
    if password_file is None:
        raise ValueError("Redis password secret path is missing")
    password = password_file.read_bytes()
    if re.fullmatch(rb"[0-9a-f]{64}\n", password) is None:
        raise ValueError(
            "Redis password secret must contain 64 lowercase hex digits and a trailing newline"
        )
    return password[:-1].decode("ascii")


class RedisJobStore(JobStore):
    def __init__(self, redis_url: str, *, password_file: Path | None = None):
        self._client = redis_lib.Redis.from_url(
            redis_url,
            password=read_redis_password(password_file) if password_file else None,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )

    async def update_job(self, job_id: str, status_data: dict) -> None:
        _require_job_id(job_id)
        await self._client.set(
            f"job:{job_id}", json.dumps(status_data), ex=_JOB_TTL_SECONDS
        )

    async def get_job_status(self, job_id: str) -> dict | None:
        _require_job_id(job_id)
        raw = await self._client.get(f"job:{job_id}")
        if raw is None:
            return None
        return json.loads(raw)

    async def atomic_extraction(
        self, job_id: str, change: Callable[[dict], T], *, read_data: bool = True
    ) -> T:
        _require_job_id(job_id)
        meta_key = f"submission:{job_id}"
        active_key = "extraction:admission"
        lease_key = f"extraction:lease:{job_id}"
        data_key = f"job:{job_id}"
        keys = [meta_key, active_key, lease_key]
        if read_data:
            keys.append(data_key)
        # WATCH/MULTI makes the idempotency check and capacity reservation one
        # transaction across API workers. No process-local lock is authoritative.
        deadline_elapsed = False
        for _ in range(32):
            async with self._client.pipeline() as pipe:
                try:
                    await pipe.watch(*keys)
                    raw_meta, raw_active, owner, *data = await pipe.mget(keys)
                    state = {
                        "meta": json.loads(raw_meta) if raw_meta else None,
                        "active": json.loads(raw_active) if raw_active else {},
                    }
                    if read_data:
                        state["data"] = json.loads(data[0]) if data[0] else None
                    original_meta = dict(state["meta"]) if state["meta"] else {}
                    # WATCH observes automatic expiry too. A lease that expires
                    # between the callback and EXEC must fence that commit.
                    state["lease_valid"] = bool(
                        state["meta"] and owner == state["meta"]["owner"]
                    )
                    state["deadline_elapsed"] = deadline_elapsed
                    before = _snapshot(state)
                    result = change(state)
                    after = _snapshot(state)
                    if before == after:
                        return result
                    now = time.time()
                    meta = state["meta"] or {}
                    deadline = state.get("success_deadline")
                    if deadline is not None:
                        # WATCH the shorter processing deadline as well as the
                        # ownership lease. Expiry during EXEC preparation retries
                        # the transition, even if the owner is still live.
                        fence = f"{lease_key}:success:{meta['owner']}"
                        await pipe.set(
                            fence, "1", nx=True, pxat=math.floor(deadline * 1000)
                        )
                        await pipe.watch(fence)
                        if await pipe.get(fence) is None:
                            deadline_elapsed = True
                            continue
                    pipe.multi()
                    if deadline is not None:
                        pipe.delete(fence)
                    for name, key, expires in [
                        (
                            "meta",
                            meta_key,
                            meta.get("key_expires_at", now + 2 * _JOB_TTL_SECONDS),
                        ),
                        (
                            "data",
                            data_key,
                            meta.get("expires_at", now + _JOB_TTL_SECONDS),
                        ),
                    ]:
                        if before.get(name) == after.get(name):
                            continue
                        if state[name] is None or expires <= now:
                            pipe.delete(key)
                        else:
                            pipe.set(
                                key,
                                after[name],
                                pxat=math.ceil(expires * 1000),
                            )
                    if before["active"] != after["active"]:
                        pipe.set(active_key, after["active"])
                    if meta.get("status") in {"PENDING", "PROCESSING"}:
                        if (meta.get("owner"), meta.get("lease_expires_at")) != (
                            original_meta.get("owner"),
                            original_meta.get("lease_expires_at"),
                        ):
                            pipe.set(
                                lease_key,
                                meta["owner"],
                                pxat=math.ceil(meta["lease_expires_at"] * 1000),
                            )
                    elif owner is not None:
                        pipe.delete(lease_key)
                    await pipe.execute()
                    return result
                except WatchError:
                    continue
        raise RuntimeError(
            "Job coordination was contended; retry the same idempotency key."
        )

    async def healthcheck(self) -> None:
        await self._client.ping()

    async def close(self) -> None:
        await self._client.aclose()


def create_job_store(
    redis_url: str | None, *, password_file: Path | None = None
) -> JobStore:
    if redis_url:
        return RedisJobStore(redis_url, password_file=password_file)
    return FileSystemJobStore()


def get_job_store(request: Request) -> JobStore:
    return request.app.state.job_store
