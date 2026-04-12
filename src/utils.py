"""Shared utilities for rfdiffusion2_mcp.

- Absolute-path and PDB validation (schema-layer rejections)
- JSON-backed JobStore with fcntl locking
- Unified error/success response formatting
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Path wiring
# ---------------------------------------------------------------------------

CACHE_ROOT = Path(
    os.environ.get("RFDIFFUSION2_MCP_CACHE", str(Path.home() / ".cache" / "rfdiffusion2_mcp"))
)
JOBS_DIR = CACHE_ROOT / "jobs"
LOGS_DIR = CACHE_ROOT / "logs"


def ensure_cache_dirs() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def setup_paths() -> Dict[str, Path]:
    """Put src/ on sys.path so local modules are importable."""
    src_dir = Path(__file__).parent.resolve()
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return {"src_dir": src_dir, "cache_root": CACHE_ROOT}


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------

def make_error(error_code: str, message: str, **extra: Any) -> Dict[str, Any]:
    response = {"status": "error", "error_code": error_code, "message": message}
    response.update(extra)
    return response


def make_success(**data: Any) -> Dict[str, Any]:
    return {"status": "ok", **data}


# ---------------------------------------------------------------------------
# Schema-layer validation
# ---------------------------------------------------------------------------

_RUN_NAME_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,64}$")


class SchemaError(Exception):
    """Raised on schema-layer rejections."""

    def __init__(self, error_code: str, message: str, **extra: Any):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.extra = extra

    def as_response(self) -> Dict[str, Any]:
        return make_error(self.error_code, self.message, **self.extra)


def require_absolute_path(path_str: str, field: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        raise SchemaError(
            "REL_PATH",
            f"{field} must be absolute, got: {path_str}. "
            f"Use str(pathlib.Path(x).resolve()).",
            field=field,
        )
    return p


def require_existing_file(path: Path, field: str, suffixes: Optional[set] = None) -> Path:
    if not path.exists():
        raise SchemaError("FILE_NOT_FOUND", f"{field} does not exist: {path}", field=field)
    if not path.is_file():
        raise SchemaError("FILE_NOT_FOUND", f"{field} is not a file: {path}", field=field)
    if suffixes is not None and path.suffix.lower() not in suffixes:
        raise SchemaError(
            "INVALID_FILE",
            f"{field} has unsupported suffix {path.suffix!r}; "
            f"expected one of {sorted(suffixes)}",
            field=field,
        )
    return path


def require_existing_pdb_file(path_str: str, field: str) -> Path:
    """Validate an absolute path to a .pdb or .cif file."""
    p = require_absolute_path(path_str, field)
    return require_existing_file(p, field, suffixes={".pdb", ".cif"})


def validate_run_name(name: str) -> str:
    if not _RUN_NAME_RE.match(name):
        raise SchemaError(
            "INVALID_RUN_NAME",
            f"run_name must match ^[a-zA-Z0-9_\\-]{{1,64}}$, got: {name!r}",
        )
    return name


def validate_int_range(
    value: int,
    field: str,
    lo: int,
    hi: int,
    warn_above: Optional[int] = None,
) -> List[str]:
    warnings: List[str] = []
    if not isinstance(value, int) or isinstance(value, bool):
        raise SchemaError("INVALID_PARAM", f"{field} must be int, got {type(value).__name__}")
    if value < lo or value > hi:
        raise SchemaError("INVALID_PARAM", f"{field}={value} out of range [{lo}, {hi}]")
    if warn_above is not None and value > warn_above:
        warnings.append(f"{field}={value} is above recommended max {warn_above}")
    return warnings


def validate_float_range(
    value: float,
    field: str,
    lo: float,
    hi: float,
) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SchemaError("INVALID_PARAM", f"{field} must be numeric, got {type(value).__name__}")
    if value < lo or value > hi:
        raise SchemaError("INVALID_PARAM", f"{field}={value} out of range [{lo}, {hi}]")


# ---------------------------------------------------------------------------
# Job identity
# ---------------------------------------------------------------------------

def generate_job_id() -> str:
    ts = datetime.now().strftime("%y%m%d_%H%M")
    suffix = secrets.token_hex(2)
    return f"rfdiffusion2_{ts}_{suffix}"


def job_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.json"


def log_path(job_id: str) -> Path:
    return LOGS_DIR / f"{job_id}.log"


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Job store (fcntl-locked JSON per job)
# ---------------------------------------------------------------------------

class JobStore:
    """Per-job JSON file with advisory file locks.

    Mirrors the pattern from chai1_mcp / src/mcp/status_cache.py.
    """

    def __init__(self):
        ensure_cache_dirs()

    def create(self, job_id: str, data: Dict[str, Any]) -> Path:
        p = job_path(job_id)
        if p.exists():
            raise RuntimeError(f"Job file already exists: {p}")
        with open(p, "w") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                json.dump(data, f, indent=2)
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return p

    def load(self, job_id: str) -> Optional[Dict[str, Any]]:
        p = job_path(job_id)
        if not p.exists():
            return None
        with open(p, "r") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_SH)
            try:
                return json.load(f)
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def update(self, job_id: str, **fields: Any) -> Dict[str, Any]:
        p = job_path(job_id)
        if not p.exists():
            raise FileNotFoundError(f"Job {job_id} not found")
        with open(p, "r+") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                data = json.load(f)
                data.update(fields)
                data["updated_at"] = utcnow_iso()
                f.seek(0)
                f.truncate()
                json.dump(data, f, indent=2)
                return data
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def list_all(
        self, status: Optional[str] = None, limit: int = 20
    ) -> List[Dict[str, Any]]:
        if not JOBS_DIR.exists():
            return []
        entries: List[Dict[str, Any]] = []
        for p in JOBS_DIR.glob("rfdiffusion2_*.json"):
            try:
                with open(p, "r") as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                    try:
                        data = json.load(f)
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except (json.JSONDecodeError, OSError):
                continue
            if status and data.get("status") != status:
                continue
            entries.append(data)
        entries.sort(key=lambda d: d.get("created_at", ""), reverse=True)
        return entries[:limit]


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_outputs_to_disk(run_dir: Path, outputs: List[Any]) -> None:
    """Write list[(rel_path, bytes)] returned by rfdiffusion2 Modal functions."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for item in outputs:
        if not (isinstance(item, (list, tuple)) and len(item) == 2):
            continue
        rel_path, data = item
        dest = run_dir / Path(str(rel_path)).name  # flatten to single dir
        if isinstance(data, (bytes, bytearray)):
            dest.write_bytes(bytes(data))
        else:
            dest.write_text(str(data))


def summarize_files(run_dir: Path) -> List[Dict[str, Any]]:
    files: List[Dict[str, Any]] = []
    if not run_dir.exists():
        return files
    for p in sorted(run_dir.glob("**/*")):
        if p.is_file():
            try:
                size_kb = round(p.stat().st_size / 1024, 1)
            except OSError:
                size_kb = None
            files.append({
                "path": str(p.resolve()),
                "rel_path": str(p.relative_to(run_dir)),
                "size_kb": size_kb,
            })
    return files


# ---------------------------------------------------------------------------
# Modal error mapping
# ---------------------------------------------------------------------------

def classify_modal_exception(exc: BaseException, log_tail: str = "") -> Dict[str, Any]:
    """Map a Modal-side exception to an error response dict."""
    name = type(exc).__name__
    msg = str(exc)
    blob = f"{name}: {msg}\n{log_tail}".lower()

    if "out of memory" in blob or "oom" in blob:
        return make_error(
            "OOM",
            "RFdiffusion2 ran out of GPU memory.",
            suggestion="Reduce num_designs, or redeploy with GPU=A100/H100.",
            exception_type=name,
        )
    if "modulenotfounderror" in blob or "no module named" in blob:
        return make_error(
            "IMAGE_BUILD_INCOMPLETE",
            "RFdiffusion2 Modal image appears incomplete (missing module).",
            suggestion="Retry once; the image may be rebuilding.",
            exception_type=name,
        )
    if "authentication" in blob or "unauthorized" in blob or "auth" in name.lower():
        return make_error(
            "MODAL_AUTH",
            f"Modal authentication failed: {msg}",
            suggestion="Run 'modal token new' to refresh credentials.",
            exception_type=name,
        )
    if "deadline exceeded" in blob or "streamterminatederror" in blob:
        return make_error(
            "MODAL_STREAM_TERMINATED",
            f"Modal stream terminated unexpectedly: {msg}",
            exception_type=name,
        )
    return make_error("RFDIFFUSION2_RUNTIME_ERROR", f"{name}: {msg}", exception_type=name)
