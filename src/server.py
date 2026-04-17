"""FastMCP server for RFdiffusion2 protein backbone design on Modal.

Wraps ~/biomodals/modal_rfdiffusion2.py (deployed once via `modal deploy`) and
exposes 7 tools:
  rfdiffusion2_binder_design   — small-molecule binder backbone design (async)
  rfdiffusion2_enzyme_scaffold — enzyme active-site scaffolding (async)
  rfdiffusion2_get_status      — poll Modal FunctionCall state
  rfdiffusion2_get_result      — write outputs to disk, return file list
  rfdiffusion2_cancel          — cancel a running job
  rfdiffusion2_list_jobs       — list recent jobs (newest first)
  rfdiffusion2_list_ligands    — return common ligand codes (local, no Modal)

Requires:
  modal deploy ~/biomodals/modal_rfdiffusion2.py
once before first use, so that
  modal.Function.from_name("rfdiffusion2", "small_molecule_binder")
  modal.Function.from_name("rfdiffusion2", "enzyme_scaffolding")
both resolve.

Note: RFdiffusion2 is a full-atom diffusion model for ligand-binding protein
design, distinct from RFdiffusion v1 (protein-protein binders). It uses its
own model weights (RFD_173.pt / RFD_140.pt).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP

from utils import (
    JobStore,
    SchemaError,
    classify_modal_exception,
    ensure_cache_dirs,
    generate_job_id,
    log_path,
    make_error,
    make_success,
    require_absolute_path,
    require_existing_pdb_file,
    setup_paths,
    summarize_files,
    utcnow_iso,
    validate_float_range,
    validate_int_range,
    validate_run_name,
    write_outputs_to_disk,
)

setup_paths()
ensure_cache_dirs()

mcp = FastMCP("rfdiffusion2_mcp")
store = JobStore()

RFDIFFUSION2_APP = "rfdiffusion2"
BINDER_FN = "small_molecule_binder"
SCAFFOLD_FN = "enzyme_scaffolding"

# Common ligands from modal_rfdiffusion2.py
COMMON_LIGANDS = {
    "PH2": "邻苯二甲酸 (Phthalic acid)",
    "NAD": "烟酰胺腺嘌呤二核苷酸 (NAD)",
    "ATP": "腺苷三磷酸 (ATP)",
    "GTP": "鸟苷三磷酸 (GTP)",
    "FAD": "黄素腺嘌呤二核苷酸 (FAD)",
    "FMN": "黄素单核苷酸 (FMN)",
    "HEM": "血红素 (Heme)",
    "ZN": "锌离子",
    "MG": "镁离子",
    "CA": "钙离子",
    "FE": "铁离子",
    "OXM": "草酰乙酸 (Oxaloacetate)",
    "COA": "辅酶A (CoA)",
    "SAM": "S-腺苷甲硫氨酸 (SAM)",
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _lookup_fn(fn_name: str):
    """Resolve a deployed RFdiffusion2 Modal function. Lazy import."""
    import modal  # noqa: WPS433

    try:
        return modal.Function.from_name(RFDIFFUSION2_APP, fn_name)
    except AttributeError:
        return modal.Function.lookup(RFDIFFUSION2_APP, fn_name)


def _apply_runtime_overrides(fn, gpu: Optional[str], timeout_min: Optional[int]):
    """Apply GPU/timeout overrides via with_options if supported."""
    warnings: List[str] = []
    if gpu is None and timeout_min is None:
        return fn, warnings

    kwargs: Dict[str, Any] = {}
    if gpu is not None:
        kwargs["gpu"] = gpu
    if timeout_min is not None:
        kwargs["timeout"] = timeout_min * 60

    with_options = getattr(fn, "with_options", None)
    if with_options is None:
        warnings.append(
            "This modal version does not support with_options(); "
            f"falling back to deploy-time settings (requested: {kwargs})."
        )
        return fn, warnings

    try:
        return with_options(**kwargs), warnings
    except Exception as e:
        warnings.append(
            f"with_options({kwargs}) failed: {type(e).__name__}: {e}. "
            "Falling back to deploy-time settings."
        )
        return fn, warnings


def _resolve_run_dir(output_dir: str, run_name: Optional[str]) -> Dict[str, Any]:
    out_abs = require_absolute_path(output_dir, "output_dir")
    out_abs.mkdir(parents=True, exist_ok=True)
    if run_name is None:
        from datetime import datetime
        run_name = datetime.now().strftime("%y%m%d%H%M")
    else:
        validate_run_name(run_name)
    run_dir = (out_abs / run_name).resolve()
    return {"output_dir": str(out_abs), "run_name": run_name, "run_dir": str(run_dir)}


def _refresh_modal_state(data: Dict[str, Any]) -> Dict[str, Any]:
    """Poll Modal once for pending/running jobs and update state if done."""
    if data.get("status") not in ("pending", "running"):
        return data

    call_id = data.get("modal_call_id")
    if not call_id:
        return data

    try:
        import modal  # noqa: WPS433

        call = modal.FunctionCall.from_id(call_id)
        try:
            call.get(timeout=0)
        except TimeoutError:
            if data.get("status") == "pending":
                return store.update(data["job_id"], status="running")
            return data
        except Exception as exc:
            err = classify_modal_exception(exc)
            return store.update(
                data["job_id"],
                status="failed",
                error=err,
                finished_at=utcnow_iso(),
            )

        return store.update(
            data["job_id"],
            status="completed",
            finished_at=utcnow_iso(),
        )
    except ImportError:
        return store.update(
            data["job_id"],
            status="failed",
            error=make_error("MODAL_NOT_INSTALLED",
                              "modal python package not available in MCP env"),
            finished_at=utcnow_iso(),
        )


# ---------------------------------------------------------------------------
# Tool: rfdiffusion2_binder_design
# ---------------------------------------------------------------------------

@mcp.tool()
def rfdiffusion2_binder_design(
    pdb_path: str,
    ligand: str,
    output_dir: str,
    run_name: Optional[str] = None,
    num_designs: int = 5,
    min_length: int = 50,
    max_length: int = 150,
    inference_steps: int = 50,
    noise_scale: float = 1.0,
    hotspot_res: str = "auto",
    binding_radius: float = 8.0,
    gpu: Optional[str] = None,
    timeout_min: Optional[int] = None,
) -> dict:
    """Design small-molecule binding proteins with RFdiffusion2 (detached, async).

    Submits a binder design job to Modal and returns immediately with a job_id.
    The PDB must contain the target ligand in its HETATM records.
    All file paths must be absolute.

    Args:
        pdb_path: Absolute path to a .pdb file containing the target ligand.
        ligand: Three-letter ligand code (e.g. "ATP", "NAD", "PH2").
            Call rfdiffusion2_list_ligands() for common codes.
        output_dir: Absolute directory where per-run output folders are written.
        run_name: Sub-folder name under output_dir. Defaults to YYMMDDHHMM
            timestamp. Must match ^[a-zA-Z0-9_\\-]{1,64}$.
        num_designs: Number of binder backbones to generate (1..50, default 5).
        min_length: Minimum binder length in residues (10..300, default 50).
        max_length: Maximum binder length in residues (10..300, default 150).
        inference_steps: Diffusion timesteps (10..200, default 50).
        noise_scale: Noise scale factor (0.0..2.0, default 1.0).
        hotspot_res: Hotspot residue spec or 'auto' for automatic detection.
            Format: comma-separated chain+residue pairs, e.g. "A45,A46,A50-A55".
            Chain letter is required; bare numbers without a chain letter will error.
            Use 'auto' (default) to let RFdiffusion2 select hotspots automatically.
        binding_radius: Radius around ligand to define binding site (Å), default 8.0.
        gpu: One of "A10G" | "A100" | "H100". Defaults to deploy-time setting.
        timeout_min: Modal function timeout in minutes (5..360, default deploy-time).

    Returns:
        On success: {"status": "ok", "job_id", "run_dir", "modal_call_id",
            "modal_fn", "log_path", "warnings", "next_step"}.
        On error: {"status": "error", "error_code", "message", ...}.
    """
    warnings: List[str] = []

    # ---- schema validation ----
    try:
        pdb_abs = require_existing_pdb_file(pdb_path, "pdb_path")
        run_info = _resolve_run_dir(output_dir, run_name)
        if not ligand or not ligand.strip():
            raise SchemaError("INVALID_PARAM", "ligand must be a non-empty string (e.g. 'ATP')")
        ligand = ligand.strip().upper()
        # Validate ligand code against HETATM records in the PDB
        try:
            hetatm_residues = set()
            for line in pdb_abs.read_text(errors="replace").splitlines():
                if line.startswith("HETATM") and len(line) >= 20:
                    hetatm_residues.add(line[17:20].strip())
            if hetatm_residues and ligand not in hetatm_residues:
                warnings.append(
                    f"Ligand '{ligand}' not found in HETATM records of {pdb_abs.name}. "
                    f"Found residue codes: {', '.join(sorted(hetatm_residues))}. "
                    "RFdiffusion2 will fail if the ligand code does not match the PDB — "
                    "verify the three-letter code matches exactly."
                )
        except Exception:
            pass  # Non-critical; skip silently if PDB can't be parsed here
        warnings.extend(validate_int_range(num_designs, "num_designs", 1, 50, warn_above=20))
        warnings.extend(validate_int_range(min_length, "min_length", 10, 300))
        warnings.extend(validate_int_range(max_length, "max_length", 10, 300))
        if min_length > max_length:
            raise SchemaError("INVALID_PARAM",
                               f"min_length ({min_length}) > max_length ({max_length})")
        warnings.extend(validate_int_range(inference_steps, "inference_steps", 10, 200))
        validate_float_range(noise_scale, "noise_scale", 0.0, 2.0)
        validate_float_range(binding_radius, "binding_radius", 2.0, 20.0)
        if gpu is not None and gpu not in {"A10G", "A100", "H100"}:
            raise SchemaError("INVALID_PARAM",
                               f"gpu must be 'A10G'|'A100'|'H100', got {gpu!r}")
        if timeout_min is not None:
            warnings.extend(validate_int_range(timeout_min, "timeout_min", 5, 360))
    except SchemaError as e:
        return e.as_response()

    # ---- spawn on Modal ----
    job_id = generate_job_id()
    try:
        fn = _lookup_fn(BINDER_FN)
    except Exception as e:
        return make_error(
            "MODAL_LOOKUP_FAILED",
            f"Could not resolve modal function '{RFDIFFUSION2_APP}.{BINDER_FN}'. "
            f"Did you run 'modal deploy ~/biomodals/modal_rfdiffusion2.py'? "
            f"Error: {type(e).__name__}: {e}",
        )

    fn_opt, opt_warnings = _apply_runtime_overrides(fn, gpu, timeout_min)
    warnings.extend(opt_warnings)

    try:
        call = fn_opt.spawn(
            pdb_content=pdb_abs.read_bytes(),
            pdb_name=pdb_abs.name,
            ligand=ligand,
            num_designs=num_designs,
            min_length=min_length,
            max_length=max_length,
            inference_steps=inference_steps,
            noise_scale=noise_scale,
            hotspot_res=hotspot_res,
            binding_radius=binding_radius,
        )
    except Exception as e:
        return classify_modal_exception(e)

    modal_call_id = getattr(call, "object_id", None) or str(call)
    created_at = utcnow_iso()

    data = {
        "job_id": job_id,
        "created_at": created_at,
        "updated_at": created_at,
        "status": "pending",
        "modal_call_id": modal_call_id,
        "modal_fn": BINDER_FN,
        "pdb_source": str(pdb_abs),
        "output_dir": run_info["output_dir"],
        "run_name": run_info["run_name"],
        "run_dir": run_info["run_dir"],
        "params": {
            "ligand": ligand,
            "num_designs": num_designs,
            "min_length": min_length,
            "max_length": max_length,
            "inference_steps": inference_steps,
            "noise_scale": noise_scale,
            "hotspot_res": hotspot_res,
            "binding_radius": binding_radius,
            "gpu": gpu,
            "timeout_min": timeout_min,
        },
        "log_path": str(log_path(job_id)),
        "warnings": warnings,
    }
    store.create(job_id, data)

    return make_success(
        job_id=job_id,
        state="pending",
        modal_fn=BINDER_FN,
        run_dir=run_info["run_dir"],
        modal_call_id=modal_call_id,
        log_path=str(log_path(job_id)),
        warnings=warnings,
        next_step=(
            f"Call rfdiffusion2_get_status('{job_id}') to poll, "
            f"or rfdiffusion2_get_result('{job_id}') when completed. "
            f"Typical runtime: 5-15 min for {num_designs} designs on A10G."
        ),
    )


# ---------------------------------------------------------------------------
# Tool: rfdiffusion2_enzyme_scaffold
# ---------------------------------------------------------------------------

@mcp.tool()
def rfdiffusion2_enzyme_scaffold(
    pdb_path: str,
    output_dir: str,
    run_name: Optional[str] = None,
    ligands: str = "NAD,OXM",
    contigs: str = "46,A106-106,59,A166-166,2,A169-169,23,A193-193,46",
    contig_atoms: str = "{'A106':'NE,CD,CZ','A166':'OD1,CG','A169':'NH2,CZ','A193':'NE2,CD2,CE1'}",
    num_designs: int = 5,
    inference_steps: int = 50,
    noise_scale: float = 1.0,
    gpu: Optional[str] = None,
    timeout_min: Optional[int] = None,
) -> dict:
    """Design enzyme active-site scaffolds with RFdiffusion2 (detached, async).

    Submits a scaffolding job to Modal and returns immediately with a job_id.
    The PDB must be the reference enzyme structure containing the target ligands.
    All file paths must be absolute.

    Args:
        pdb_path: Absolute path to the enzyme .pdb structure.
        output_dir: Absolute directory where per-run output folders are written.
        run_name: Sub-folder name under output_dir. Defaults to YYMMDDHHMM timestamp.
        ligands: Comma-separated ligand codes present in the PDB (e.g. "NAD,OXM").
        contigs: Contig spec defining fixed/variable regions.
            Format: "<free_len>,<chain><res>-<chain><res>,..."
            Example: "46,A106-106,59,A166-166,2,A169-169,23,A193-193,46"
        contig_atoms: Dict-formatted string of active-site atom selections per residue.
            Must use Python single-quote syntax (not JSON double-quotes).
            Example: "{'A106':'NE,CD,CZ','A166':'OD1,CG'}"
        num_designs: Number of scaffold backbones to generate (1..50, default 5).
        inference_steps: Diffusion timesteps (10..200, default 50).
        noise_scale: Noise scale factor (0.0..2.0, default 1.0).
        gpu: One of "A10G" | "A100" | "H100". Defaults to deploy-time setting.
        timeout_min: Modal function timeout in minutes (5..360).

    Returns:
        On success: {"status": "ok", "job_id", "run_dir", "modal_call_id",
            "modal_fn", "log_path", "warnings", "next_step"}.
        On error: {"status": "error", "error_code", "message", ...}.
    """
    warnings: List[str] = []

    # ---- schema validation ----
    try:
        pdb_abs = require_existing_pdb_file(pdb_path, "pdb_path")
        run_info = _resolve_run_dir(output_dir, run_name)
        if not ligands or not ligands.strip():
            raise SchemaError("INVALID_PARAM", "ligands must be a non-empty string (e.g. 'NAD,OXM')")
        warnings.extend(validate_int_range(num_designs, "num_designs", 1, 50, warn_above=20))
        warnings.extend(validate_int_range(inference_steps, "inference_steps", 10, 200))
        validate_float_range(noise_scale, "noise_scale", 0.0, 2.0)
        if gpu is not None and gpu not in {"A10G", "A100", "H100"}:
            raise SchemaError("INVALID_PARAM",
                               f"gpu must be 'A10G'|'A100'|'H100', got {gpu!r}")
        if timeout_min is not None:
            warnings.extend(validate_int_range(timeout_min, "timeout_min", 5, 360))
    except SchemaError as e:
        return e.as_response()

    # ---- spawn on Modal ----
    job_id = generate_job_id()
    try:
        fn = _lookup_fn(SCAFFOLD_FN)
    except Exception as e:
        return make_error(
            "MODAL_LOOKUP_FAILED",
            f"Could not resolve modal function '{RFDIFFUSION2_APP}.{SCAFFOLD_FN}'. "
            f"Did you run 'modal deploy ~/biomodals/modal_rfdiffusion2.py'? "
            f"Error: {type(e).__name__}: {e}",
        )

    fn_opt, opt_warnings = _apply_runtime_overrides(fn, gpu, timeout_min)
    warnings.extend(opt_warnings)

    try:
        call = fn_opt.spawn(
            pdb_content=pdb_abs.read_bytes(),
            pdb_name=pdb_abs.name,
            ligands=ligands,
            contigs=contigs,
            contig_atoms=contig_atoms,
            num_designs=num_designs,
            inference_steps=inference_steps,
            noise_scale=noise_scale,
        )
    except Exception as e:
        return classify_modal_exception(e)

    modal_call_id = getattr(call, "object_id", None) or str(call)
    created_at = utcnow_iso()

    data = {
        "job_id": job_id,
        "created_at": created_at,
        "updated_at": created_at,
        "status": "pending",
        "modal_call_id": modal_call_id,
        "modal_fn": SCAFFOLD_FN,
        "pdb_source": str(pdb_abs),
        "output_dir": run_info["output_dir"],
        "run_name": run_info["run_name"],
        "run_dir": run_info["run_dir"],
        "params": {
            "ligands": ligands,
            "contigs": contigs,
            "contig_atoms": contig_atoms,
            "num_designs": num_designs,
            "inference_steps": inference_steps,
            "noise_scale": noise_scale,
            "gpu": gpu,
            "timeout_min": timeout_min,
        },
        "log_path": str(log_path(job_id)),
        "warnings": warnings,
    }
    store.create(job_id, data)

    return make_success(
        job_id=job_id,
        state="pending",
        modal_fn=SCAFFOLD_FN,
        run_dir=run_info["run_dir"],
        modal_call_id=modal_call_id,
        log_path=str(log_path(job_id)),
        warnings=warnings,
        next_step=(
            f"Call rfdiffusion2_get_status('{job_id}') to poll, "
            f"or rfdiffusion2_get_result('{job_id}') when completed. "
            f"Typical runtime: 5-20 min for {num_designs} scaffolds on A10G."
        ),
    )


# ---------------------------------------------------------------------------
# Tool: rfdiffusion2_get_status
# ---------------------------------------------------------------------------

@mcp.tool()
def rfdiffusion2_get_status(job_id: str) -> dict:
    """Return the current status of a submitted RFdiffusion2 job.

    Side effect: if the job is pending/running, polls Modal once; promotes
    to completed/failed if the FunctionCall has finished.

    Args:
        job_id: The id returned from rfdiffusion2_binder_design or
            rfdiffusion2_enzyme_scaffold.

    Returns:
        {"status": "ok", "job_id", "state", "modal_fn", "created_at",
         "elapsed_sec", "modal_call_id", "run_dir", "error", "warnings"}
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id!r}")

    data = _refresh_modal_state(data)

    try:
        from datetime import datetime

        created = datetime.strptime(data["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        elapsed = int((datetime.utcnow() - created).total_seconds())
    except Exception:
        elapsed = None

    return make_success(
        job_id=job_id,
        state=data.get("status"),
        modal_fn=data.get("modal_fn"),
        created_at=data.get("created_at"),
        updated_at=data.get("updated_at"),
        elapsed_sec=elapsed,
        modal_call_id=data.get("modal_call_id"),
        run_dir=data.get("run_dir"),
        error=data.get("error"),
        warnings=data.get("warnings", []),
    )


# ---------------------------------------------------------------------------
# Tool: rfdiffusion2_get_result
# ---------------------------------------------------------------------------

@mcp.tool()
def rfdiffusion2_get_result(job_id: str) -> dict:
    """Fetch results for a completed RFdiffusion2 job.

    On the first call after completion this writes Modal's returned PDB/CIF
    bytes to run_dir. Subsequent calls re-read from disk.

    Args:
        job_id: The id returned from rfdiffusion2_binder_design or
            rfdiffusion2_enzyme_scaffold.

    Returns:
        {"status": "ok", "job_id", "run_dir", "modal_fn", "files"}
        where files is a list of {path, rel_path, size_kb}.
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id!r}")

    data = _refresh_modal_state(data)
    if data.get("status") != "completed":
        return make_error(
            "JOB_NOT_COMPLETED",
            f"Job {job_id} is in state={data.get('status')}",
            state=data.get("status"),
            modal_error=data.get("error"),
        )

    run_dir = Path(data["run_dir"])

    # First-touch: if run_dir is empty, re-fetch outputs from Modal
    if not run_dir.exists() or not any(run_dir.iterdir()):
        try:
            import modal  # noqa: WPS433

            call = modal.FunctionCall.from_id(data["modal_call_id"])
            outputs = call.get(timeout=30)
        except Exception as e:
            return classify_modal_exception(e)
        try:
            write_outputs_to_disk(run_dir, outputs)
        except Exception as e:
            return make_error(
                "RESULT_WRITE_FAILED",
                f"Failed to write outputs to {run_dir}: {type(e).__name__}: {e}",
            )

    files = summarize_files(run_dir)
    return make_success(
        job_id=job_id,
        run_dir=str(run_dir),
        modal_fn=data.get("modal_fn"),
        n_files=len(files),
        files=files,
    )


# ---------------------------------------------------------------------------
# Tool: rfdiffusion2_cancel
# ---------------------------------------------------------------------------

@mcp.tool()
def rfdiffusion2_cancel(job_id: str) -> dict:
    """Cancel a running RFdiffusion2 job via modal.FunctionCall.cancel().

    Args:
        job_id: The id returned from rfdiffusion2_binder_design or
            rfdiffusion2_enzyme_scaffold.

    Returns:
        {"status": "ok", "job_id", "state"} or an error response.
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id!r}")

    if data.get("status") in ("completed", "failed", "cancelled"):
        return make_success(
            job_id=job_id,
            state=data["status"],
            message="Job is already terminal; nothing to cancel.",
        )

    try:
        import modal  # noqa: WPS433

        call = modal.FunctionCall.from_id(data["modal_call_id"])
        call.cancel()
    except Exception as e:
        return make_error("CANCEL_FAILED", f"{type(e).__name__}: {e}", job_id=job_id)

    store.update(job_id, status="cancelled", finished_at=utcnow_iso())
    return make_success(job_id=job_id, state="cancelled")


# ---------------------------------------------------------------------------
# Tool: rfdiffusion2_list_jobs
# ---------------------------------------------------------------------------

@mcp.tool()
def rfdiffusion2_list_jobs(status: Optional[str] = None, limit: int = 20) -> dict:
    """List RFdiffusion2 jobs, newest first.

    Args:
        status: Filter to one of pending|running|completed|failed|cancelled.
        limit: Max number of entries to return (default 20).

    Returns:
        {"status": "ok", "jobs": [...], "count": int}
    """
    if status is not None and status not in {
        "pending", "running", "completed", "failed", "cancelled",
    }:
        return make_error(
            "INVALID_PARAM",
            f"status must be pending|running|completed|failed|cancelled, got {status!r}",
        )
    if not isinstance(limit, int) or limit <= 0:
        return make_error("INVALID_PARAM", f"limit must be positive int, got {limit!r}")

    entries = store.list_all(status=status, limit=limit)
    brief = [
        {
            "job_id": d.get("job_id"),
            "state": d.get("status"),
            "modal_fn": d.get("modal_fn"),
            "created_at": d.get("created_at"),
            "run_dir": d.get("run_dir"),
            "modal_call_id": d.get("modal_call_id"),
        }
        for d in entries
    ]
    return make_success(jobs=brief, count=len(brief))


# ---------------------------------------------------------------------------
# Tool: rfdiffusion2_list_ligands
# ---------------------------------------------------------------------------

@mcp.tool()
def rfdiffusion2_list_ligands() -> dict:
    """Return a table of common small-molecule ligand codes for RFdiffusion2.

    No Modal call required — this is a local reference lookup.

    Returns:
        {"status": "ok", "ligands": {"CODE": "description", ...}}
    """
    return make_success(
        ligands=COMMON_LIGANDS,
        note=(
            "Use the three-letter code as the `ligand` parameter in "
            "rfdiffusion2_binder_design. Your PDB must contain the corresponding "
            "HETATM records. Non-listed ligands may also work if present in the PDB."
        ),
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
