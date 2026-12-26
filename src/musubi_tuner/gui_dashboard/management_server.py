"""Standalone management FastAPI app for the full training dashboard."""

# Imported dashboard code intentionally treats malformed project/metrics files
# as recoverable UI state rather than crashing the management server.
# ruff: noqa: BLE001, UP045

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import math
import mimetypes
import os
from pathlib import Path
from typing import Optional

# Windows registry often maps .js to text/plain — fix it
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")

import pyarrow.parquet as pq
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response

from musubi_tuner.gui_dashboard.process_manager import ProcessManager
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.routers import cache_status, datasets, filesystem, processes, projects, stats, system, tools

from musubi_tuner.gui_dashboard.http_files import NO_CACHE_HEADERS, checked_path, frontend_response, samples_index

logger = logging.getLogger(__name__)

FRONTEND_DIST = os.path.join(os.path.dirname(__file__), "frontend", "dist")


def create_management_app(project_path: Optional[str] = None, dev_frontend_url: Optional[str] = None) -> FastAPI:
    """Create the management FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            manager = app.state.process_manager
            for key, status in manager.get_all_statuses().items():
                if status["state"] == "running":
                    try:
                        await asyncio.to_thread(manager.stop, key)
                    except Exception:
                        logger.exception("Could not stop %s during shutdown", key)

    app = FastAPI(title="Musubi Training Manager", lifespan=lifespan)

    # App state
    app.state.process_manager = ProcessManager()
    app.state.project_config = None
    app.state.project_path = None  # Path to the actual .json file

    # Load project if path provided
    if project_path:
        p = Path(project_path)
        if p.is_dir():
            p = p / "project.json"
        if p.exists():
            try:
                app.state.project_config = ProjectConfig.load(p)
                app.state.project_path = p
                logger.info(f"Loaded project: {p}")
            except Exception as e:
                logger.warning(f"Failed to load project {p}: {e}")

    # Mount API routers
    app.include_router(projects.router)
    app.include_router(datasets.router)
    app.include_router(processes.router)
    app.include_router(filesystem.router)
    app.include_router(cache_status.router)
    app.include_router(system.router)
    app.include_router(stats.router)
    app.include_router(tools.router)

    # Metrics router — dynamically bound to training output_dir
    @app.get("/data/metrics.parquet")
    async def get_metrics():
        run_dir = _get_run_dir(app)
        if not run_dir:
            return Response(status_code=204)
        path = os.path.join(run_dir, "dashboard", "metrics.parquet")
        if not os.path.exists(path):
            return Response(status_code=204)
        return Response(Path(path).read_bytes(), media_type="application/octet-stream", headers=NO_CACHE_HEADERS)

    @app.get("/data/status.json")
    async def get_status():
        run_dir = _get_run_dir(app)
        if not run_dir:
            return Response(status_code=204)
        path = os.path.join(run_dir, "dashboard", "status.json")
        if not os.path.exists(path):
            return Response(status_code=204)
        return Response(Path(path).read_bytes(), media_type="application/json", headers=NO_CACHE_HEADERS)

    @app.get("/data/events.json")
    async def get_events():
        run_dir = _get_run_dir(app)
        if not run_dir:
            return Response(status_code=204)
        path = os.path.join(run_dir, "dashboard", "events.json")
        if not os.path.exists(path):
            return Response(status_code=204)
        return Response(Path(path).read_bytes(), media_type="application/json", headers=NO_CACHE_HEADERS)

    @app.get("/api/dashboard/metrics")
    async def get_metrics_json():
        run_dir = _get_run_dir(app)
        if not run_dir:
            return Response(status_code=204)
        path = os.path.join(run_dir, "dashboard", "metrics.parquet")
        if not os.path.exists(path):
            return Response(status_code=204)
        try:
            table = await asyncio.to_thread(pq.read_table, path)
            rows = []
            for row in table.to_pylist():
                clean_row = {}
                for key, value in row.items():
                    if isinstance(value, float) and not math.isfinite(value):
                        clean_row[key] = None
                    else:
                        clean_row[key] = value
                rows.append(clean_row)
            return JSONResponse({"rows": rows}, headers=NO_CACHE_HEADERS)
        except Exception:
            return Response(status_code=204)

    @app.get("/data/samples-index")
    async def get_samples_index():
        run_dir = _get_run_dir(app)
        result = await asyncio.to_thread(samples_index, os.path.join(run_dir, "sample")) if run_dir else {"samples": []}
        return JSONResponse(result, headers=NO_CACHE_HEADERS)

    @app.api_route("/data/samples/{file_path:path}", methods=["GET", "HEAD"])
    async def get_sample(file_path: str):
        run_dir = _get_run_dir(app)
        if not run_dir:
            return HTMLResponse("no training output configured", status_code=404)
        sample_dir = (Path(run_dir) / "sample").resolve()
        full_path = (sample_dir / file_path).resolve()
        try:
            full_path.relative_to(sample_dir)
        except ValueError:
            return HTMLResponse("not found", status_code=404)
        if not full_path.is_file():
            return HTMLResponse("not found", status_code=404)
        return FileResponse(full_path)

    # SSE for metrics updates

    from sse_starlette.sse import EventSourceResponse

    @app.get("/sse")
    async def sse_stream():
        async def event_generator():
            last_mtime = 0.0
            while True:
                await asyncio.sleep(2)
                run_dir = _get_run_dir(app)
                if not run_dir:
                    continue
                metrics_path = os.path.join(run_dir, "dashboard", "metrics.parquet")
                status_path = os.path.join(run_dir, "dashboard", "status.json")
                events_path = os.path.join(run_dir, "dashboard", "events.json")
                try:
                    mtime = max(
                        os.path.getmtime(metrics_path) if os.path.exists(metrics_path) else 0.0,
                        os.path.getmtime(status_path) if os.path.exists(status_path) else 0.0,
                        os.path.getmtime(events_path) if os.path.exists(events_path) else 0.0,
                    )
                except OSError:
                    mtime = 0.0
                if mtime > last_mtime:
                    last_mtime = mtime
                    yield {"event": "update", "data": f'{{"mtime": {mtime}}}'}

        return EventSourceResponse(event_generator())

    # SvelteKit frontend (must be last — catches all routes)
    if dev_frontend_url or os.path.isdir(FRONTEND_DIST):

        @app.get("/{full_path:path}")
        async def serve_frontend(full_path: str):
            target = checked_path(FRONTEND_DIST, full_path)
            normalized = full_path
            if normalized.startswith("api/"):
                return JSONResponse({"detail": f"API route not found: /{normalized}"}, status_code=404, headers=NO_CACHE_HEADERS)
            if normalized.startswith("data/"):
                return Response(status_code=404, headers=NO_CACHE_HEADERS)
            if normalized == "sse" or normalized.startswith("sse/"):
                return Response(status_code=404, headers=NO_CACHE_HEADERS)
            if dev_frontend_url:
                redirect_url = f"{dev_frontend_url.rstrip('/')}/{normalized}" if normalized else dev_frontend_url.rstrip("/")
                return RedirectResponse(redirect_url, status_code=307, headers=NO_CACHE_HEADERS)

            return frontend_response(FRONTEND_DIST, target)
    else:

        @app.get("/")
        async def no_frontend():
            return HTMLResponse(
                "<h2>Musubi Training Manager</h2>"
                "<p>Frontend not built. Run <code>npm run build</code> in <code>gui_dashboard/frontend/</code></p>"
            )

    return app


def _get_run_dir(app: FastAPI) -> Optional[str]:
    """Get the current training output directory from project config."""
    config: ProjectConfig | None = app.state.project_config
    if not config:
        return None

    pm: ProcessManager = app.state.process_manager
    active_states = {"running", "stopping"}
    if pm.get_status("full_finetune").get("state") in active_states:
        process_type = "full_finetune"
    elif pm.get_status("slider_training").get("state") in active_states:
        process_type = "slider_training"
    elif pm.get_status("rl_train").get("state") in active_states:
        process_type = "rl_train"
    elif pm.get_status("training").get("state") in active_states:
        process_type = "training"
    else:
        process_type = pm.get_last_training_process_type() or "training"
    # Slider and RL training inherit output_dir from the training config section.
    if process_type == "full_finetune":
        section = config.h3_full_finetune if config.full_finetune.backend == "minimax_h3" else config.full_finetune
    else:
        section = config.training
    if section.output_dir:
        run_dir = Path(section.output_dir)
        if not run_dir.is_absolute() and config.project_dir:
            run_dir = Path(config.project_dir) / run_dir
        return str(run_dir)
    return None
