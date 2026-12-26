"""Runtime boundaries of the dashboard, including a web-only Python process."""

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from musubi_tuner.gui_dashboard import __main__ as cli
from musubi_tuner.gui_dashboard import management_server as management
from musubi_tuner.gui_dashboard import management_tools, server
from musubi_tuner.gui_dashboard.process_manager import ManagedProcess, ProcessManager, ProcessState
from musubi_tuner.gui_dashboard.project_schema import ProjectConfig
from musubi_tuner.gui_dashboard.routers import processes


def test_web_only_process(tmp_path):
    program = """
import sys
sys.modules.update(dict.fromkeys(("torch", "transformers", "accelerate", "diffusers")))
import json
from pathlib import Path
from fastapi.testclient import TestClient
from musubi_tuner.gui_dashboard import management_tools as tools
from musubi_tuner.gui_dashboard.h3_training_args import parse_h3_training_args
from musubi_tuner.gui_dashboard.h3_fft_advanced import h3_fft_parser
from musubi_tuner.gui_dashboard.h3_inference_args import parse_h3_inference_args
from musubi_tuner.gui_dashboard.management_server import create_management_app, ProjectConfig
from musubi_tuner.gui_dashboard.validation import validate_process_config

tools.find_repo_root = lambda start=None: Path.cwd()
tools._git_run = lambda *a, **kw: None
config = ProjectConfig(project_dir=str(Path.cwd()))
config.training.model_type = "minimax_h3"
config.training.h3_model = "model.safetensors"
config.training.dataset_config = "dataset.toml"
config.training.network_dim = 16
app = create_management_app()
app.state.project_config = config
with TestClient(app) as client:
    for method in ("lora","learned_context","slider"):
        config.training.h3_training_type = method
        args, error = parse_h3_training_args(["--slider_config","x.toml"] if method == "slider" else [], method=method)
        assert args is not None, error
        assert isinstance(args.learning_rate, float)
        report = validate_process_config("training", config)
        assert isinstance(report["ok"], bool)
        response = client.post("/api/processes/training/validate")
        assert response.status_code == 200 and response.json() == report
    assert h3_fft_parser().parse_args([]).h3_linear_cache_blocks == 0
    config.full_finetune.backend = "minimax_h3"
    config.h3_full_finetune.h3_advanced_options = "--h3_video_loss_weight 1.0"
    dense = client.post("/api/processes/full_finetune/validate")
    assert dense.status_code == 200 and not dense.json()["ok"]
    assert "preflight unavailable" in dense.text
    args,error = parse_h3_inference_args(["--model","m","--output","o","--prompt","a"])
    assert args and args.model == Path("m"), error
    status = tools.get_management_status(project_config=config)
    json.dumps(status,allow_nan=False)
    assert status["doctor"]["processes"]
    response = client.get("/api/system/management-status")
    assert response.status_code == 200 and response.json()["doctor"]["processes"]
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run([sys.executable, "-c", program], cwd=tmp_path, env=env, check=True, timeout=60)


def test_failed_optional_check(monkeypatch, tmp_path):
    monkeypatch.setattr(management_tools, "find_repo_root", lambda start: tmp_path)
    monkeypatch.setattr(management_tools, "_git_run", Mock(return_value=None))
    monkeypatch.setattr(management_tools, "validate_process_config", Mock(side_effect=ImportError("optional")))
    status = management_tools.get_management_status(project_config=ProjectConfig())
    assert not status["doctor"]["ready"]
    assert any("ImportError" in w for w in status["warnings"])
    json.dumps(status, allow_nan=False)


@pytest.mark.parametrize("module", [management, server])
def test_spa_boundary(module, tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("spa")
    (dist / "asset.js").write_text("ok")
    outside = tmp_path / "outside"
    outside.write_text("outside")
    monkeypatch.setattr(module, "FRONTEND_DIST", str(dist))
    app = management.create_management_app() if module is management else server.create_app(str(tmp_path))
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "name", None) == "serve_frontend")
    for path in ("../outside", "%2e%2e/outside", "C:/Windows/win.ini", "C:outside", r"\\host\share\x", "/absolute", str(outside)):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(endpoint(path))
        assert exc.value.status_code == 404
    with TestClient(app) as client:
        for path in ("/%2e%2e/outside", "/%2Fabsolute", "/C:/Windows/win.ini", "/%5c%5chost/share/x"):
            assert client.get(path).status_code == 404
        assert client.get("/training/full-finetune").text == "spa"
        assert client.get("/asset.js").text == "ok"


@pytest.mark.parametrize("host", [None, "0.0.0.0", "192.168.1.1", "::1", "localhost"])
def test_bind_policy(host, monkeypatch, caplog, tmp_path):
    caplog.set_level(logging.WARNING)
    run = Mock()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    monkeypatch.setattr(sys, "argv", ["dashboard"] + (["--host", host] if host else []))
    cli.main()
    external = host in {"0.0.0.0", "192.168.1.1"}
    assert ("unauthenticated LAN" in caplog.text) == external
    caplog.clear()
    server.start_server(str(tmp_path), **({"host": host} if host else {})).join(3)
    assert ("unauthenticated LAN" in caplog.text) == external
    assert [c.kwargs["host"] for c in run.call_args_list] == [host or "127.0.0.1"] * 2


def test_stopping_prevents_restart(tmp_path, monkeypatch):
    manager = ProcessManager()
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    flag = tmp_path / f"musubi_dashboard_stop_{os.getpid()}_training.flag"
    flag.touch()
    proc = ManagedProcess(["unused"])
    proc.state = ProcessState.STOPPING
    manager._processes["training"] = proc
    with pytest.raises(RuntimeError):
        manager.start("training", ["unused"])
    assert flag.exists() and manager._processes["training"] is proc


def test_stopping_preserves_training_dashboard(tmp_path, monkeypatch):
    app = management.create_management_app()
    cfg = ProjectConfig(project_dir=str(tmp_path))
    cfg.training.output_dir = "run"
    app.state.project_config = cfg
    dashboard = tmp_path / "run" / "dashboard"
    dashboard.mkdir(parents=True)
    files = [dashboard / name for name in ("metrics.parquet", "events.json", "status.json")]
    for path in files:
        path.write_bytes(b"active")
    proc = ManagedProcess(["unused"])
    proc.state = ProcessState.STOPPING
    app.state.process_manager._processes["training"] = proc
    monkeypatch.setattr(processes, "_validate_process_or_raise", Mock())
    monkeypatch.setattr(processes, "_build_cmd", Mock(return_value=["unused"]))
    with TestClient(app) as client:
        assert client.post("/api/processes/training/start").status_code == 409
        assert [path.read_bytes() for path in files] == [b"active"] * 3


@pytest.mark.parametrize(("error", "status"), [(ValueError("embedded null byte"), 400), (OSError("unavailable"), 500)])
def test_spawn_failure_allows_retry(tmp_path, monkeypatch, error, status):
    app = management.create_management_app()
    app.state.project_config = ProjectConfig(project_dir=str(tmp_path))
    pm = app.state.process_manager
    monkeypatch.setattr(processes, "_validate_process_or_raise", Mock())
    monkeypatch.setattr(processes, "_build_cmd", Mock(return_value=[sys.executable, "-c", "pass"]))
    with TestClient(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "Popen", Mock(side_effect=error))
            assert client.post("/api/processes/inference/start").status_code == status
        proc = pm._processes["inference"]
        assert proc.state == ProcessState.ERROR and proc._proc is None
        assert str(error) in "".join(proc.get_logs())
        assert client.post("/api/processes/inference/start").status_code == 200
        pm._processes["inference"]._proc.wait(timeout=5)


def test_failed_before_spawn(monkeypatch):
    popen = Mock()
    monkeypatch.setattr(subprocess, "Popen", popen)
    pm = ProcessManager()
    with pytest.raises(ValueError, match="prepare"):
        pm.start("inference", ["unused"], before_spawn=Mock(side_effect=ValueError("prepare")))
    proc = pm._processes["inference"]
    assert proc.state == ProcessState.ERROR and proc._proc is None
    popen.assert_not_called()


def test_shutdown_reaps_running_and_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    pm = ProcessManager()
    cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
    try:
        pm.start("training", cmd)
        pm.start("rl_train", cmd)
        pm.stop("rl_train")
        slots = list(pm._processes.values())
        assert [p.state for p in slots] == [ProcessState.RUNNING, ProcessState.STOPPING]
        pm.shutdown(grace_seconds=0.2)
        for proc in slots:
            assert proc._stop_file.is_file()
            assert proc._proc.poll() is not None
            assert proc.state == ProcessState.FINISHED and proc.exit_code == proc._proc.returncode
    finally:
        for proc in pm._processes.values():
            if proc._proc and proc._proc.poll() is None:
                proc._proc.kill()
                proc._proc.wait(timeout=5)


@pytest.mark.parametrize("data", [b"\xff\xfe", b"[]", b"null"])
def test_invalid_progress_ignored(tmp_path, data):
    path = tmp_path / "cache_latents_status.json"
    path.write_bytes(data)
    pm = ProcessManager()
    pm._processes["cache_latents"] = ManagedProcess(["unused"], progress_file=path)
    assert "progress" not in pm.get_status("cache_latents")
    assert "progress" not in pm.get_all_statuses()["cache_latents"]


def test_sample_identity(tmp_path):
    stem = "a_000032_01_20250102030405_1"
    others = [stem[:-1] + "2", "b" + stem[1:], stem.replace("_000032", "_e000032")]
    for name in [stem, *others]:
        (tmp_path / (name + ".mp4")).touch()
    (tmp_path / (stem + "_av.mp4")).touch()
    (tmp_path / (stem + ".wav")).touch()
    samples = management.samples_index(str(tmp_path))["samples"]
    assert len(samples) == 4
    by_name = {Path(item["url"]).name: item for item in samples}
    assert by_name[stem + "_av.mp4"]["audio_url"] == f"/data/samples/{stem}.wav"
    for name in others:
        item = by_name[name + ".mp4"]
        assert item["audio_url"] is None and item["is_epoch"] == ("_e" in name)


def test_concurrent_logs():
    proc = ManagedProcess(["unused"])
    barrier = threading.Barrier(3)

    def write(prefix):
        barrier.wait()
        for i in range(500):
            proc._append_log_line(f"{prefix} {i}")

    def read():
        barrier.wait()
        for _ in range(500):
            assert all(line.endswith("\n") for line in proc.get_logs(4))
            proc.get_status()

    with ThreadPoolExecutor(max_workers=3) as pool:
        for task in (pool.submit(write, "a"), pool.submit(write, "b"), pool.submit(read)):
            task.result(timeout=10)
    assert len(set(proc.get_logs())) == 1000
    proc._append_log_line("steps: 50%|#####| 1/2")
    assert proc.get_status()["log_progress"]["current"] == 1


def test_failed_spawn_and_redaction(monkeypatch):
    flags = ["--hf_token", "--huggingface_token", "--token", "--api_key", "--auth_token", "--wandb_api_key"]
    cmd = ["python", "--public", "visible"]
    for flag in flags:
        cmd.extend([flag, "sensitive", flag + "=sensitive"])
    popen = Mock(side_effect=OSError("unavailable"))
    monkeypatch.setattr(subprocess, "Popen", popen)
    proc = ManagedProcess(cmd.copy())
    with pytest.raises(OSError):
        proc.start()
    assert proc.state == ProcessState.ERROR and proc._proc is None
    assert popen.call_args.args[0] == cmd
    log = "".join(proc.get_logs())
    assert "sensitive" not in log and "visible" in log and "unavailable" in log
    assert log.count("[REDACTED]") == 12


def test_metrics_samples_and_shutdown(tmp_path, monkeypatch):
    app = management.create_management_app()
    cfg = ProjectConfig(project_dir=str(tmp_path))
    cfg.training.output_dir = "rl"
    cfg.full_finetune.output_dir = "dense"
    app.state.project_config = cfg
    pm = app.state.process_manager
    pm._last_training_proc_type = "full_finetune"
    proc = ManagedProcess(["unused"])
    proc.state = ProcessState.RUNNING
    pm._processes["rl_train"] = proc
    shutdown = Mock(wraps=pm.shutdown)
    monkeypatch.setattr(pm, "shutdown", shutdown)
    run = tmp_path / "rl"
    assert Path(management._get_run_dir(app)) == run
    (run / "dashboard").mkdir(parents=True)
    (run / "dashboard" / "metrics.parquet").touch()
    (run / "sample").mkdir()
    name = "out_000032_01_20250102030405.mp4"
    (run / "sample" / name).write_bytes(b"sample")
    threads = []

    def read_table(path):
        threads.append(threading.get_ident())
        return pa.table({"value": [float("inf"), float("-inf"), float("nan"), 1.5]})

    monkeypatch.setattr(management.pq, "read_table", read_table)
    with TestClient(app) as client:
        result = client.get("/api/dashboard/metrics")
        assert [row["value"] for row in result.json()["rows"]] == [None, None, None, 1.5]
        assert threads[0] != client.portal.call(threading.get_ident)
        sample = client.get("/data/samples-index").json()["samples"][0]
        assert sample["step"] == 32
        response = client.get(sample["url"])
        assert response.content == b"sample"
        for key, value in management.NO_CACHE_HEADERS.items():
            assert response.headers[key] == value
        (run / "secret.txt").write_text("private", encoding="utf-8")
        for path in ("%00", "..%2fsecret.txt", "missing.mp4"):
            missing = client.get("/data/samples/" + path)
            assert missing.status_code == 404
            for key, value in management.NO_CACHE_HEADERS.items():
                assert missing.headers[key] == value
    shutdown.assert_called_once_with()


def test_read_only_server(tmp_path):
    run = tmp_path / "missing"
    with TestClient(server.create_app(str(run))) as client:
        files = ["metrics.parquet", "status.json", "events.json"]
        for populated in (False, True):
            if populated:
                (run / "dashboard").mkdir(parents=True)
                for name in files:
                    (run / "dashboard" / name).write_bytes(b"{}")
                (run / "sample").mkdir()
                (run / "sample" / "clip.mp4").write_bytes(b"clip")
            for name in [*files, "samples-index", "samples/clip.mp4"]:
                response = client.get("/data/" + name)
                assert response.status_code == (
                    200 if populated or name == "samples-index" else 404 if name.startswith("samples/") else 204
                )
                for key, value in server.NO_CACHE_HEADERS.items():
                    assert response.headers[key] == value
            assert run.exists() == populated


def test_windows_vite_and_command(monkeypatch):
    popen = Mock()
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    cli._start_vite(5173)
    assert popen.call_args.kwargs["creationflags"] == 512
    with monkeypatch.context() as patch:
        patch.setattr(os, "name", "nt")
        script = processes._render_command_script(
            ["python", r"C:\tools/train.py", "--output_dir=D:/run/one", "--prompt", "a/b"], r"C:\work/my project"
        )
    assert r'cd /d "C:\work\my project"' in script
    assert r"C:\tools\train.py --output_dir=D:\run\one --prompt a/b" in script
