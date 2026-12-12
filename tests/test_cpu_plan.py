"""The no-GPU plan: portable Transformers baseline on the CPU, bf16, staged. Nothing here runs a model."""

import json
import threading

import pytest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tts_webui_extension.ace_music_flash.installer import effective_precision, precision_args
from tts_webui_extension.ace_music_flash.platform_plan import make_plan, recommended_staged
from tts_webui_extension.ace_music_flash.service import ServiceManager, build_service_args, startup_error
from tts_webui_extension.ace_music_flash.settings import Settings


def cpu_plan():
    return make_plan("linux", "x86_64", None)


def test_cpu_plan_names_the_device_and_a_fixed_bf16_staged_baseline():
    plan = cpu_plan()
    assert plan.runtime == "transformers" and plan.device == "cpu"
    assert plan.precision == "bf16" and plan.staged is True and recommended_staged(plan)
    args = plan.service_args
    assert args[args.index("--backend") + 1] == "pytorch"
    assert args[args.index("--lm-backend") + 1] == "transformers"
    assert args[args.index("--lm-device") + 1] == "cpu"
    assert args[args.index("--audio-device") + 1] == "cpu"


def test_cpu_service_args_are_the_flags_that_generated_a_song(home):
    # the exact set that produced a real 5 s song on a 4-core, no-GPU box (generate --staged ...)
    args = build_service_args(Settings(), cpu_plan())
    assert "--staged" in args
    assert "--precision" not in args and "--bits" not in args  # the baseline reads lm/ (bf16) itself
    for flag, value in [("--backend", "pytorch"), ("--lm-backend", "transformers"), ("--lm-device", "cpu"), ("--audio-device", "cpu")]:
        assert args[args.index(flag) + 1] == value


def test_cpu_downloads_bf16_whatever_the_default_setting_says():
    plan = cpu_plan()
    assert effective_precision(Settings(precision="int4"), plan) == "bf16"
    assert precision_args(Settings(precision="int4"), plan) == ["--precision", "bf16"]


def test_a_user_who_picks_another_lm_backend_keeps_their_own_precision(home):
    plan = cpu_plan()
    s = Settings(lm_backend="vllm", precision="int8", staged="off")
    assert effective_precision(s, plan) == "int8"
    args = build_service_args(s, plan)
    assert args[args.index("--precision") + 1] == "int8" and "--staged" not in args


def test_gpu_plans_are_unchanged_by_the_cpu_fields():
    plan = make_plan("darwin", "arm64", None)
    assert plan.precision is None and plan.staged is None and plan.device == ""
    assert effective_precision(Settings(precision="int4"), plan) == "int4"


def test_startup_timeout_is_automatic_unless_the_user_sets_it(home):
    assert ServiceManager(Settings(), cpu_plan()).startup_timeout == 3600
    assert ServiceManager(Settings(), make_plan("darwin", "arm64", None)).startup_timeout == 900
    assert ServiceManager(Settings(startup_timeout=7), cpu_plan()).startup_timeout == 7


class _Startup(BaseHTTPRequestHandler):
    body = {}

    def do_GET(self):
        data = json.dumps(self.body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def _serve(body):
    handler = type("H", (_Startup,), {"body": body})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_startup_error_names_the_model_that_failed():
    srv = _serve({"models": [{"name": "dit", "status": "failed", "error": "out of memory"},
                             {"name": "lm", "status": "loaded"}]})
    try:
        assert startup_error(f"http://127.0.0.1:{srv.server_port}", []) == "dit: out of memory"
    finally:
        srv.shutdown()


def test_startup_error_falls_back_to_the_last_error_line_of_the_log():
    srv = _serve({"models": [], "readiness": "failed"})
    log = [
        "01:39:58.090 | INFO    | engine | loading the models for the service",
        "01:39:58.158 | ERROR   | engine | model warm-up failed: No model found in /m/lm",
        "FileNotFoundError: No model found",
    ]
    try:
        assert startup_error(f"http://127.0.0.1:{srv.server_port}", log) == "model warm-up failed: No model found in /m/lm"
        assert startup_error(f"http://127.0.0.1:{srv.server_port}", []) == ""
    finally:
        srv.shutdown()


def test_download_models_asks_for_bf16_on_the_cpu_plan(home, monkeypatch):
    # the plan decides the download too: int4 on a no-GPU machine would fetch a checkpoint the baseline cannot read
    from tts_webui_extension.ace_music_flash import installer

    seen = []
    monkeypatch.setattr(installer, "_stream", lambda argv, env, log: seen.append(argv) or 0)
    installer.download_models(Settings(precision="int4"), cpu_plan(), dry_run=True)
    argv = seen[0]
    assert argv[argv.index("--precision") + 1] == "bf16" and "--dry-run" in argv


def test_status_text_names_the_precision_the_plan_uses(home, monkeypatch):
    pytest.importorskip("gradio")
    from tts_webui_extension.ace_music_flash import gradio_app

    monkeypatch.setattr(gradio_app, "detect_plan", cpu_plan)
    monkeypatch.setattr(gradio_app, "load_settings", lambda: Settings(precision="int4"))
    text = gradio_app._status_text()
    assert "Models (bf16):" in text, text
