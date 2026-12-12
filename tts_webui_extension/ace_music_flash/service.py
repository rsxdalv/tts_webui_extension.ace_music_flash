"""The resident `acemusic` service: find it, start it, stop it, wait for it to be ready."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, List, Optional

from .installer import InstallError, annotate, effective_precision, program_env
from .platform_plan import Plan, detect_plan, recommended_staged
from .settings import Settings

PORTS = range(23765, 23785)  # the service takes the next free port from 23765 up to 23784


class ServiceError(RuntimeError):
    pass


def _get_json(url: str, timeout: float = 3.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def find_service(ports: Iterable[int] = PORTS, host: str = "127.0.0.1") -> Optional[str]:
    """Base URL of a running acemusic service (`/api/identity`), or None."""
    for port in ports:
        base = f"http://{host}:{port}"
        try:
            if _get_json(base + "/api/identity", 1.0).get("service") == "acemusic":
                return base
        except (OSError, ValueError):
            continue
    return None


def _service_log_tail(lines: int = 40) -> List[str]:
    """The last lines of the log `acemusic service start` writes (`$XDG_CONFIG_HOME/acemusic/service.log`)."""
    root = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    try:
        text = (Path(root) / "acemusic" / "service.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


def startup_error(base: str, log_lines: Optional[List[str]] = None) -> str:
    """Why the service says readiness 'failed': a model's own `error` in /api/startup, else the log's last ERROR line."""
    reasons: List[str] = []
    try:
        for model in _get_json(base + "/api/startup", 5.0).get("models", []):
            if model.get("status") == "failed" and model.get("error"):
                reasons.append(f"{model.get('name', 'model')}: {model['error']}")
    except (OSError, ValueError):
        pass
    if not reasons:
        errors = [ln for ln in (log_lines if log_lines is not None else _service_log_tail()) if "ERROR" in ln]
        if errors:
            reasons.append(errors[-1].split("|", 3)[-1].strip())
    return "; ".join(reasons)


def bits_for(precision: str) -> Optional[str]:
    return {"int4": "4", "int8": "8", "bf16": "16"}.get(precision)


def build_service_args(settings: Settings, plan: Plan) -> List[str]:
    """The flags of `acemusic service start` for these settings on this machine."""
    args: List[str] = ["--models", str(settings.models_path()), "--out", str(settings.out_path())]
    if settings.port:
        args += ["--port", str(settings.port)]

    # Backends: the user's choice wins, then the plan's, then upstream's own pick.
    backend = settings.backend if settings.backend != "auto" else None
    lm_backend = settings.lm_backend if settings.lm_backend != "auto" else None
    plan_args = list(plan.service_args)
    if backend is None and "--backend" in plan_args:
        backend = plan_args[plan_args.index("--backend") + 1]
    if lm_backend is None and "--lm-backend" in plan_args:
        lm_backend = plan_args[plan_args.index("--lm-backend") + 1]
    if backend:
        args += ["--backend", backend]
    if lm_backend:
        args += ["--lm-backend", lm_backend]
    # Devices the plan names (the CPU baseline) hold only for the runtime the plan itself chose.
    for flag, owner in (("--lm-device", "--lm-backend"), ("--audio-device", "--backend")):
        if flag in plan_args and owner in plan_args:
            planned = plan_args[plan_args.index(owner) + 1]
            if planned == (lm_backend if owner == "--lm-backend" else backend):
                args += [flag, plan_args[plan_args.index(flag) + 1]]

    # Precision: MLX/C++ take --bits; the vLLM family takes --precision; the Transformers baseline
    # reads the bf16 checkpoint in `lm/` and takes neither.
    precision = effective_precision(settings, plan)
    if precision != "auto" and lm_backend != "transformers":
        if plan.runtime == "mlx" or backend == "mlx" or lm_backend in ("mlx", "cpp"):
            bits = bits_for(precision)
            if bits is None:
                raise ServiceError(f"{precision} is not available on this runtime (use int4, int8 or bf16)")
            args += ["--bits", bits]
        else:
            args += ["--precision", precision]

    staged = {"on": True, "off": False}.get(settings.staged)
    if staged is None:
        staged = recommended_staged(plan)
    if staged:
        args.append("--staged")
    return args


class ServiceManager:
    def __init__(self, settings: Settings, plan: Optional[Plan] = None, ports: Iterable[int] = PORTS):
        self.settings = settings
        self.plan = annotate(plan or detect_plan(), settings)
        self.ports = list(ports)

    @property
    def startup_timeout(self) -> int:
        """Seconds to wait for the models: the setting when set, else the plan's own (the CPU baseline loads slowly), else 900."""
        return self.settings.startup_timeout or self.plan.startup_timeout or 900

    def base_url(self) -> Optional[str]:
        return find_service(self.ports)

    def info(self) -> Optional[dict]:
        base = self.base_url()
        if not base:
            return None
        try:
            return _get_json(base + "/api/info", 5.0)
        except (OSError, ValueError):
            return None

    def status(self) -> str:
        info = self.info()
        if info is None:
            return "stopped"
        return info.get("readiness", "unknown")  # warming | ready | failed | cold

    def start(self, log: Callable[[str], None] = lambda _: None) -> str:
        existing = self.base_url()
        if existing:
            return existing
        binary = self.settings.binary()
        if not binary.is_file():
            raise ServiceError("acemusic is not installed; run the install step first")
        self.settings.out_path().mkdir(parents=True, exist_ok=True)
        argv = [str(binary), "service", "start", "--json", "--quiet"] + build_service_args(self.settings, self.plan)
        log("$ " + " ".join(argv))
        try:
            # `service start` detaches the service and waits for the models; it can take minutes.
            done = subprocess.run(
                argv, env=program_env(self.settings, self.plan), capture_output=True, text=True,
                timeout=self.startup_timeout,
            )
        except subprocess.TimeoutExpired as e:
            raise ServiceError(f"the models were not ready after {self.startup_timeout} s") from e
        if done.returncode != 0:
            raise ServiceError((done.stderr or done.stdout).strip() or f"acemusic service start exited with {done.returncode}")
        return self.wait_ready(log=log)

    def wait_ready(self, timeout: Optional[float] = None, log: Callable[[str], None] = lambda _: None) -> str:
        deadline = time.monotonic() + (timeout if timeout is not None else self.startup_timeout)
        while time.monotonic() < deadline:
            base = self.base_url()
            if base:
                try:
                    info = _get_json(base + "/api/info", 5.0)
                except (OSError, ValueError):
                    info = {}
                if info.get("readiness") == "ready":
                    return base
                if info.get("readiness") == "failed":
                    why = startup_error(base)
                    raise ServiceError(
                        "the models failed to load" + (f": {why}" if why else " (see /api/startup and the service log)")
                    )
            time.sleep(1.0)
        raise ServiceError("the service did not become ready in time")

    def ensure_running(self, log: Callable[[str], None] = lambda _: None) -> str:
        base = self.base_url()
        if base:
            return self.wait_ready(log=log) if self.status() != "ready" else base
        if not self.settings.auto_start:
            raise ServiceError("the service is not running (auto-start is off); press Start")
        return self.start(log)

    def stop(self, wait: float = 30.0) -> bool:
        base = self.base_url()
        if not base:
            return False
        try:
            req = urllib.request.Request(base + "/api/shutdown", data=b"{}", method="POST")
            urllib.request.urlopen(req, timeout=10).read()
        except (OSError, ValueError):
            pass
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            if self.base_url() is None:
                return True
            time.sleep(0.5)
        # Last resort: the program's own command.
        if self.settings.binary().is_file():
            subprocess.run([str(self.settings.binary()), "service", "stop"], capture_output=True, timeout=60,
                           env=program_env(self.settings, self.plan))
        return self.base_url() is None
