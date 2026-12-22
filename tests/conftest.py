"""Shared fixtures. Every test is isolated from this PC:

- promptpix.ENV_FILE points into tmp_path, so the real .env is never written;
- SD_* / INPUT_DIR / OUTPUT_DIR point into tmp_path;
- no external tool runs (devices._run is faked, the registry is skipped);
- no network (requests.get / head in installer raise);
- sd-cli never runs (tests that edit use the `sd_runs` fixture).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

import devices    # noqa: E402
import installer  # noqa: E402
import promptpix    # noqa: E402

REAL_ENV_FILE = PROJECT / ".env"
REAL_DEVICES_RUN = devices._run  # before `isolate` replaces it
ENV_KEYS = ("SD_CLI", "SD_CLI_GPU", "SD_MODELS", "SD_DEVICE", "SD_THREADS",
            "GITHUB_TOKEN",
            "INPUT_DIR", "OUTPUT_DIR")


def clear_device_caches():
    for f in (devices.list_devices, devices._vulkan_types,
              devices._vram_table):
        f.cache_clear()
    devices._blocked.clear()


class BlockedError(OSError):
    """What Windows raises when a policy blocks a program (WinError 4551).
    The class attribute also works where OSError has no winerror."""
    winerror = 4551


class FakeTools:
    """Stands in for devices._run: output per program (cmd[0])."""

    def __init__(self):
        self.outputs = {}
        self.calls = []
        self.blocked = set()

    def __call__(self, cmd, timeout=60):
        self.calls.append(list(cmd))
        if str(cmd[0]) in self.blocked:
            devices._blocked.add(str(cmd[0]))  # as the real _run does
            return ""
        return self.outputs.get(str(cmd[0]), "")

    def set(self, program, output):
        self.outputs[str(program)] = output

    def block(self, program):
        """Windows refuses to start this program (a policy blocks it)."""
        self.blocked.add(str(program))


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    # .env: never the real one
    monkeypatch.setattr(promptpix, "ENV_FILE", tmp_path / "test.env")
    # paths: an empty, broken setup unless a test builds one
    for key in ENV_KEYS:
        monkeypatch.setenv(key, "")  # also restores what init writes
    monkeypatch.setenv("SD_CLI", str(tmp_path / "none" / "sd-cli.exe"))
    monkeypatch.setenv("SD_MODELS", str(tmp_path / "none-models"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("SD_DEVICE", "auto")
    promptpix.load_config()
    # no external programs, no registry, no network, no terminal
    tools = FakeTools()
    monkeypatch.setattr(devices, "_run", tools)
    monkeypatch.setattr(devices, "_registry_vram", lambda: {})
    clear_device_caches()

    def no_network(*a, **k):
        raise AssertionError("test tried to use the network")
    monkeypatch.setattr(installer.requests, "get", no_network)
    monkeypatch.setattr(installer.requests, "head", no_network)
    monkeypatch.setattr(promptpix, "stdin_is_terminal", lambda: False)
    yield tools
    clear_device_caches()
    monkeypatch.undo()
    promptpix.load_config()  # back to the configuration of this PC


@pytest.fixture
def tools(isolate):
    """The FakeTools behind devices._run, to set program output."""
    return isolate


@pytest.fixture
def terminal(monkeypatch):
    """Pretend a person is at the terminal, so questions are asked."""
    monkeypatch.setattr(promptpix, "stdin_is_terminal", lambda: True)


@pytest.fixture
def ready(tmp_path, monkeypatch):
    """A complete setup: a (fake) CPU sd-cli and the three model files."""
    cli = tmp_path / "sd" / "sd-cli.exe"
    cli.parent.mkdir()
    cli.write_text("fake")
    models = tmp_path / "models"
    models.mkdir()
    for name in installer.MODEL_FILES:
        (models / name).write_text("fake")
    monkeypatch.setenv("SD_CLI", str(cli))
    monkeypatch.setenv("SD_MODELS", str(models))
    promptpix.load_config()
    return {"cli": cli, "models": models}


@pytest.fixture
def gpu_cli(tmp_path, monkeypatch):
    """A (fake) GPU build of sd-cli, set as SD_CLI_GPU."""
    cli = tmp_path / "sd-gpu" / "sd-cli.exe"
    cli.parent.mkdir()
    cli.write_text("fake")
    monkeypatch.setenv("SD_CLI_GPU", str(cli))
    promptpix.load_config()
    return cli


class SdRuns:
    """Records sd-cli runs instead of running it. fail_on_gpu makes every
    GPU run fail like a crashed sd-cli would."""

    def __init__(self):
        self.devices = []
        self.cli = []
        self.fail_on_gpu = False


@pytest.fixture
def sd_runs(monkeypatch):
    runs = SdRuns()

    def fake_run(self, refs, size, prompt, out_path, steps, seed,
                 restore_to):
        runs.devices.append(self.device.name if self.device else "CPU")
        runs.cli.append(self.device.cli if self.device
                        else promptpix.cpu_command()[0])
        if self.device and runs.fail_on_gpu:
            raise subprocess.CalledProcessError(1, "sd-cli")
        Path(out_path).write_bytes(b"png")

    monkeypatch.setattr(promptpix.Runner, "_run", fake_run)
    return runs


@pytest.fixture
def photo(tmp_path):
    """A small real JPEG to edit."""
    from PIL import Image
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (100, 60), "white").save(path)
    return path


@pytest.fixture
def invoke():
    """Run the CLI: invoke(["edit args"...], input="answers\\n")."""
    def run(args, input=None):
        return CliRunner().invoke(promptpix.main, args, input=input)
    return run


def pytest_sessionfinish(session, exitstatus):
    # last line of defence: fail loudly if any test touched the real .env
    if REAL_ENV_FILE.exists() and os.environ.get("_ENV_MTIME"):
        if str(REAL_ENV_FILE.stat().st_mtime) != os.environ["_ENV_MTIME"]:
            session.exitstatus = 1
            print("\nERROR: the real .env was modified during the tests")


def pytest_sessionstart(session):
    if REAL_ENV_FILE.exists():
        os.environ["_ENV_MTIME"] = str(REAL_ENV_FILE.stat().st_mtime)
