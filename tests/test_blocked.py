"""Windows refusing to run sd-cli (Smart App Control, WDAC, AppLocker):
a clear message instead of a traceback, in edits and in --list-devices."""
import subprocess
import types

import pytest
from PIL import Image

import devices
import promptpix
from conftest import REAL_DEVICES_RUN, BlockedError

DLL_BLOCKED = 0xC0000428  # STATUS_INVALID_IMAGE_HASH


class FakeSdCli:
    """Stands in for subprocess.run in promptpix: records the calls and
    fails the way Windows does."""

    def __init__(self, error):
        self.error = error
        self.calls = 0

    def __call__(self, cmd, **kwargs):
        self.calls += 1
        raise self.error(cmd)


def start_blocked(cmd):
    return BlockedError(13, "An Application Control policy has blocked "
                            "this file", cmd[0])


def dll_blocked(cmd):
    return subprocess.CalledProcessError(DLL_BLOCKED, cmd)


@pytest.fixture
def sd_cli(monkeypatch):
    def install(error):
        fake = FakeSdCli(error)
        monkeypatch.setattr(promptpix.subprocess, "run", fake)
        return fake
    return install


@pytest.fixture
def folder(tmp_path):
    src = tmp_path / "photos"
    src.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        Image.new("RGB", (64, 48), "white").save(src / name)
    return src


# ---- devices._run -----------------------------------------------------------

def run_real(monkeypatch, result):
    """Call the real devices._run with subprocess.run faked."""
    def fake(cmd, **kwargs):
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr(devices.subprocess, "run", fake)
    return REAL_DEVICES_RUN(["C:/sd/sd-cli.exe", "--list-devices"])


def test_run_notes_a_program_windows_blocked(monkeypatch):
    assert run_real(monkeypatch, BlockedError(13, "blocked")) == ""
    assert devices.was_blocked("C:/sd/sd-cli.exe")


def test_run_notes_a_blocked_dll(monkeypatch):
    done = types.SimpleNamespace(returncode=DLL_BLOCKED, stdout="",
                                 stderr="")
    run_real(monkeypatch, done)
    assert devices.was_blocked("C:/sd/sd-cli.exe")


@pytest.mark.parametrize("error", [FileNotFoundError(2, "missing"),
                                   PermissionError(13, "denied")])
def test_run_other_errors_are_not_a_block(monkeypatch, error):
    assert run_real(monkeypatch, error) == ""
    assert not devices.was_blocked("C:/sd/sd-cli.exe")


def test_is_blocked_error():
    assert devices.is_blocked_error(BlockedError(13, "blocked"))
    assert not devices.is_blocked_error(OSError(2, "missing"))


# ---- --list-devices ---------------------------------------------------------

def test_list_devices_explains_a_block(invoke, ready, tools):
    tools.block(ready["cli"])
    result = invoke(["--list-devices"])
    assert result.exit_code == 0, result.output
    assert "Windows blocked sd-cli.exe" in result.output
    assert str(ready["cli"].parent) in result.output
    assert "could not list devices" not in result.output


def test_list_devices_silent_cli_is_not_called_blocked(invoke, ready):
    result = invoke(["--list-devices"])
    assert "could not list devices" in result.output
    assert "Windows blocked" not in result.output


# ---- edit ----------------------------------------------------------------

def test_edit_explains_a_blocked_sd_cli(invoke, ready, sd_cli, photo,
                                        tmp_path):
    sd_cli(start_blocked)
    result = invoke(["fix it", "-i", str(photo), "-o",
                     str(tmp_path / "o.png"), "-y"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # no traceback
    assert "Windows blocked sd-cli.exe from running" in result.output
    assert f"Program: {ready['cli']}" in result.output
    assert "Smart App Control" in result.output


def test_edit_explains_a_blocked_dll(invoke, ready, sd_cli, photo, tmp_path):
    sd_cli(dll_blocked)
    result = invoke(["fix it", "-i", str(photo), "-o",
                     str(tmp_path / "o.png"), "-y"])
    assert result.exit_code == 1
    assert "Windows blocked a DLL that sd-cli.exe loads" in result.output


def test_batch_stops_at_the_first_block(invoke, ready, sd_cli, folder,
                                        tmp_path):
    fake = sd_cli(start_blocked)
    result = invoke(["fix it", "-i", str(folder), "-o",
                     str(tmp_path / "out"), "-y"])
    assert result.exit_code == 1
    assert fake.calls == 1  # not once per image
    assert "FAILED" not in result.output
    assert result.output.count("Windows blocked") == 1


def test_other_start_errors_are_unchanged(invoke, ready, sd_cli, photo,
                                          tmp_path):
    sd_cli(lambda cmd: FileNotFoundError(2, "not found", cmd[0]))
    result = invoke(["fix it", "-i", str(photo), "-o",
                     str(tmp_path / "o.png"), "-y"])
    assert isinstance(result.exception, FileNotFoundError)
    assert "Windows blocked" not in result.output


def test_ordinary_sd_cli_failure_is_unchanged(invoke, ready, sd_cli, photo,
                                              tmp_path):
    sd_cli(lambda cmd: subprocess.CalledProcessError(1, cmd))
    result = invoke(["fix it", "-i", str(photo), "-o",
                     str(tmp_path / "o.png"), "-y"])
    assert isinstance(result.exception, subprocess.CalledProcessError)
    assert "Windows blocked" not in result.output
