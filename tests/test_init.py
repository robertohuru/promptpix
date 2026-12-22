"""The init command and the missing-setup question in edit. Downloads are
faked; the real .env is never written (see conftest.isolate)."""
import os
from pathlib import Path

import pytest

import devices
import installer
import imagetool


class Versions:
    """Fake release info: the latest commit and what sd-cli reports."""
    latest = "abc1234"
    installed = "abc1234"


@pytest.fixture
def versions(monkeypatch):
    v = Versions()
    monkeypatch.setattr(installer, "latest_commit", lambda: v.latest)
    monkeypatch.setattr(installer, "installed_commit",
                        lambda exe: v.installed)
    return v


@pytest.fixture
def installs(monkeypatch, versions):
    """Fake installer: records what init installs and creates the files."""
    calls = []

    def fake_build(kind, target):
        calls.append(("build", kind, target))
        target.mkdir(parents=True, exist_ok=True)
        (target / "sd-cli.exe").write_text("fake")
        return target / "sd-cli.exe"

    def fake_models(models_dir):
        calls.append(("models", models_dir))
        models_dir.mkdir(parents=True, exist_ok=True)
        for name in installer.MODEL_FILES:
            (models_dir / name).write_text("fake")

    monkeypatch.setattr(installer, "install_build", fake_build)
    monkeypatch.setattr(installer, "install_models", fake_models)
    return calls


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(devices, "dedicated_gpu", lambda: None)


@pytest.fixture
def env_file():
    imagetool.ENV_FILE.write_text("# test .env\nDB_PASSWORD=keep-me\n")
    return imagetool.ENV_FILE


def env_values(path):
    lines = path.read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line)


def test_env_file_is_never_the_real_one():
    assert imagetool.ENV_FILE.name == "test.env"
    assert imagetool.ENV_FILE.parent != imagetool.PROJECT


# ---- init on its own --------------------------------------------------------

def test_complete_setup_changes_nothing(invoke, ready, installs, no_gpu,
                                        env_file):
    before = env_file.read_text()
    result = invoke(["init", "-y"])
    assert result.exit_code == 0, result.output
    assert "already installed" in result.output
    assert [c[0] for c in installs] == ["models"]  # a no-op: files exist
    assert env_file.read_text() == before


def test_init_installs_and_saves(invoke, installs, no_gpu, env_file,
                                 tmp_path):
    sd_dir, models = tmp_path / "tools" / "sd", tmp_path / "m"
    result = invoke(["init", "-y", "--sd-dir", str(sd_dir),
                     "--models-dir", str(models)])
    assert result.exit_code == 0, result.output
    assert installs == [("build", "cpu", sd_dir), ("models", models)]
    values = env_values(env_file)
    assert values["SD_CLI"] == str(sd_dir / "sd-cli.exe")
    assert values["SD_MODELS"] == str(models)
    assert values["DB_PASSWORD"] == "keep-me"        # other lines kept
    assert "SD_CLI_GPU" not in values
    # the running process uses the new paths at once
    assert imagetool.SD_CLI == str(sd_dir / "sd-cli.exe")
    assert imagetool.missing_setup() == []


def test_init_creates_env_file_when_missing(invoke, installs, no_gpu,
                                            tmp_path):
    assert not imagetool.ENV_FILE.exists()
    invoke(["init", "-y", "--sd-dir", str(tmp_path / "sd"),
            "--models-dir", str(tmp_path / "m")])
    assert "SD_CLI" in env_values(imagetool.ENV_FILE)


def test_init_twice_installs_once(invoke, installs, no_gpu, env_file,
                                  tmp_path):
    args = ["init", "-y", "--sd-dir", str(tmp_path / "sd"),
            "--models-dir", str(tmp_path / "m")]
    invoke(args)
    first = env_file.read_text()
    installs.clear()
    result = invoke(args)
    assert result.exit_code == 0, result.output
    assert [c[0] for c in installs] == ["models"]  # no new build
    assert env_file.read_text() == first


def test_init_asks_for_folders(invoke, installs, no_gpu, env_file,
                               tmp_path, terminal):
    sd_dir, models = tmp_path / "asked-sd", tmp_path / "asked-m"
    result = invoke(["init"], input=f"{sd_dir}\n{models}\ny\n")
    assert result.exit_code == 0, result.output
    assert "Install sd-cli into" in result.output
    assert "Folder for the model files" in result.output
    assert installs == [("build", "cpu", sd_dir), ("models", models)]
    assert env_values(env_file)["SD_MODELS"] == str(models)


def test_declining_save_keeps_env_but_uses_paths(invoke, installs, no_gpu,
                                                 env_file, tmp_path,
                                                 terminal):
    before = env_file.read_text()
    result = invoke(["init", "--sd-dir", str(tmp_path / "sd"),
                     "--models-dir", str(tmp_path / "m")], input="n\n")
    assert result.exit_code == 0, result.output
    assert env_file.read_text() == before
    assert imagetool.SD_CLI == str(tmp_path / "sd" / "sd-cli.exe")


# ---- GPU builds -------------------------------------------------------------

def test_no_dedicated_gpu_no_gpu_build(invoke, ready, installs, no_gpu):
    result = invoke(["init", "-y"])
    assert "No dedicated GPU found" in result.output
    assert not [c for c in installs if c[0] == "build"]


@pytest.mark.parametrize("answer, built", [("y", True), ("n", False)])
def test_dedicated_gpu_is_offered(invoke, ready, installs, env_file,
                                  monkeypatch, terminal, answer, built):
    monkeypatch.setattr(devices, "dedicated_gpu",
                        lambda: ("cuda", "NVIDIA GeForce RTX 3060"))
    result = invoke(["init"], input=f"{answer}\ny\n")
    assert result.exit_code == 0, result.output
    assert "Found NVIDIA GeForce RTX 3060" in result.output
    gpu_dir = ready["cli"].parent.parent / "sd-cuda"
    assert (("build", "cuda", gpu_dir) in installs) is built
    assert ("SD_CLI_GPU" in env_values(env_file)) is built


def test_dedicated_gpu_with_yes_downloads(invoke, ready, installs,
                                          monkeypatch):
    monkeypatch.setattr(devices, "dedicated_gpu",
                        lambda: ("vulkan", "AMD Radeon RX 7800 XT"))
    invoke(["init", "-y"])
    assert installs[0][:2] == ("build", "vulkan")


def test_gpu_build_already_set_up(invoke, ready, gpu_cli, installs,
                                  monkeypatch):
    monkeypatch.setattr(devices, "dedicated_gpu",
                        lambda: ("cuda", "NVIDIA GeForce RTX 3060"))
    result = invoke(["init", "-y"])
    assert f"already installed: {gpu_cli}" in result.output
    assert not [c for c in installs if c[0] == "build"]


@pytest.mark.parametrize("option, built", [("vulkan", "vulkan"),
                                           ("cuda", "cuda"),
                                           ("none", None)])
def test_gpu_option(invoke, ready, installs, monkeypatch, option, built):
    monkeypatch.setattr(devices, "dedicated_gpu",
                        lambda: ("cuda", "NVIDIA GeForce RTX 3060"))
    invoke(["init", "-y", "--gpu", option])
    builds = [c[1] for c in installs if c[0] == "build"]
    assert builds == ([built] if built else [])
    if built:
        assert imagetool.SD_CLI_GPU.endswith(
            os.path.join(f"sd-{built}", "sd-cli.exe"))


# ---- edit with a missing setup ---------------------------------------------

@pytest.fixture
def broken(sd_runs):
    """isolate's default: SD_CLI and SD_MODELS point at nothing."""
    assert imagetool.missing_setup()
    return sd_runs


def test_missing_setup_lists_everything(broken):
    missing = imagetool.missing_setup()
    assert len(missing) == 4                       # sd-cli + 3 models
    assert missing[0].startswith("sd-cli")


def test_missing_setup_without_terminal(invoke, broken, installs, photo):
    result = invoke(["fix", "-i", str(photo)])
    assert result.exit_code == 1
    assert "Run `python imagetool.py init`" in result.output
    assert installs == [] and broken.devices == []


def test_missing_setup_declined(invoke, broken, installs, photo, terminal):
    result = invoke(["fix", "-i", str(photo)], input="n\n")
    assert result.exit_code == 1
    assert "Download them now" in result.output
    assert installs == [] and broken.devices == []


def test_missing_setup_accepted_runs_init_then_edits(
        invoke, broken, installs, no_gpu, env_file, photo, tmp_path,
        terminal):
    sd_dir, models = tmp_path / "t" / "sd", tmp_path / "m"
    answers = f"y\n{sd_dir}\n{models}\ny\n"   # download, 2 folders, save
    result = invoke(["fix", "-i", str(photo), "-o",
                     str(tmp_path / "o.png")], input=answers)
    assert result.exit_code == 0, result.output
    assert installs == [("build", "cpu", sd_dir), ("models", models)]
    assert broken.devices == ["CPU"]
    assert broken.cli == [str(sd_dir / "sd-cli.exe")]   # the new sd-cli
    assert env_values(env_file)["SD_CLI"] == str(sd_dir / "sd-cli.exe")


def test_ready_setup_asks_nothing(invoke, ready, sd_runs, installs, photo,
                                  terminal, tmp_path):
    result = invoke(["fix", "-i", str(photo), "-o",
                     str(tmp_path / "o.png")], input="")
    assert result.exit_code == 0, result.output
    assert "Download them now" not in result.output
    assert installs == []


def test_empty_env_values_mean_project_defaults(monkeypatch):
    monkeypatch.setenv("SD_CLI", "")
    monkeypatch.setenv("SD_MODELS", "")
    imagetool.load_config()
    assert imagetool.SD_CLI == str(imagetool.DEFAULT_SD_CLI)
    assert imagetool.MODELS == imagetool.DEFAULT_MODELS


# ---- versions and --update --------------------------------------------------

@pytest.fixture
def updates(monkeypatch):
    calls = []

    def fake_update(kind, exe):
        calls.append((kind, exe))
        return exe, exe.parent.with_name(exe.parent.name + ".old1234")
    monkeypatch.setattr(installer, "update_build", fake_update)
    monkeypatch.setattr(installer, "build_kind", lambda folder: "cpu")
    return calls


def test_up_to_date_build_says_nothing_more(invoke, ready, installs,
                                            no_gpu, versions, updates):
    result = invoke(["init", "-y"])
    assert "(abc1234)" in result.output
    assert "newer release" not in result.output
    assert updates == []


def test_outdated_build_is_reported_not_replaced(invoke, ready, installs,
                                                 no_gpu, versions, updates):
    versions.installed = "96eeca1"
    result = invoke(["init", "-y"])
    assert "a newer release is out (abc1234)" in result.output
    assert "init --update" in result.output
    assert updates == []


def test_update_replaces_outdated_build(invoke, ready, installs, no_gpu,
                                        versions, updates):
    versions.installed = "96eeca1"
    result = invoke(["init", "-y", "--update"])
    assert result.exit_code == 0, result.output
    assert updates == [("cpu", ready["cli"])]
    assert "updated 96eeca1 -> abc1234" in result.output


def test_update_also_updates_gpu_build(invoke, ready, gpu_cli, installs,
                                       versions, updates, monkeypatch):
    monkeypatch.setattr(devices, "dedicated_gpu",
                        lambda: ("cuda", "NVIDIA GeForce RTX 3060"))
    versions.installed = "96eeca1"
    invoke(["init", "-y", "--update"])
    assert [exe for _, exe in updates] == [ready["cli"], gpu_cli]


def test_update_long_hash_matches_short(invoke, ready, installs, no_gpu,
                                        versions, updates):
    versions.installed = "abc1234def5678"
    invoke(["init", "-y", "--update"])
    assert updates == []


def test_update_offline(invoke, ready, installs, no_gpu, versions,
                        updates):
    versions.latest = None
    result = invoke(["init", "-y", "--update"])
    assert result.exit_code == 0, result.output
    assert "couldn't check GitHub" in result.output
    assert updates == []


def test_offline_init_without_update_is_quiet(invoke, ready, installs,
                                              no_gpu, versions):
    versions.latest = None
    result = invoke(["init", "-y"])
    assert result.exit_code == 0
    assert "GitHub" not in result.output


def test_relative_env_paths_are_not_rewritten(invoke, ready, installs,
                                              no_gpu, env_file, tmp_path,
                                              monkeypatch):
    monkeypatch.setattr(imagetool, "PROJECT", tmp_path)
    monkeypatch.setenv("SD_MODELS", "models")    # = tmp_path / "models"
    imagetool.load_config()
    assert imagetool.MODELS == ready["models"]
    before = env_file.read_text()
    invoke(["init", "-y"])
    assert env_file.read_text() == before   # same folder: not rewritten
