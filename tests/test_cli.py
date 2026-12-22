"""The edit command: device choice, fallback, questions, routing, outputs."""
from pathlib import Path

import click
import pytest

import promptpix

STRONG = "CUDA0\tNVIDIA GeForce RTX 3060\n"
WEAK = "CUDA0\tNVIDIA GeForce RTX 3050\n"
IRIS = "Vulkan0\tIntel(R) Iris(R) Xe Graphics\n"
SMI = "NVIDIA GeForce RTX 3060, 12288\nNVIDIA GeForce RTX 3050, 4096\n"


@pytest.fixture
def gpus(tools, ready, gpu_cli):
    """Set what the GPU build of sd-cli lists: gpus("CUDA0\\t...")."""
    tools.set("nvidia-smi", SMI)

    def set_listing(listing):
        tools.set(gpu_cli, "CPU\ti7\n" + listing)
    return set_listing


def edit_args(photo, tmp_path, *extra):
    return ["fix it", "-i", str(photo), "-o", str(tmp_path / "o.png"),
            *extra]


# ---- routing ----------------------------------------------------------------

def test_plain_prompt_goes_to_edit(invoke, ready, sd_runs, photo, tmp_path):
    result = invoke(edit_args(photo, tmp_path, "-y"))
    assert result.exit_code == 0, result.output
    assert sd_runs.devices == ["CPU"]


def test_explicit_edit_command(invoke, ready, sd_runs, photo, tmp_path):
    result = invoke(["edit", *edit_args(photo, tmp_path, "-y")])
    assert result.exit_code == 0, result.output


def test_help_is_edit_help_and_mentions_init(invoke):
    result = invoke(["-h"])
    assert result.exit_code == 0
    assert "edit [OPTIONS] [PROMPT]" in result.output
    assert "init" in result.output


def test_init_help(invoke):
    result = invoke(["init", "-h"])
    assert result.exit_code == 0
    assert "--models-dir" in result.output


# ---- device choice ----------------------------------------------------------

@pytest.mark.parametrize("listing, device, expected", [
    (STRONG, "auto", "CUDA0"),       # capable GPU: used automatically
    (STRONG, "cpu", "CPU"),          # unless the user says cpu
    (STRONG, "cuda0", "CUDA0"),      # device names are case-insensitive
    (WEAK, "auto", "CPU"),           # 4 GB: not used automatically (-y)
    (WEAK, "gpu", "CUDA0"),          # but gpu forces it
    (IRIS, "auto", "CPU"),           # integrated: CPU
    (IRIS, "vulkan0", "Vulkan0"),    # unless named
    ("", "auto", "CPU"),             # no GPU at all
])
def test_device_choice(invoke, gpus, sd_runs, photo, tmp_path, listing,
                       device, expected):
    gpus(listing)
    result = invoke(edit_args(photo, tmp_path, "-y", "-d", device))
    assert result.exit_code == 0, result.output
    assert sd_runs.devices == [expected]


def test_sd_device_env_sets_default(invoke, gpus, sd_runs, photo, tmp_path,
                                    monkeypatch):
    gpus(STRONG)
    monkeypatch.setenv("SD_DEVICE", "cpu")
    invoke(edit_args(photo, tmp_path, "-y"))
    assert sd_runs.devices == ["CPU"]


def test_forced_gpu_warns_about_weak_gpu(invoke, gpus, sd_runs, photo,
                                         tmp_path):
    gpus(WEAK)
    result = invoke(edit_args(photo, tmp_path, "-y", "-d", "gpu"))
    assert "Warning" in result.output and "4.0 GB VRAM" in result.output


def test_unknown_device_name(invoke, gpus, sd_runs, photo, tmp_path):
    gpus(STRONG)
    result = invoke(edit_args(photo, tmp_path, "-y", "-d", "vulkan7"))
    assert result.exit_code == 2
    assert "available: cpu, CUDA0" in result.output
    assert sd_runs.devices == []


def test_gpu_without_gpu_build(invoke, ready, sd_runs, photo, tmp_path,
                               tools):
    tools.set(ready["cli"], "CPU\ti7\n")  # this PC: CPU build only
    result = invoke(edit_args(photo, tmp_path, "-y", "-d", "gpu"))
    assert result.exit_code == 2
    assert "SD_CLI_GPU" in result.output
    assert sd_runs.devices == []


@pytest.mark.parametrize("answer, expected", [("y", "Vulkan0"),
                                              ("n", "CPU")])
def test_weak_gpu_question(invoke, gpus, sd_runs, photo, tmp_path,
                           terminal, answer, expected):
    gpus(IRIS)
    result = invoke(edit_args(photo, tmp_path), input=f"{answer}\n")
    assert "Use it anyway?" in result.output
    assert sd_runs.devices == [expected]


def test_strong_gpu_needs_no_question(invoke, gpus, sd_runs, photo,
                                      tmp_path, terminal):
    gpus(STRONG)
    result = invoke(edit_args(photo, tmp_path), input="")
    assert "Use it anyway?" not in result.output
    assert sd_runs.devices == ["CUDA0"]


# ---- fallback ---------------------------------------------------------------

def test_auto_gpu_failure_falls_back_to_cpu(invoke, gpus, sd_runs, photo,
                                            tmp_path):
    gpus(STRONG)
    sd_runs.fail_on_gpu = True
    result = invoke(edit_args(photo, tmp_path, "-y"))
    assert result.exit_code == 0, result.output
    assert sd_runs.devices == ["CUDA0", "CPU"]
    assert "using the CPU from now on" in result.output


def test_fallback_sticks_for_the_rest_of_a_batch(invoke, gpus, sd_runs,
                                                 tmp_path):
    from PIL import Image
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        Image.new("RGB", (32, 32)).save(folder / name)
    gpus(STRONG)
    sd_runs.fail_on_gpu = True
    result = invoke(["fix", "-i", str(folder), "-y"])
    assert result.exit_code == 0, result.output
    assert sd_runs.devices == ["CUDA0", "CPU", "CPU", "CPU"]


def test_chosen_gpu_failure_is_an_error(invoke, gpus, sd_runs, photo,
                                        tmp_path):
    gpus(STRONG)
    sd_runs.fail_on_gpu = True
    result = invoke(edit_args(photo, tmp_path, "-y", "-d", "cuda0"))
    assert result.exit_code != 0
    assert sd_runs.devices == ["CUDA0"]


# ---- CPU command ------------------------------------------------------------

def test_cpu_uses_gpu_build_when_cpu_build_missing(gpu_cli):
    # isolate's default SD_CLI does not exist
    assert promptpix.cpu_command() == [str(gpu_cli), "--backend", "CPU"]


def test_cpu_command_without_any_build():
    with pytest.raises(click.ClickException, match="promptpix.py init"):
        promptpix.cpu_command()


# ---- questions --------------------------------------------------------------

def test_missing_prompt_is_asked(invoke, ready, sd_runs, photo, tmp_path,
                                 terminal):
    result = invoke(["-i", str(photo), "-o", str(tmp_path / "o.png")],
                    input="make it red\n")
    assert result.exit_code == 0, result.output
    assert "What should change" in result.output
    assert sd_runs.devices == ["CPU"]


def test_missing_prompt_without_terminal(invoke, ready, sd_runs, photo):
    result = invoke(["-i", str(photo)])
    assert result.exit_code == 2
    assert "Missing argument 'PROMPT'" in result.output


@pytest.fixture
def folder(tmp_path):
    from PIL import Image
    path = tmp_path / "in"
    path.mkdir()
    for name in ("a.jpg", "b.png"):
        Image.new("RGB", (32, 32)).save(path / name)
    (path / "notes.txt").write_text("not an image")
    return path


def test_batch_is_confirmed(invoke, ready, sd_runs, folder, terminal):
    result = invoke(["fix", "-i", str(folder)], input="n\n")
    assert "Apply \"fix\" to 2 images?" in result.output
    assert sd_runs.devices == []


def test_batch_with_yes_asks_nothing(invoke, ready, sd_runs, folder,
                                     tmp_path):
    result = invoke(["fix", "-i", str(folder), "-y"])
    assert result.exit_code == 0, result.output
    assert sd_runs.devices == ["CPU", "CPU"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == \
        ["a_edited.png", "b_edited.png"]


def test_batch_resumes_and_overwrite_redoes(invoke, ready, sd_runs, folder,
                                            tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "a_edited.png").write_bytes(b"done")
    invoke(["fix", "-i", str(folder), "-y"])
    assert sd_runs.devices == ["CPU"]          # only b
    invoke(["fix", "-i", str(folder), "-y", "--overwrite"])
    assert sd_runs.devices == ["CPU"] * 3      # then a and b again


# ---- output paths ----------------------------------------------------------

def test_output_file(tmp_path):
    default = tmp_path / "default"
    existing = tmp_path / "existing"
    existing.mkdir()
    name = "x_edited.png"
    assert promptpix.output_file(None, default, name) == default / name
    assert default.is_dir()                                  # created
    assert promptpix.output_file(str(tmp_path / "f.png"), default, name) == \
        tmp_path / "f.png"
    assert promptpix.output_file(str(existing), default, name) == \
        existing / name
    assert promptpix.output_file(str(tmp_path / "new") + "\\", default,
                               name) == tmp_path / "new" / name
    assert promptpix.output_file(str(tmp_path / "new2") + "/", default,
                               name) == tmp_path / "new2" / name


def test_single_image_default_output(invoke, ready, sd_runs, photo,
                                     tmp_path):
    result = invoke(["fix", "-i", str(photo), "-y"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "photo_edited.png").exists()


def test_prepare_input_snaps_to_16(tmp_path):
    from PIL import Image
    src = tmp_path / "big.jpg"
    Image.new("RGB", (1000, 700)).save(src)
    _, w, h, orig = promptpix.prepare_input(src, 768, str(tmp_path), "t.png")
    assert (w, h, orig) == (768, 528, (1000, 700))
    assert w % 16 == 0 and h % 16 == 0
    assert Path(tmp_path / "t.png").exists()


# ---- small fixes: plurals, -i order, relative paths, threads ----------------

def test_one_image_is_singular(invoke, ready, sd_runs, tmp_path, terminal):
    from PIL import Image
    folder = tmp_path / "one"
    folder.mkdir()
    Image.new("RGB", (32, 32)).save(folder / "a.jpg")
    result = invoke(["fix", "-i", str(folder)], input="y\n")
    assert "1 image in" in result.output
    assert 'to 1 image?' in result.output
    assert "1 images" not in result.output


def test_plural():
    assert [promptpix.plural(n, "image") for n in (0, 1, 2)] == \
        ["0 images", "1 image", "2 images"]


def test_missing_input_after_setup_check(invoke, sd_runs, tmp_path):
    # broken setup AND missing input: the setup message comes first
    result = invoke(["fix", "-i", str(tmp_path / "nope")])
    assert "promptpix.py init" in result.output
    assert "does not exist" not in result.output


def test_missing_input_with_ready_setup(invoke, ready, sd_runs, tmp_path):
    result = invoke(["fix", "-i", str(tmp_path / "nope"), "-y"])
    assert result.exit_code == 2
    assert "does not exist" in result.output
    assert sd_runs.devices == []


def test_relative_defaults_count_from_project(invoke, ready, sd_runs,
                                              tmp_path, monkeypatch, photo):
    from PIL import Image
    monkeypatch.setattr(promptpix, "PROJECT", tmp_path)
    (tmp_path / "pics").mkdir()
    Image.new("RGB", (32, 32)).save(tmp_path / "pics" / "a.jpg")
    monkeypatch.setenv("INPUT_DIR", "pics")
    monkeypatch.setenv("OUTPUT_DIR", "results")
    monkeypatch.chdir(tmp_path / "pics")       # some other current folder
    result = invoke(["fix", "-y"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "results" / "a_edited.png").exists()


def test_project_path(tmp_path, monkeypatch):
    monkeypatch.setattr(promptpix, "PROJECT", tmp_path)
    assert promptpix.project_path("", "data") == tmp_path / "data"
    assert promptpix.project_path(None, "data") == tmp_path / "data"
    assert promptpix.project_path("x/y", "data") == tmp_path / "x" / "y"
    absolute = tmp_path / "abs"
    assert promptpix.project_path(str(absolute), "data") == absolute


@pytest.mark.parametrize("value, expected", [
    ("4", 4), ("", None), ("0", None), ("-2", None), ("many", None)])
def test_sd_threads(monkeypatch, value, expected):
    monkeypatch.setenv("SD_THREADS", value)
    promptpix.load_config()
    assert promptpix.THREADS == (expected or promptpix.DEFAULT_THREADS)
