"""GPU detection in devices.py, with faked tool output."""
import pytest

import devices
from devices import Device

LOG = "load_backend: loaded CPU backend from ggml-cpu.dll\n"
VULKAN_SUMMARY = """\
Devices:
========
GPU0:
\tapiVersion         = 1.4.323
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = NVIDIA GeForce RTX 3060
GPU1:
\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName         = Intel(R) Iris(R) Xe Graphics
GPU2:
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe (LLVM 15.0.7, 256 bits)
"""


@pytest.fixture
def cli(tmp_path):
    path = tmp_path / "sd-cli.exe"
    path.write_text("fake")
    return str(path)


# ---- name matching ---------------------------------------------------------

def test_norm_drops_trademarks_and_punctuation():
    assert devices._norm("Intel(R) Iris(R) Xe Graphics") == \
        "intel iris xe graphics"
    assert devices._norm("AMD Radeon(TM) RX 7800 XT") == \
        "amd radeon rx 7800 xt"


@pytest.mark.parametrize("description, expected", [
    ("Intel Iris Xe Graphics", 1),           # same name, other spelling
    ("NVIDIA GeForce RTX 3060 (CUDA)", 2),   # table key inside description
    ("RTX 3060", 2),                         # description inside table key
    ("AMD Radeon RX 7800 XT", None),         # no match
])
def test_lookup(description, expected):
    table = {"Intel(R) Iris(R) Xe Graphics": 1, "NVIDIA GeForce RTX 3060": 2}
    assert devices._lookup(table, description) == expected


# ---- Device ----------------------------------------------------------------

@pytest.mark.parametrize("name, backend", [
    ("CUDA0", "cuda"), ("Vulkan1", "vulkan"), ("ROCm0", "rocm"),
    ("CPU", "cpu")])
def test_backend_from_name(name, backend):
    assert Device(name, "", "x").backend == backend


def test_cpu_is_not_a_gpu():
    cpu = Device("CPU", "Intel i7", "x")
    assert not cpu.is_gpu and not cpu.capable


@pytest.mark.parametrize("integrated, vram, capable, reason", [
    (False, 12.0, True, None),
    (False, None, True, None),          # unknown VRAM: give it a chance
    (True, None, False, "integrated"),
    (True, 16.0, False, "integrated"),  # shared RAM, however large
    (False, 4.0, False, "4.0 GB VRAM"),
    (False, 6.0, True, None),           # exactly the minimum
])
def test_problem(integrated, vram, capable, reason):
    dev = Device("CUDA0", "GPU", "x", integrated=integrated, vram_gb=vram)
    assert dev.capable is capable
    if reason:
        assert reason in dev.problem()
    else:
        assert dev.problem() is None


def test_min_vram_is_configurable(monkeypatch):
    monkeypatch.setattr(devices, "MIN_VRAM_GB", 3)
    assert Device("CUDA0", "GPU", "x", integrated=False, vram_gb=4).capable


def test_label():
    dev = Device("Vulkan0", "Intel Iris", "x", integrated=True)
    assert dev.label() == "Vulkan0: Intel Iris, integrated"
    dev = Device("CUDA0", "RTX 3060", "x", integrated=False, vram_gb=12)
    assert dev.label() == "CUDA0: RTX 3060, 12.0 GB"


# ---- parsing tool output ---------------------------------------------------

def test_vulkan_types(tools):
    tools.set("vulkaninfo", VULKAN_SUMMARY)
    types = devices._vulkan_types()
    assert types["NVIDIA GeForce RTX 3060"].endswith("DISCRETE_GPU")
    assert types["Intel(R) Iris(R) Xe Graphics"].endswith("INTEGRATED_GPU")
    assert types["llvmpipe (LLVM 15.0.7, 256 bits)"].endswith("_CPU")


def test_vram_table_nvidia_smi_beats_registry(tools, monkeypatch):
    tools.set("nvidia-smi", "NVIDIA GeForce RTX 3060, 12288\n")
    monkeypatch.setattr(devices, "_registry_vram", lambda: {
        "NVIDIA GeForce RTX 3060": 4.0,       # 32-bit-ish wrong value
        "AMD Radeon RX 7800 XT": 16.0})
    table = devices._vram_table()
    assert table == {"NVIDIA GeForce RTX 3060": 12.0,
                     "AMD Radeon RX 7800 XT": 16.0}


def test_vram_table_ignores_nvidia_smi_errors(tools):
    tools.set("nvidia-smi", "NVIDIA-SMI has failed because it couldn't "
                            "communicate with the NVIDIA driver.\n")
    assert devices._vram_table() == {}


def test_list_devices_cpu_build_of_this_pc(tools, cli):
    tools.set(cli, LOG + "CPU\t11th Gen Intel(R) Core(TM) i7-1185G7\n")
    (cpu,) = devices.list_devices(cli)
    assert cpu.name == "CPU" and not cpu.is_gpu


def test_list_devices_enriches_gpus(tools, cli):
    tools.set(cli, LOG + "CPU\ti7\nCUDA0\tNVIDIA GeForce RTX 3060\n"
                         "Vulkan0\tIntel(R) Iris(R) Xe Graphics\n")
    tools.set("vulkaninfo", VULKAN_SUMMARY)
    tools.set("nvidia-smi", "NVIDIA GeForce RTX 3060, 12288\n")
    _, cuda, iris = devices.list_devices(cli)
    assert (cuda.integrated, cuda.vram_gb, cuda.capable) == (False, 12.0,
                                                               True)
    assert iris.integrated is True and not iris.capable
    assert cuda.cli == cli


def test_list_devices_without_vulkaninfo_guesses(tools, cli):
    tools.set(cli, "Vulkan0\tIntel(R) UHD Graphics 770\n"
                   "Vulkan1\tAMD Radeon RX 7800 XT\n"
                   "CUDA0\tNVIDIA GeForce RTX 4090\n")
    uhd, radeon, cuda = devices.list_devices(cli)
    assert uhd.integrated is True      # Intel, not Arc
    assert radeon.integrated is None   # unknown
    assert cuda.integrated is False    # CUDA devices are dedicated


def test_list_devices_missing_or_silent_cli(tools, cli, tmp_path):
    assert devices.list_devices(str(tmp_path / "nope.exe")) == ()
    assert devices.list_devices("") == ()
    assert devices.list_devices(cli) == ()   # runs, prints nothing


# ---- choosing --------------------------------------------------------------

def test_find_gpus_order_and_dedup(tools, cli, tmp_path):
    other = tmp_path / "other.exe"
    other.write_text("fake")
    tools.set(cli, "Vulkan0\tAMD Radeon RX 7800 XT\n"
                   "Vulkan1\tIntel(R) Iris(R) Xe Graphics\n")
    tools.set(other, "CUDA0\tNVIDIA GeForce RTX 3060\n"
                     "CUDA1\tNVIDIA GeForce RTX 4090\n")
    tools.set("vulkaninfo", VULKAN_SUMMARY)
    tools.set("nvidia-smi", "NVIDIA GeForce RTX 3060, 12288\n"
                            "NVIDIA GeForce RTX 4090, 24576\n")
    gpus = devices.find_gpus(cli, str(other), cli)  # cli listed twice
    assert [g.name for g in gpus] == ["CUDA1", "CUDA0", "Vulkan0", "Vulkan1"]


@pytest.mark.parametrize("nvsmi, vulkan, expected", [
    ("NVIDIA GeForce RTX 3060\n", "", ("cuda", "NVIDIA GeForce RTX 3060")),
    ("NVIDIA-SMI has failed\n", VULKAN_SUMMARY,
     ("vulkan", "NVIDIA GeForce RTX 3060")),
    ("", VULKAN_SUMMARY.split("GPU1:")[0].replace("DISCRETE", "INTEGRATED"),
     None),                                       # integrated only
    ("", VULKAN_SUMMARY.split("GPU0:")[0] + "GPU2:\n\tdeviceType = "
     "PHYSICAL_DEVICE_TYPE_CPU\n\tdeviceName = llvmpipe\n", None),
    ("", "", None),                               # no tools at all
])
def test_dedicated_gpu(tools, nvsmi, vulkan, expected):
    tools.set("nvidia-smi", nvsmi)
    tools.set("vulkaninfo", vulkan)
    assert devices.dedicated_gpu() == expected
