"""Find the devices sd-cli can use, and judge whether a GPU is worth using.

sd-cli only supports the backends it was built with (the CPU build lists only
"CPU"), so detection asks each sd-cli binary for its devices with
`--list-devices` and then adds what Windows/the drivers know about each GPU:
  - integrated vs discrete   from `vulkaninfo --summary`
  - dedicated VRAM           from `nvidia-smi`, else the Windows registry
"""
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# Klein 4B Q8 (~4.3 GB) + Qwen3-4B Q4 (~2.5 GB) + VAE; sd-cli offloads the rest
MIN_VRAM_GB = float(os.environ.get("SD_MIN_VRAM_GB", 6))

# lower = preferred when several GPUs are available
_BACKEND_RANK = {"cuda": 0, "rocm": 1, "hip": 1, "metal": 1,
                 "vulkan": 2, "sycl": 3, "opencl": 4}


@dataclass
class Device:
    name: str           # sd-cli's name, passed to --backend (Vulkan0, CUDA0)
    description: str    # e.g. "NVIDIA GeForce RTX 3060"
    cli: str            # the sd-cli binary that offers this device
    integrated: bool | None = None
    vram_gb: float | None = None

    @property
    def is_gpu(self) -> bool:
        return not self.name.lower().startswith("cpu")

    @property
    def backend(self) -> str:
        return re.sub(r"\d+$", "", self.name).lower()

    def problem(self) -> str | None:
        """Why this GPU is not used automatically, or None if it is capable."""
        if not self.is_gpu:
            return "not a GPU"
        if self.integrated:
            return ("integrated GPU (shares system RAM; often no faster "
                    "than the CPU)")
        if self.vram_gb is not None and self.vram_gb < MIN_VRAM_GB:
            return (f"{self.vram_gb:.1f} GB VRAM, "
                    f"{MIN_VRAM_GB:g} GB recommended")
        return None

    @property
    def capable(self) -> bool:
        return self.problem() is None

    def label(self) -> str:
        bits = [self.description or self.name]
        if self.vram_gb is not None:
            bits.append(f"{self.vram_gb:.1f} GB")
        if self.integrated:
            bits.append("integrated")
        return f"{self.name}: " + ", ".join(bits)


def _norm(s: str) -> str:
    s = s.lower().replace("(r)", "").replace("(tm)", "")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def _lookup(table: dict, description: str):
    d = _norm(description)
    for key, value in table.items():
        k = _norm(key)
        if k and (k in d or d in k):
            return value
    return None


# ---- programs Windows refuses to run ---------------------------------------

# WinError when starting a program that a security policy blocks:
# 4551 = Smart App Control / App Control for Business (WDAC),
# 1260 = AppLocker or a software restriction policy.
BLOCKED_WINERRORS = {4551, 1260}
# Exit code of a program that started but had a DLL blocked by the policy
# (STATUS_INVALID_IMAGE_HASH, 0xC0000428).
BLOCKED_EXIT_CODES = {0xC0000428, 0xC0000428 - 2**32}

_blocked = set()  # programs that a policy refused to start (str paths)


def is_blocked_error(err: OSError) -> bool:
    """True if Windows refused to start a program because of a policy."""
    return getattr(err, "winerror", None) in BLOCKED_WINERRORS


def was_blocked(cli) -> bool:
    """True if running `cli` through _run failed because of a policy."""
    return str(cli) in _blocked


def blocked_help(cli, dll: bool = False) -> str:
    """What to tell the user when Windows blocks sd-cli."""
    cli = Path(cli)
    what = (f"a DLL that {cli.name} loads" if dll else cli.name)
    return (
        f"Windows blocked {what} from running (an Application Control "
        f"policy).\n"
        f"  Program: {cli}\n"
        "sd-cli builds from GitHub are not code-signed, and Smart App "
        "Control or,\non a managed PC, App Control for Business / AppLocker "
        "blocks unsigned programs.\n"
        f"  - Work or university PC: ask IT to allow the folder "
        f"{cli.parent}\n"
        "  - Personal PC: check Windows Security > App & browser control > "
        "Smart App Control\n"
        "The blocked file is named in Event Viewer: Applications and "
        "Services Logs >\nMicrosoft > Windows > CodeIntegrity > Operational.")


def _run(cmd, timeout=60) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, errors="replace")
        if r.returncode in BLOCKED_EXIT_CODES:
            _blocked.add(str(cmd[0]))
        return (r.stdout or "") + "\n" + (r.stderr or "")
    except OSError as e:
        if is_blocked_error(e):
            _blocked.add(str(cmd[0]))
        return ""
    except subprocess.SubprocessError:
        return ""


@lru_cache(maxsize=None)
def _vulkan_types() -> dict:
    """deviceName -> deviceType (e.g. PHYSICAL_DEVICE_TYPE_DISCRETE_GPU),
    from `vulkaninfo --summary`."""
    out, types, kind = _run(["vulkaninfo", "--summary"], timeout=30), {}, None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("deviceType"):
            kind = line.split("=", 1)[1].strip()
        elif line.startswith("deviceName") and kind:
            types[line.split("=", 1)[1].strip()] = kind
            kind = None
    return types


@lru_cache(maxsize=None)
def _vram_table() -> dict:
    """GPU name -> dedicated VRAM in GB, from nvidia-smi and the registry."""
    table = {}
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits"], timeout=30)
    for line in out.splitlines():
        name, _, mib = line.rpartition(",")
        if name and mib.strip().isdigit():
            table[name.strip()] = int(mib) / 1024
    for desc, gb in _registry_vram().items():
        table.setdefault(desc, gb)  # nvidia-smi wins
    return table


def _registry_vram() -> dict:
    """Display adapter name -> dedicated VRAM in GB (Windows registry)."""
    if sys.platform != "win32":
        return {}
    import winreg
    key = (r"SYSTEM\CurrentControlSet\Control\Class"
           r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key)
    except OSError:
        return {}
    table = {}
    with root:
        subkeys = []
        while True:
            try:
                subkeys.append(winreg.EnumKey(root, len(subkeys)))
            except OSError:
                break
        for sub in subkeys:
            try:
                with winreg.OpenKey(root, sub) as k:
                    desc = winreg.QueryValueEx(k, "DriverDesc")[0]
                    # only the 64-bit value is reliable; the 32-bit one
                    # reports shared memory for integrated GPUs
                    size = winreg.QueryValueEx(
                        k, "HardwareInformation.qwMemorySize")[0]
            except OSError:
                continue
            if size:
                table[desc] = size / 1024 ** 3
    return table


def _guess_integrated(description: str) -> bool | None:
    d = description.lower()
    if "intel" in d and "arc" not in d:
        return True
    if re.search(r"radeon(\(tm\))? graphics|vega \d+ graphics", d):
        return True
    return None


@lru_cache(maxsize=None)
def list_devices(cli: str) -> tuple:
    """All devices one sd-cli binary can use (empty if it cannot be run)."""
    if not cli or not Path(cli).exists():
        return ()
    devices = []
    for line in _run([cli, "--list-devices"]).splitlines():
        if "\t" not in line:
            continue  # log lines like "load_backend: loaded CPU backend"
        name, description = (part.strip() for part in line.split("\t", 1))
        dev = Device(name, description, cli)
        if dev.is_gpu:
            kind = _lookup(_vulkan_types(), description)
            if kind:
                dev.integrated = "INTEGRATED" in kind
            else:
                dev.integrated = _guess_integrated(description)
            if dev.integrated is None and dev.backend in ("cuda", "rocm"):
                dev.integrated = False
            dev.vram_gb = _lookup(_vram_table(), description)
        devices.append(dev)
    return tuple(devices)


def dedicated_gpu():
    """The hardware's best GPU build: ('cuda', name) for NVIDIA,
    ('vulkan', name) for another dedicated GPU, or None (integrated/none).
    Independent of any sd-cli build; used to decide what to download."""
    out = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
               timeout=30)
    for line in out.splitlines():
        line = line.strip()
        if line and not re.search(r"nvidia-smi|failed|error", line, re.I):
            return "cuda", line
    for name, kind in _vulkan_types().items():
        if "DISCRETE" in kind:
            return "vulkan", name
    return None


def find_gpus(*clis) -> list:
    """GPUs from all given sd-cli binaries, best first, without duplicates."""
    seen, gpus = set(), []
    for cli in dict.fromkeys(c for c in clis if c):
        for dev in list_devices(cli):
            if dev.is_gpu and (dev.cli, dev.name) not in seen:
                seen.add((dev.cli, dev.name))
                gpus.append(dev)
    gpus.sort(key=lambda d: (not d.capable, _BACKEND_RANK.get(d.backend, 9),
                             -(d.vram_gb or 0)))
    return gpus
