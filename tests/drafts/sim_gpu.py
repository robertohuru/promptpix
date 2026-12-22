import os, sys, subprocess
sys.path.insert(0, os.getcwd())
from click.testing import CliRunner
import devices, sd_edit

FAKE_CLI = os.path.abspath("README.md")   # any existing file stands in for sd-cli.exe
VULKAN = """GPU0:\n\tdeviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n\tdeviceName = NVIDIA GeForce RTX 3060
GPU1:\n\tdeviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU\n\tdeviceName = Intel(R) Iris(R) Xe Graphics"""

def setup(list_out, nvsmi=""):
    for f in (devices.list_devices, devices._vulkan_types, devices._vram_table): f.cache_clear()
    def fake_run(cmd, timeout=60):
        if cmd[0] == FAKE_CLI: return "load_backend: loaded CPU backend from x.dll\n" + list_out
        if cmd[0] == "vulkaninfo": return VULKAN
        if cmd[0] == "nvidia-smi": return nvsmi
        return ""
    devices._run = fake_run
    sd_edit.SD_CLI_GPU = FAKE_CLI

calls = []
def fake_sd_run(self, refs, size, prompt, out, *a):
    calls.append(self.device.name if self.device else "CPU")
    if self.device and getattr(sys.modules[__name__], "FAIL_GPU", False):
        raise subprocess.CalledProcessError(1, "sd-cli")
    open(out, "wb").write(b"x")
sd_edit.Runner._run = fake_sd_run

def run(args, inp=None):
    calls.clear()
    r = CliRunner().invoke(sd_edit.main, args, input=inp)
    dev = [l for l in r.output.splitlines() if l.startswith(("Device", "Found", "Warning", "GPU run"))]
    return r.exit_code, calls[:], dev

OUT = os.environ["T_OUT"]
img = ["-i", "example/inputs/IMG_5701.jpg", "-o", OUT + "/a.png"]

print("--- 1. discrete NVIDIA 12GB (CUDA build) + integrated on Vulkan")
setup("CPU\tIntel i7\nCUDA0\tNVIDIA GeForce RTX 3060\nVulkan0\tIntel(R) Iris(R) Xe Graphics\n",
      "NVIDIA GeForce RTX 3060, 12288")
print([d.label() + (" OK" if d.capable else " NO: " + d.problem()) for d in devices.find_gpus(FAKE_CLI)])
print("auto     ", run(["x", "-y", *img]))
print("cpu      ", run(["x", "-y", "-d", "cpu", *img]))
print("vulkan0  ", run(["x", "-y", "-d", "vulkan0", *img]))

print("--- 2. only a 4GB NVIDIA")
setup("CPU\tIntel i7\nCUDA0\tNVIDIA GeForce RTX 3050\n", "NVIDIA GeForce RTX 3050, 4096")
print("auto -y  ", run(["x", "-y", *img]))
print("gpu      ", run(["x", "-y", "-d", "gpu", *img]))

print("--- 3. only integrated (this PC with a Vulkan build)")
setup("CPU\tIntel i7\nVulkan0\tIntel(R) Iris(R) Xe Graphics\n")
sd_edit.stdin_is_terminal = lambda: True
print("auto, answer n", run(["x", *img], "n\n"))
print("auto, answer y", run(["x", *img], "y\n"))

print("--- 4. auto-picked GPU fails -> CPU fallback; forced GPU failure is an error")
setup("CPU\tIntel i7\nCUDA0\tNVIDIA GeForce RTX 3060\n", "NVIDIA GeForce RTX 3060, 12288")
FAIL_GPU = True
print("auto     ", run(["x", "-y", *img]))
print("cuda0    ", run(["x", "-y", "-d", "cuda0", *img])[:2])

print("--- 5. interactive: prompt asked, batch confirm")
FAIL_GPU = False
os.makedirs(OUT + "/in", exist_ok=True)
import shutil; shutil.copy("example/inputs/Cover.jpg", OUT + "/in/Cover.jpg")
r = CliRunner().invoke(sd_edit.main, ["-i", OUT + "/in", "-o", OUT + "/b", "-d", "cpu"], input="remove text\ny\n")
print(r.exit_code, r.output)
