import os, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from click.testing import CliRunner
import sd_edit, installer

S = Path(os.environ["T"])
env = S / "env.txt"; env.write_text("# scratch .env\nDB_NAME=keepme\n")
sd_edit.ENV_FILE = env          # never touch the real .env
inv = lambda args, inp=None: CliRunner().invoke(sd_edit.main, args, input=inp)

print("=== 1. init -y with the current (complete) setup: nothing to download or save")
r = inv(["init", "-y"]); print(r.exit_code, r.output, "env:", env.read_text().strip().replace("\n", " | "))

# fake downloads from here on
calls = []
def fake_build(kind, d):
    calls.append(f"build {kind} -> {d}"); d.mkdir(parents=True, exist_ok=True)
    (d / "sd-cli.exe").write_text("x"); return d / "sd-cli.exe"
def fake_models(d):
    calls.append(f"models -> {d}"); d.mkdir(parents=True, exist_ok=True)
    for n in installer.MODEL_FILES: (d / n).write_text("x")
installer.install_build, installer.install_models = fake_build, fake_models

def broken_setup():
    os.environ["SD_CLI"] = str(S / "nowhere" / "sd-cli.exe")
    os.environ["SD_MODELS"] = str(S / "nomodels")
    sd_edit.load_config(); calls.clear()

img = ["x", "-i", "example/inputs/IMG_5701.jpg", "-o", str(S / "o.png")]
print("=== 2. edit, broken paths, non-interactive -> error with hint")
broken_setup(); r = inv(img + ["-y"]); print(r.exit_code, r.output)

sd_edit.stdin_is_terminal = lambda: True
print("=== 3. edit, interactive, answer no")
broken_setup(); r = inv(img, "n\n"); print(r.exit_code, r.output, calls)

print("=== 4. edit, interactive, yes -> init asks folders, downloads, saves .env, edit continues")
broken_setup()
sd_edit.Runner._run = lambda self, *a: calls.append("sd-cli run with " + sd_edit.SD_CLI)
r = inv(img, f"y\n{S/'t'/'sd'}\n{S/'m'}\ny\n")
print(r.exit_code, r.output); print(calls)
print("env:", env.read_text().strip().replace("\n", " | "))
print("=== 5. init again -> everything already there")
calls.clear(); r = inv(["init", "-y"]); print(r.exit_code, r.output, calls)
print("=== 6. --gpu vulkan explicitly")
calls.clear(); r = inv(["init", "-y", "--gpu", "vulkan"]); print(r.exit_code, calls, "\nenv:", env.read_text().strip().replace("\n", " | "))
