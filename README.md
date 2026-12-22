# promptpix

[![Latest release](https://img.shields.io/github/v/release/robertohuru/promptpix)](https://github.com/robertohuru/promptpix/releases/latest) [![License](https://img.shields.io/github/license/robertohuru/promptpix)](LICENSE) [![Tests](https://github.com/robertohuru/promptpix/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/robertohuru/promptpix/actions/workflows/tests.yml) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)

Edit photos with a text prompt, either one at a time or a whole folder at once. It uses
FLUX.2 Klein 4B through [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp).
It runs on a capable GPU when one is available and on the CPU otherwise. On the CPU it works,
but slowly: each image takes several minutes.

| Before | After ("remove watermarks") |
|---|---|
| ![](example/inputs/IMG_5701.jpg) | ![](example/outputs/IMG_5701_edited.png) |

## Setup

1. **Python 3.12 environment:**

   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **sd-cli and the models:** run `init`. It downloads everything that is missing and saves the
   paths to `.env`:

   ```powershell
   python promptpix.py init
   ```

   init asks where to put things. The defaults are `tools\stable-diffusion.cpp` and
   `models\flux2-klein` in this folder, or the folders already set in `.env`.

   | Download | Size | Source |
   |---|---|---|
   | sd-cli, CPU build | 21 MB | latest [stable-diffusion.cpp release](https://github.com/leejet/stable-diffusion.cpp/releases) (`…-bin-win-cpu-x64.zip`) |
   | sd-cli, GPU build | 33 MB (Vulkan) or 1 GB (CUDA) | the same release. Only downloaded when a dedicated GPU is found; see [Using a GPU](#using-a-gpu) |
   | `flux-2-klein-4b-Q8_0.gguf` | 4.3 GB | huggingface.co/leejet/FLUX.2-klein-4B-GGUF |
   | `Qwen3-4B-Q4_K_M.gguf` | 2.5 GB | huggingface.co/unsloth/Qwen3-4B-GGUF |
   | `flux2-vae.safetensors` | 168 MB | huggingface.co/black-forest-labs/FLUX.2-klein-4B (`vae/diffusion_pytorch_model.safetensors`) |

   See [The init command](#the-init-command) for its options, what it asks, and troubleshooting.

   You don't have to run `init` first. If `SD_CLI` or `SD_MODELS` is unset or points at missing
   files, `promptpix.py` lists what is missing and offers to run `init`, then carries on with the edit.

   To install by hand instead, put `sd-cli.exe` and the three model files anywhere and set
   `SD_CLI` and `SD_MODELS` in `.env`.

3. **Configuration:** `init` writes the paths to `.env`. For the other settings, copy what you need
   from `.env.example`. The scripts load `.env` automatically, and variables already set in your
   shell take precedence.

   | Variable | Used by | Meaning |
   |---|---|---|
   | `SD_CLI` | promptpix.py | Path to `sd-cli.exe` (CPU build). Default: `tools\stable-diffusion.cpp\sd-cli.exe` |
   | `SD_MODELS` | promptpix.py | Folder that holds the three model files. Default: `models\flux2-klein` |
   | `SD_CLI_GPU` | promptpix.py | Optional: `sd-cli.exe` from a CUDA or Vulkan build |
   | `SD_DEVICE` | promptpix.py | Default for `--device` (`auto`) |
   | `SD_MIN_VRAM_GB` | promptpix.py | VRAM a GPU needs to be picked automatically (6) |
   | `SD_THREADS` | promptpix.py | CPU threads for sd-cli. Default: all logical cores |
   | `INPUT_DIR` / `OUTPUT_DIR` | promptpix.py | Default `-i` / `-o` (`data/inputs`, `data/outputs`) |
   | `DOWNLOAD_DIR` | helpers/download.py | Where downloaded photos go (`data/inputs`) |
   | `DB_HOST` `DB_PORT` `DB_NAME` `DB_USER` `DB_PASSWORD` | helpers/download.py | Postgres connection |
   | `GITHUB_TOKEN` | promptpix.py init | Optional. Without a token, GitHub allows 60 release checks an hour |

   **Relative paths in `.env` count from the project folder**, so the scripts work from any current
   folder. Paths you type on the command line (`-i`, `-o`) count from where you are, as usual.

## Usage

`promptpix.cmd` runs the script with the project's `.venv`, so instead of
`python promptpix.py ...` you can type `promptpix ...` in this folder (`.\promptpix ...` in
PowerShell). Add the project folder to your `PATH` to use it from anywhere.

```powershell
# Every image in data\inputs -> data\outputs\<name>_edited.png
python promptpix.py "remove watermarks"

# One image -> data\outputs\photo_edited.png (or pass -o with a file name or folder)
python promptpix.py "make the sweater red" -i photo.jpg
python promptpix.py "make the sweater red" -i photo.jpg -o edited.png

# A folder, with results in another folder
python promptpix.py "make the sweater red" -i C:\photos -o C:\photos_out

# All images in a folder used together as references for ONE result
python promptpix.py "put the person from image 1 in the scene from image 2" -i C:\photos --combine -o result.png

# No prompt: you are asked for it
python promptpix.py -i photo.jpg

# Download sd-cli and the models (first-time setup; safe to run again)
python promptpix.py init
```

Run interactively, the tool asks for a missing prompt, confirms before a batch starts, and asks
before it uses a weak GPU. `-y` skips every question and uses the defaults. The tool also never asks
when its input is piped or it runs from a scheduled task. `python promptpix.py -h` lists all options.

| Option | Default | Notes |
|---|---|---|
| `-d, --device` | auto | `auto`, `gpu`, `cpu`, or a device name such as `vulkan0`. See [Using a GPU](#using-a-gpu). |
| `--max-side N` | 768 | The model works at this size (longest side). Smaller is faster. `0` keeps full size, which is slow and uses a lot of RAM. |
| `--working-size` | off | Keep the result at the working size instead of scaling it back to the original size. |
| `--steps N` | 4 | Klein 4B is distilled for 4 steps. |
| `--seed N` | -1 (random) | |
| `--overwrite` | off | Batch mode skips images that are already done. This flag redoes them. |
| `-y, --yes` | off | Don't ask anything. |
| `--list-devices` | | Show which devices each sd-cli build can use, and which one `auto` picks. |

Batch runs can be resumed: press Ctrl+C to stop, then run the same command again to continue.
If one image fails, the batch goes on, and the failed files are listed at the end.
If the PC becomes unresponsive during a run, set `SD_THREADS` lower (for example `4`). On the
i7-1185G7 used for development, the default (all 8 logical cores) was faster than 4, at about 32 s
per step at 256 px. Other busy programs can make a run 2 to 4 times slower.

## The init command

`python promptpix.py init` gets everything `promptpix.py` needs and saves the locations in `.env`.
It only downloads what is missing, so you can run it again at any time. On a complete setup,
it checks everything and changes nothing.

### What it does, in order

1. **sd-cli, CPU build.** If there is no `sd-cli.exe` in the target folder, it downloads the CPU
   build from the latest stable-diffusion.cpp release and unpacks it.
2. **sd-cli, GPU build.** This step only happens if a dedicated GPU is found.
   - The check uses `nvidia-smi` for NVIDIA and `vulkaninfo` for other GPUs.
   - It asks whether to download the matching build: CUDA (about 1 GB, including the CUDA runtime)
     or Vulkan (33 MB).
   - The build goes next to the CPU build, for example `tools\stable-diffusion.cpp-cuda`.
   - Integrated graphics are skipped.
3. **Model files.** It downloads whichever of the three files are missing (about 7 GB in total).
4. **`.env`.** It shows which of `SD_CLI`, `SD_CLI_GPU` and `SD_MODELS` changed and asks before
   saving them. Nothing else in `.env` is touched. The new paths also apply to the current run.

### Options

| Option | Default | Notes |
|---|---|---|
| `--sd-dir DIR` | the folder of `SD_CLI` | Where the CPU build of sd-cli goes. Default without `.env`: `tools\stable-diffusion.cpp`. |
| `--models-dir DIR` | `SD_MODELS` | Where the model files go. Default without `.env`: `models\flux2-klein`. |
| `--gpu` | `auto` | `auto`: a GPU build only for a dedicated GPU. `cuda` or `vulkan`: always download that build. `none`: never. |
| `--update` | off | Replace installed sd-cli builds that are older than the latest release. See [Updating sd-cli](#updating-sd-cli). |
| `-y, --yes` | off | Don't ask anything: use the default folders, download a GPU build if one is found, and save to `.env`. |

Without `--sd-dir` or `--models-dir`, init asks for each folder that it needs to fill. Press Enter to accept
the default shown in brackets.

### Example: first run on a new PC

```text
> python promptpix.py init
sd-cli (stable-diffusion.cpp, CPU build)
  Install sd-cli into [B:\Software\ImageTool\tools\stable-diffusion.cpp]:
  sd-master-9c4cbc6-bin-win-cpu-x64.zip  [####################################]  100%
  checking sd-master-9c4cbc6-bin-win-cpu-x64.zip...
  installed: B:\Software\ImageTool\tools\stable-diffusion.cpp\sd-cli.exe
  No dedicated GPU found, so no GPU build is needed.
Model files
  Folder for the model files (about 7 GB) [B:\Software\ImageTool\models\flux2-klein]:
  flux-2-klein-4b-Q8_0.gguf  [##############----------------------]   38%  00:06:12
  ...
  all model files present in B:\Software\ImageTool\models\flux2-klein
Save SD_CLI, SD_MODELS to B:\Software\ImageTool\.env? [Y/n]:
Saved to B:\Software\ImageTool\.env
Ready. Try: python promptpix.py "remove watermarks" -i photo.jpg
```

### Started from promptpix.py

When `SD_CLI` or `SD_MODELS` is unset or points at missing files, `promptpix.py` lists what is missing
and asks `Download them now (promptpix.py init)? [Y/n]`.
- **Yes:** init runs as above, and then your edit continues.
- **No:** it stops with a hint.
- **No terminal** (`-y`, piped input, or a scheduled task): it never downloads on its own. It stops
  and tells you to run `init`.

### Downloads and checks

- **Disk space** is checked before anything is downloaded. init stops if the drive lacks room for
  the files it still needs.
- **Checksums:** every file is checked against the SHA-256 that GitHub (sd-cli zips) or Hugging Face
  (models) publish. A file that fails the check is deleted, and init stops. If no SHA-256 is
  published for a file, init prints a yellow warning before downloading it, because that file
  can't be verified. Press Ctrl+C to stop if you don't want to continue.
- **Interrupted downloads resume.** Downloads first go to a `.part` file: next to the model, or for
  sd-cli zips in a `.downloads` folder next to the sd-cli folder (by default `tools\.downloads\`). Run init again to continue where it stopped.
- **Nothing installed is replaced** unless you pass `--update`; see below.

### Updating sd-cli

For each `sd-cli.exe` already installed, init compares its version (`sd-cli --version`) with the
latest stable-diffusion.cpp release. If it's older, init reports this and suggests `--update`:

```text
  already installed: B:\AI\tools\stable-diffusion.cpp\sd-cli.exe (96eeca1)
  a newer release is out (9c4cbc6); run `python promptpix.py init --update`
```

`python promptpix.py init --update` replaces outdated builds, the CPU build and the GPU build alike:

1. The new build is downloaded and unpacked next to the old one, as `<folder>.new`.
2. The old folder is renamed to `<folder>.<old version>`, for example `stable-diffusion.cpp.96eeca1`.
3. The new build takes the original folder name, so `.env` needs no change.

Nothing is deleted. Once the new build works, you can remove the old folder.

For safety, init only replaces a folder that looks like an unpacked sd-cli release, meaning it
contains `ggml*.dll`. If `sd-cli` is running at the time, the folder can't be moved, and init stops
without changing anything. When GitHub can't be reached, the version check is skipped.

### Troubleshooting

| Message | What to do |
|---|---|
| `Not enough disk space on X:` | Free space, or pick another drive with `--models-dir` / `--sd-dir`. |
| `checksum mismatch, deleted the download` | Usually a broken connection. Run init again. If it keeps failing, a proxy or antivirus may be changing the download. |
| `No release asset ending in …` | stable-diffusion.cpp renamed its release files. Download the zip from the [releases page](https://github.com/leejet/stable-diffusion.cpp/releases) yourself, unpack it, and set `SD_CLI`. |
| `init downloads Windows builds only` | init works only on Windows. On Linux or macOS, get sd-cli from the releases page and the three model files from the links in [Setup](#setup), then set `SD_CLI` and `SD_MODELS`. |
| An HTTP or connection error | Check the internet connection, or a proxy. Run init again to resume. |
| `GitHub's limit for anonymous requests is reached` | Wait until the time shown, or set `GITHUB_TOKEN` to a [GitHub token](https://github.com/settings/tokens) (it needs no permissions). |
| `… already exists. Remove it, then run init --update again.` | A backup from an earlier update has the same name. Delete it, if you no longer need it. |
| `… doesn't look like an sd-cli release folder` | `SD_CLI` points into a folder with other files. Update that sd-cli by hand. |
| `Windows blocked sd-cli.exe from running` (WinError 4551) | Smart App Control or, on a managed PC, App Control for Business / AppLocker blocks sd-cli, which is not code-signed. On a work or university PC, ask IT to allow the sd-cli folder. On a personal PC, check Windows Security > App & browser control > Smart App Control. Event Viewer (Microsoft > Windows > CodeIntegrity > Operational) names the blocked file. |

## Using a GPU

sd-cli can only use the hardware its build supports, and the CPU build supports only the CPU.
`init` handles this. When it finds a dedicated GPU, it offers the matching build: CUDA for NVIDIA,
Vulkan for others. It installs that build next to the CPU build (`tools\stable-diffusion.cpp-cuda`
or `-vulkan`) and sets `SD_CLI_GPU`. An integrated GPU gets no GPU build, because it is rarely faster
than the CPU. To force a build, use `python promptpix.py init --gpu cuda` (or `vulkan`). Then run
`python promptpix.py --list-devices` to see what sd-cli can use.

`--device auto` (the default) uses a GPU only when it is likely to beat the CPU: a dedicated GPU
with at least `SD_MIN_VRAM_GB` (6 GB) of VRAM. When there are several, CUDA is preferred over Vulkan,
and then the GPU with more VRAM. For an integrated GPU (such as Intel Iris Xe) or a small card, the
tool asks whether to use it anyway; with `-y` it stays on the CPU. `--device gpu` always uses the
best GPU, and `--device vulkan0` (or any name from `--list-devices`) picks a specific one. If a GPU
that `auto` picked fails, for example by running out of memory, the run continues on the CPU.

On a GPU you can usually raise `--max-side` (to 1024, for example) for sharper results.

## Tests

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
```

The tests take about a second. They never run sd-cli, never download anything, and never change
your `.env`. They cover device detection, the choice of GPU or CPU, the questions the tool asks,
`init`, and the download code (resuming, checksums, disk space).

To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Getting the source photos from the database

```powershell
python helpers\download.py
```

To convert a single WebP by hand, run the following. The source can be a `.webp` file, a URL, a data URI, or a
text file that holds a data URI. If you leave out the output, the result goes to `OUTPUT_DIR\<name>.jpg`.

```powershell
python helpers\webp_to_jpeg.py photo.webp                # -> data\outputs\photo.jpg
python helpers\webp_to_jpeg.py photo.webp out.jpg -q 80
```

`download.py` reads `id, name, content` from the Postgres table `photoshoot`. `content` is a WebP URL
or data URI. Each image is saved as a JPEG named `name` in `DOWNLOAD_DIR`. Run it from the
project root.

## License

promptpix is released under the [MIT License](LICENSE).

`init` downloads third-party software and models, each under its own license:
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (MIT),
[FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and its VAE
(Apache 2.0), and [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (Apache 2.0).
The sample images in `example/` were generated with this tool.

## Acknowledgements

Developed with the help of [Claude Code](https://claude.com/claude-code). All changes were
reviewed and tested by the author.
