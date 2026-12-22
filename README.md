# ImageTool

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
   python sd_edit.py init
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

   - Disk space is checked before anything downloads.
   - Every file is checked against the SHA-256 published by GitHub or Hugging Face.
   - If a download is interrupted, run `init` again to resume it.
   - Options: `--sd-dir`, `--models-dir`, `--gpu auto|cuda|vulkan|none`, and `-y` to accept all defaults.

   You don't have to run `init` first. If `SD_CLI` or `SD_MODELS` is unset or points at missing
   files, `sd_edit.py` lists what is missing and offers to run `init`, then carries on with the edit.

   To install by hand instead, put `sd-cli.exe` and the three model files anywhere and set
   `SD_CLI` and `SD_MODELS` in `.env`.

3. **Configuration:** `init` writes the paths to `.env`. For the other settings, copy what you need
   from `.env.example`. The scripts load `.env` automatically, and variables already set in your
   shell take precedence.

   | Variable | Used by | Meaning |
   |---|---|---|
   | `SD_CLI` | sd_edit.py | Path to `sd-cli.exe` (CPU build). Default: `tools\stable-diffusion.cpp\sd-cli.exe` |
   | `SD_MODELS` | sd_edit.py | Folder that holds the three model files. Default: `models\flux2-klein` |
   | `SD_CLI_GPU` | sd_edit.py | Optional: `sd-cli.exe` from a CUDA or Vulkan build |
   | `SD_DEVICE` | sd_edit.py | Default for `--device` (`auto`) |
   | `SD_MIN_VRAM_GB` | sd_edit.py | VRAM a GPU needs to be picked automatically (6) |
   | `INPUT_DIR` / `OUTPUT_DIR` | sd_edit.py | Default `-i` / `-o` (`data/inputs`, `data/outputs`) |
   | `DOWNLOAD_DIR` | helpers/download.py | Where downloaded photos go |
   | `DB_HOST` `DB_PORT` `DB_NAME` `DB_USER` `DB_PASSWORD` | helpers/download.py | Postgres connection |

## Usage

```powershell
# Every image in data\inputs -> data\outputs\<name>_edited.png
python sd_edit.py "remove watermarks"

# One image -> data\outputs\photo_edited.png (or pass -o with a file name or folder)
python sd_edit.py "make the sweater red" -i photo.jpg
python sd_edit.py "make the sweater red" -i photo.jpg -o edited.png

# A folder, with results in another folder
python sd_edit.py "make the sweater red" -i C:\photos -o C:\photos_out

# All images in a folder used together as references for ONE result
python sd_edit.py "put the person from image 1 in the scene from image 2" -i C:\photos --combine -o result.png

# No prompt: you are asked for it
python sd_edit.py -i photo.jpg
```

Run interactively, the tool asks for a missing prompt, confirms before a batch starts, and asks
before it uses a weak GPU. `-y` skips every question and uses the defaults. The tool also never asks
when its input is piped or it runs from a scheduled task. `python sd_edit.py -h` lists all options.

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
If the PC becomes unresponsive, lower `THREADS` in `sd_edit.py`.

## Using a GPU

sd-cli can only use the hardware its build supports, and the CPU build supports only the CPU.
`init` handles this. When it finds a dedicated GPU, it offers the matching build: CUDA for NVIDIA,
Vulkan for others. It installs that build next to the CPU build (`tools\stable-diffusion.cpp-cuda`
or `-vulkan`) and sets `SD_CLI_GPU`. An integrated GPU gets no GPU build, because it is rarely faster
than the CPU. To force a build, use `python sd_edit.py init --gpu cuda` (or `vulkan`). Then run
`python sd_edit.py --list-devices` to see what sd-cli can use.

`--device auto` (the default) uses a GPU only when it is likely to beat the CPU: a dedicated GPU
with at least `SD_MIN_VRAM_GB` (6 GB) of VRAM. When there are several, CUDA is preferred over Vulkan,
and then the GPU with more VRAM. For an integrated GPU (such as Intel Iris Xe) or a small card, the
tool asks whether to use it anyway; with `-y` it stays on the CPU. `--device gpu` always uses the
best GPU, and `--device vulkan0` (or any name from `--list-devices`) picks a specific one. If a GPU
that `auto` picked fails, for example by running out of memory, the run continues on the CPU.

On a GPU you can usually raise `--max-side` (to 1024, for example) for sharper results.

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
