# ImageTool

Edit photos with a text prompt, either one at a time or a whole folder at once. It uses
FLUX.2 Klein 4B running on the CPU through
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), so no GPU is needed.
It is slow, though: each image takes a few minutes.

| Before | After ("remove watermarks") |
|---|---|
| ![](example/inputs/IMG_5701.jpg) | ![](example/outputs/IMG_5701_edited.png) |

## Setup

1. **sd-cli:** download the Windows CPU build (`sd-master-…-bin-win-cpu-x64.zip`) from the
   [stable-diffusion.cpp releases](https://github.com/leejet/stable-diffusion.cpp/releases) and unzip it.
2. **Models:** put these three files together in one folder:

   | File | Source |
   |---|---|
   | `flux-2-klein-4b-Q8_0.gguf` | huggingface.co/leejet/FLUX.2-klein-4B-GGUF |
   | `Qwen3-4B-Q4_K_M.gguf` | huggingface.co/unsloth/Qwen3-4B-GGUF |
   | `flux2-vae.safetensors` | huggingface.co/black-forest-labs/FLUX.2-klein-4B (`vae/diffusion_pytorch_model.safetensors`, renamed) |

3. **Python 3.12 environment:**

   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. **Configuration:** copy `.env.example` to `.env` in the project root and fill it in. The scripts
   load it automatically. Variables already set in your shell take precedence.

   | Variable | Used by | Meaning |
   |---|---|---|
   | `SD_CLI` | sd_edit.py | Path to `sd-cli.exe` |
   | `SD_MODELS` | sd_edit.py | Folder that holds the three model files |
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
```

| Option | Default | Notes |
|---|---|---|
| `--max-side N` | 768 | The model works at this size (longest side). Smaller is faster. `0` keeps full size, which is slow and uses a lot of RAM. |
| `--working-size` | off | Keep the result at the working size instead of scaling it back to the original size. |
| `--steps N` | 4 | Klein 4B is distilled for 4 steps. |
| `--seed N` | -1 (random) | |
| `--overwrite` | off | Batch mode skips images that are already done. This flag redoes them. |

Batch runs can be resumed: press Ctrl+C to stop, then run the same command again to continue.
If one image fails, the batch goes on, and the failed files are listed at the end.
If the PC becomes unresponsive, lower `THREADS` in `sd_edit.py`.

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
