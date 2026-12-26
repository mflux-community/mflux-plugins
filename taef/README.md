# mflux-taef

By default, an [mflux](https://github.com/mflux-community/mflux) run on Apple Silicon shows nothing until the last
step, so a wrong composition shows only at the end. This package adds a live preview: the picture after the current
step (not the final image), drawn by a tiny [MLX](https://github.com/ml-explore/mlx) decoder from
[mlx-taef](https://github.com/IonDen/mlx-taef).

You need this if you run Z-Image or Z-Image Turbo with mflux and want to see the picture while it forms.

- Run `mflux-generate-z-image-turbo-taef` or `mflux-generate-z-image-taef` in place of the plain mflux command; every option still works.
- A preview file updates every step or every `N` steps; `--taef-frames` keeps every step as its own file.
- Press Ctrl-C in the terminal when it looks wrong: the last preview stays and the image in progress is not saved.
- The final image is decoded and saved the way mflux does it.

To try it:

```bash
uv tool install mflux --with-executables-from mflux-taef
mflux-generate-z-image-turbo-taef --prompt "a lighthouse on a cliff at dusk" --steps 8 --seed 42
```

## Install

It needs Apple Silicon, Python 3.11 or newer and mflux 0.24 or newer. Installing the package brings in mlx-taef 0.9.0
or newer.

The `uv tool install` line above is the recommended setup: mflux and this package share one tool environment, so you
get mflux's commands and the two TAEF commands side by side. In a virtual environment that already has mflux:

```bash
pip install mflux-taef
```

The first run downloads the decoder and converts it for MLX; later runs reuse it.

## Usage

The example above uses Turbo. The Turbo command runs Z-Image Turbo; the base command runs Z-Image, and Z-Image Turbo
too, as `mflux-generate-z-image` does. Every `mflux-generate-z-image-turbo` option works the same way. For Z-Image
base:

```bash
mflux-generate-z-image-taef --prompt "a lighthouse on a cliff at dusk" --steps 50 --guidance 4.0 --seed 42
```

Before each image the command prints where its preview goes, for example
`TAEF preview: image.preview.png, every step (zimage decoder)`.

Three options control the preview:

| Option | Default | What it does |
|---|---|---|
| `--taef-preview PATH` | `<output name>.preview.png`, next to the output image | Where the preview goes: a `.png`, `.jpg`, `.jpeg` or `.webp` file (any letter case). `PATH` may contain `{seed}`. |
| `--taef-every N` | every step | Update the preview every `N` steps; `N` is 1 or more. |
| `--taef-frames` | off | Keep every step as its own file, `<preview name>_stepNN.<suffix>`. |

`--taef-frames` writes every step, so it can't be combined with `--taef-every`. `NN` counts the steps this run
executed, so an image-to-image run, which starts partway through the schedule, numbers from its own first step.

### Where the files go

By default the preview sits next to the final image: for `--output out.png` it is `out.preview.png`. With several
seeds, mflux adds `_seed_<n>` to the output name, so the previews get it too.

An explicit `--taef-preview PATH` is one live file, and each seed overwrites it in turn, so reopen the file to see the
latest preview. Put `{seed}` in `PATH` to get one file per seed instead. With `--taef-frames`, several seeds and no
`{seed}` in `PATH`, `_seed_<n>` is added to the end of the name, so each seed keeps its own `..._seed_<n>_stepNN...`
files. The line the command prints before each seed shows the real path for that seed.

### Previews and `--stepwise-image-output-dir`

mflux's `--stepwise-image-output-dir` decodes every step with the model's full VAE and keeps every step plus a
composite image. A preview goes through the tiny decoder into one file. mlx-taef's
[comparison page](https://github.com/IonDen/mlx-taef/blob/main/COMPARISON.md) has the published speed of the decode
step and the similarity to the full VAE for Z-Image; this package adds no decode-speed figure of its own.

The two options can run in the same command: mflux writes its step images to its directory and this package writes the
preview file or frames to the preview path.

## Memory at 1024×1024

The live preview runs its own small decoder during the run, so it uses extra memory at any size. If memory is tight,
add `--low-ram` or `--mlx-cache-limit-gb 1` to the TAEF command. `--mlx-cache-limit-gb N` limits the cache where MLX
keeps freed buffers to N GB once the weights are loaded. `--low-ram` limits it to 1 GB and, on a single-seed run, also
frees the transformer before the final decode. Both flags are mflux's own options and apply to the plain mflux command
too. Nothing changes by default: you choose the flag.

When the image is 1024×1024 pixels or larger in total (mflux's default size included) and you gave neither flag,
the TAEF commands print one line on stderr before the weights load, once per run. It names the two flags, points to
this section and sets nothing for you.

The measured memory with and without the flags, the conditions, and how to repeat the measurement are on the
[memory page](https://github.com/mflux-community/mflux-plugins/blob/main/taef/docs/memory.md). It also records the
time: at 1024×1024 the preview added 1 to 2 seconds per run in the medians.

## What the command checks

The command checks your request before it loads the model. When it refuses a request, it stops with exit code 2 and a
message that says why. It refuses:

- `--taef-every` below 1;
- a preview file that doesn't end in `.png`, `.jpg`, `.jpeg` or `.webp`;
- a `--taef-preview` with a `{...}` field other than `{seed}`, or a `{seed}` field with anything but a width of one to
  three digits, optionally followed by `d`;
- `--taef-every` together with `--taef-frames`;
- a `--taef-preview` path that is an existing directory or a symbolic link, and with `--taef-frames` the same for
  the `<preview name>_stepNN.<suffix>` files in that folder;
- a preview file name longer than 255 bytes;
- a preview path that names the same file as `--output` (or any seed's output), ignoring letter case. Without this
  check the last preview would take the name, and mflux would save the final image under another one;
- a `--model` that is not one of mflux's names, not a local path that exists and not a Hugging Face repo id
  (`org/model`). On an mflux whose model-path rules differ from the checked release, the name is left to mflux;
- anything mflux's argument checks refuse before it loads anything, with mflux's own message.

The first three (the `--taef-every` value, the file ending and the `{...}` fields) also tell you to run the plain mflux
command to generate without previews; the others only explain the problem. The
[details page](https://github.com/mflux-community/mflux-plugins/blob/main/taef/docs/details.md) has the exact rules for
`{seed}` widths, frame names and output-name clashes, and the checks mflux makes while it loads the model.

Exit codes:

- 0: the run finished, you pressed Ctrl-C during generation (the last preview stays on disk), or the prompt file
  couldn't be read (the message says so; the exit code is still 0).
- 1: the decoder couldn't be prepared (checked before the model loads; it prints `could not prepare the TAEF preview
  decoder`), or the model failed to load (mflux's error and traceback), or the run failed after the model loaded (the
  traceback is printed).
- 2: the plugin's checks or mflux's argument checks refused the request before the model loaded.
- SIGTERM: the process ends by signal 15 (a shell shows 143). On mflux 0.24.0 it ends at once. On mflux 0.25.0, once
  the model has loaded and generation is about to start, the first SIGTERM stops the run at the end of the current step
  or of the next one, with no image for that seed or any later one. An image already being decoded or saved is
  finished, and previews already written stay. An earlier SIGTERM, or a second one, ends the command at once.

If a preview fails during a run (a decode error, a folder you can't write to), the command prints one warning on
stderr, stops previews for that seed and finishes the image. The plugin writes nothing into the image's metadata or the
`--make-conf` sidecar, so the final image's metadata is what the plain command writes.

## Checked on real weights

On 2026-11-09, with mflux 0.24.0, the saved image of each single-seed 512×512 run was pixel-identical to the plain
mflux command's (checked by hand, no committed record). The commands, the machine and every result are on the
[details page](https://github.com/mflux-community/mflux-plugins/blob/main/taef/docs/details.md). No run on real weights
has been made on mflux 0.25.0.

## What it doesn't do

- No fast final decode. The tiny decoder is for previews; the saved image still uses the model's VAE. On a single-seed
  run, mflux's own `--low-ram` frees the transformer before that decode. mflux decodes in row strips by default, and
  `--vae-full-precision` switches that off.
- No composite image, GIF or video, no terminal or window display, and no record in the image's metadata.
- No prediction previews for Z-Image: mflux doesn't pass the model's prediction to Z-Image callbacks, so the preview
  decodes the latent.
- No FLUX.1, FLUX.2, Qwen-Image or other model families yet (Qwen-Image 2.1 included).
- No command that combines TAEF with TeaCache (see the next section).

## With mflux-teacache

The two plugins install into one environment, because each adds only its own part of the `mflux.extras` namespace:

```bash
pip install mflux-taef mflux-teacache
```

They don't combine on the command line: `mflux-generate-z-image-teacache` has no `--taef-preview`, and the TAEF
commands don't skip steps. The libraries do work together from Python. TeaCache supports Z-Image base, not Turbo.

On mflux 0.24.0, `quantize=8` below quantizes the original weights at load, which is what TeaCache was measured on.
mflux 0.25.0 loads a published 8-bit copy instead, unless the Hugging Face cache holds the complete original weights
and not that copy; TeaCache has not been measured on the copy. To get the original weights there, add
`model_path="Tongyi-MAI/Z-Image"` to the `ZImage(...)` call.

```python
from pathlib import Path

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.z_image.variants.z_image import ZImage
from mlx_taef.integrations.mflux import LivePreviewCallback
from mlx_teacache import apply_teacache

model = ZImage(model_config=ModelConfig.z_image(), quantize=8)
handle = apply_teacache(model)
preview = LivePreviewCallback(flux=model, every=1, save_to=Path("preview.png"))
model.callbacks.register(preview)
image = model.generate_image(
    seed=42, prompt="a lighthouse on a cliff at dusk", width=512, height=512, guidance=4.0, num_inference_steps=50
)
image.save("out.png")
```

## Versions

Any mflux from 0.24 on installs; the package sets no upper limit. What changed in each release is in
[CHANGELOG.md](https://github.com/mflux-community/mflux-plugins/blob/main/taef/CHANGELOG.md).

## About

mflux-taef lives in the `taef/` folder of [mflux-plugins](https://github.com/mflux-community/mflux-plugins), the plugin
repository of the mflux-community organization. Denis Ineshin maintains it. The tiny decoder is in mlx-taef, a separate
Python library by the same author; this package connects it to mflux's command line.

## Development

From the `taef/` folder of an mflux-plugins checkout:

```bash
uv sync --locked
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check src
```

The tests use stand-ins for the model and a random decoder, and never download weights. `AGENTS.md` describes the
package layout and its rules.

## License

Apache-2.0. `NOTICE` lists the code this package copies from mflux, which is MIT-licensed.

## Questions and bugs

Questions and bugs go to the [Issues of mflux-plugins](https://github.com/mflux-community/mflux-plugins/issues).
