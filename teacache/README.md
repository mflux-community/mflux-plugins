# mflux-teacache

By default, [mflux](https://github.com/mflux-community/mflux) on Apple Silicon runs the model's transformer, its main network, in full at every step. This package adds TeaCache: it skips that run when a step's input barely changed, reusing an earlier result, so an image can finish sooner. On the settings it was tuned for, recorded images stayed close to the plain command's, not identical.

You need this if you run Z-Image or Qwen-Image-2512 with mflux and accept a close image.

- Use `mflux-generate-z-image-teacache` or `mflux-generate-qwen-teacache` instead of the plain command; other options stay the same.
- A request TeaCache cannot run stops with exit code 2 before any weights load.
- Read what TeaCache did in each image's metadata.
- Raise `--teacache-threshold` to skip more steps; the image moves further from the plain command's.

```bash
uv tool install mflux --with-executables-from mflux-teacache
mflux-generate-z-image-teacache --prompt "a lighthouse on a cliff at dusk" --width 512 --height 512 --steps 50 --guidance 4.0 --seed 42 -q 8
```

Each command takes every option of the [mflux](https://github.com/mflux-community/mflux) command it mirrors (`mflux-generate-z-image` and `mflux-generate-qwen`) and runs mflux's own loading and generation steps, with TeaCache step skipping from [mlx-teacache](https://github.com/IonDen/mlx-teacache) turned on in between.

mflux-teacache lives in the `teacache/` folder of
[mflux-plugins](https://github.com/mflux-community/mflux-plugins), the plugin repository of the mflux-community
organization. Denis Ineshin maintains it. The step skipping itself is in
[mlx-teacache](https://github.com/IonDen/mlx-teacache), a separate Python library by the same author; this package
connects it to mflux's command line.
[Versions](https://github.com/mflux-community/mflux-plugins/tree/main/teacache#versions) lists the mflux releases it
installs with.

## Install

The recommended setup puts mflux and this package in one tool environment:

```bash
uv tool install mflux --with-executables-from mflux-teacache
```

You get mflux's commands and the two TeaCache commands side by side, and `mflux-capabilities` lists all of them. In a virtual environment that
already has mflux:

```bash
pip install mflux-teacache
```

`uv tool install mflux-teacache` on its own works too, but it builds a second mflux environment and puts only this
package's commands on your path.

## Usage

This section shows the Z-Image command; most of it applies to both commands. Qwen-Image has its own section below.

```bash
mflux-generate-z-image-teacache --prompt "a lighthouse on a cliff at dusk" --width 512 --height 512 --steps 50 --guidance 4.0 --seed 42 -q 8
```

The other `mflux-generate-z-image` options work as they do in mflux. Leave out `--guidance` and mflux 0.24 runs Z-Image at guidance 0, with classifier-free guidance off. After each image the command prints a line such as
`TeaCache: skipped <k> of <n> steps (threshold 0.12)`.

`--teacache-threshold VALUE` replaces the model's calibrated threshold. It must be greater than 0 and at most 1.
A higher value skips more steps and moves the image further from a plain mflux run.

mflux also has a `--step-cache-ratio` flag (alias `--teacache-ratio`), on the Qwen-Image 2.1 command. It is a
different feature: a fixed share of steps reused by mflux's own step cache. That step cache is not an option on the
Z-Image or Qwen-Image commands.

On the Z-Image command, `--compute-precision` is accepted with a warning: in mflux 0.24 the only value is `float16`, and TeaCache's skip
decisions and image quality have not been measured with it. It changes only mflux's attention and feed-forward math;
TeaCache's cached results keep the model's own precision.

The command checks your request before it loads any weights. When TeaCache can't run it, the command stops with
exit code 2 and a message that points to the plain mflux command. That happens for:

- a model TeaCache doesn't support on this command, such as `--model z-image-turbo` (the message lists the
  supported models);
- a `--model` name mflux can't resolve, such as `flux-dev`: it is no existing path and not in `org/model` shape (the
  message lists the supported names). A local path that exists and any `org/model` name still run; a repo that
  doesn't exist is only found at the download. On an mflux whose name rules differ from the checked release, the name
  is left to mflux. A missing path restored with `-C` names the file it came from;
- a distilled few-step model, where there is nothing to skip;
- a threshold outside 0 to 1;
- mflux's step cache. Neither command has a step-cache option. A command added later for a model that does have one
  would refuse it, also when `-C` restores it;
- too few steps. The first and last steps always run. 2 or fewer active steps are refused. With 3, the run is accepted
  but skips nothing, and TeaCache prints a warning saying so. An image-to-image run counts only the steps it actually
  runs, so a high strength in `--image PATH STRENGTH` can leave too few (strength 1.0 leaves none).

A checkpoint other than the one TeaCache was tuned on (a finetune, a third-party repo) runs with a warning, because
the skips may not suit it. The mflux-community copies of `Tongyi-MAI/Z-Image` (`mflux-community/z-image-base-mflux-q3`,
`-q4`, `-q5`, `-q6`, `-q8` and `-bf16`) are the same model at other precisions (8-bit and lower, or bf16). They run
without the checkpoint warning. TeaCache's settings were measured only at 8-bit, so on the other precisions its skip
counts and image quality are unmeasured. The `z-image-turbo-*` copies are Z-Image Turbo, which this command refuses.

TeaCache's settings were tuned on one recipe per model. For Z-Image it is `Tongyi-MAI/Z-Image` at 8-bit, 512×512,
50 steps and guidance 4.0. For Qwen-Image-2512 it is `-q 4`, 768×768, 50 steps and guidance 4.0. Each command's own
defaults lie outside its recipe: mflux defaults to 1024×1024, and the Qwen command also defaults to 20 steps,
guidance 3.5 and bfloat16 without `-q`. Other values run, and the command does not warn about them, apart from the
short step counts above, but how many steps TeaCache skips there, and how close the image stays to a plain mflux run,
has not been measured. For Z-Image, add `--float32` to run on the float32 stream the settings were fitted on; mflux
0.24's default is bfloat16. More on what TeaCache was tuned on is on the
[details page](https://github.com/mflux-community/mflux-plugins/blob/main/teacache/docs/details.md).

If something fails after the model has loaded, the command prints the error's traceback and exits with code 1.

## Qwen-Image

```bash
mflux-generate-qwen-teacache --prompt "a red apple on a wooden table" --width 768 --height 768 --steps 50 --guidance 4.0 --seed 42 -q 4
```

`mflux-generate-qwen-teacache` takes every option of `mflux-generate-qwen`, plus `--teacache-threshold`. The same kinds
of refusal, exit codes and skip line apply. Its default threshold is 0.25.

The command runs Qwen-Image-2512, the model that `--model qwen-image` loads (the default) and that `qwen`,
`qwen-image-2512` and `qwen-2512` name as well. Before you run it:

- With `-q 4` on a 32 GB Mac, the model load reaches about the GPU memory macOS recommends, or a little above it, and
  the Mac swaps during the load. Plain `mflux-generate-qwen` peaks the same, and `--low-ram` does not lower that peak.
  Close other apps first, and run one seed per command, because two seeds in one command use more memory.
- The original Qwen-Image checkpoint (`--model Qwen/Qwen-Image` and the mflux-community copies of it) is refused with
  exit code 2 before any weights load, because TeaCache would apply settings fitted on another model. To run it, use
  mlx-teacache from Python; the code is on the
  [Qwen-Image page](https://github.com/mflux-community/mflux-plugins/blob/main/teacache/docs/qwen-image.md).
- `Qwen/Qwen-Image-2512` runs without a warning, and so do its mflux-community copies. Any other path or repo runs
  with one. TeaCache was tuned on `-q 4`. The copies are pre-quantized, so their skip counts and image quality are
  unmeasured, as they are for any other `-q` value, which also runs without a warning.

The real-weights checks, the memory notes and the notes on checkpoints are on the
[Qwen-Image page](https://github.com/mflux-community/mflux-plugins/blob/main/teacache/docs/qwen-image.md).

## Supported models

| Command | `--model` | Default threshold |
|---|---|---|
| `mflux-generate-z-image-teacache` | `z-image` (the default) | 0.12 |
| `mflux-generate-qwen-teacache` | `qwen-image` (the default), `qwen`, `qwen-image-2512`, `qwen-2512` | 0.25 |

Z-Image Turbo is not supported: the command refuses it as an unsupported model. Other model families get a command
once their mflux command has the same load-and-generate steps.

## What it changes

The command patches the loaded model in memory. Nothing on disk changes, and mflux's own commands behave exactly as
before.

Each image records what TeaCache did in `teacache_*` metadata keys next to mflux's usual metadata: the threshold,
the skipped and active steps, and the versions involved. Replaying a TeaCache image with `-C` in plain mflux produces
the plain run, without TeaCache. Replaying it with this command uses the model's default threshold unless you pass
`--teacache-threshold` again, because the `teacache_*` keys are not read back. On Qwen-Image with mflux 0.24.0, `-C`
replays at guidance 3.5 whatever the original run used, so a run with another guidance does not replay exactly.
mflux fixed this on its main branch ([mflux PR 952](https://github.com/mflux-community/mflux/pull/952)); no release
carries the fix yet. The full key list is on the
[details page](https://github.com/mflux-community/mflux-plugins/blob/main/teacache/docs/details.md).

For measured speedups, see the
[mlx-teacache benchmarks page](https://github.com/IonDen/mlx-teacache/blob/main/docs/benchmarks.md). Its Z-Image
figure was measured on mflux 0.18.0, its Qwen-Image row is the original checkpoint, and it has no speed measurement
for Qwen-Image-2512 yet.

## Versions

- Python 3.11 or newer, on Apple Silicon.
- mflux 0.24 or newer, with no upper limit. 0.24 is the first mflux that imports with Pillow 13, which a fresh
  install picks. On Python 3.10 the installer keeps version 0.1.2 of this package. On mflux 0.23, installing or
  upgrading to this release also upgrades mflux to 0.24; to stay on 0.1.2, pin `mflux-teacache==0.1.2`.
- mlx-teacache 0.18.1 or newer. Older mlx-teacache versions stop every Z-Image run with a `TypeError` on an mflux that
  carries [mflux PR 1021](https://github.com/mflux-community/mflux/pull/1021), which is on mflux's main branch after
  0.24.0 and in no release as of 2026-11-26. Through this package's command that is a traceback and exit code 1, with
  no image, after the weights load. What protects you is mlx-teacache 0.18.1 or newer: an environment that upgrades
  mflux to a release with that change and keeps an older mlx-teacache fails every Z-Image run. Run
  `pip install -U mflux-teacache`, which brings mlx-teacache 0.18.1 or newer with it. The Qwen-Image command is not
  affected.
- mlx-teacache's `[mflux]` extra is `mflux>=0.24`, and 0.18.1 lists mflux 0.24.0 as its newest checked release, so on
  0.24.0 there is no warning. On a newer mflux either command runs and prints a warning that the installed mflux is
  newer than the checked one, and TeaCache still applies. This holds as long as mflux keeps the command steps this
  package wraps; a daily test against mflux's main branch catches changes. Under `python -W error`, that warning
  becomes an error.

What was run: the offline tests (fakes and a tiny random transformer, for both models) cover mflux 0.24.0 with
mlx-teacache 0.18.1, and mflux main at commit e62f996 (2026-11-26) with mlx-teacache 0.18.1. The Qwen-Image runs on real
weights on mflux 0.24.0 were measured with mlx-teacache 0.14.0 and have not been repeated on a newer mlx-teacache. The
Z-Image command has only the offline tests.

mflux's other options pass through unchanged, `--float32` on the Z-Image command included.

What changed in each release is in
[CHANGELOG.md](https://github.com/mflux-community/mflux-plugins/blob/main/teacache/CHANGELOG.md).

## Questions and bugs

Questions and bug reports go to the
[mflux-plugins issues](https://github.com/mflux-community/mflux-plugins/issues).

## Development

From the `teacache/` folder of an mflux-plugins checkout:

```bash
uv sync --locked
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check src
```

The tests use stand-ins for the model and never download weights. `AGENTS.md` describes the package layout and its
rules.

## License

Apache-2.0. `NOTICE` lists the code this package copies from mflux, which is MIT-licensed.
