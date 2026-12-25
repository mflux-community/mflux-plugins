# mflux-teacache on Qwen-Image

This page holds the Qwen-Image checks, the memory notes and the notes on checkpoints for [mflux-teacache](https://github.com/mflux-community/mflux-plugins/blob/main/teacache/README.md). The example below is the Qwen-Image command from the README.

```bash
mflux-generate-qwen-teacache --prompt "a red apple on a wooden table" --width 768 --height 768 --steps 50 --guidance 4.0 --seed 42 -q 4
```

## Real-weights checks

On mflux 0.24.0, the example above uses the recipe the default threshold (0.25) was tuned on: 768×768, 50 steps,
guidance 4.0 and the original weights quantized to 4-bit at load (`-q 4`). On mflux 0.25.0, add
`--model Qwen/Qwen-Image-2512` to it, because `-q 4` alone usually loads the pre-quantized copy. The
[README's Usage section](https://github.com/mflux-community/mflux-plugins/blob/main/teacache/README.md#usage) lists the
exceptions.

In a sweep of that recipe on mflux 0.23.0, mlx-teacache skipped 29 of the 48 steps eligible for skipping (the first and
last of the 50 always run), at an SSIM of 0.969 against plain mflux. SSIM compares two images; 1.0 means identical. The
sweep's
[record](https://github.com/IonDen/mlx-teacache/blob/main/_artifacts/sweeps/qwen-image-2512_plain-q4_2026-10-20.json)
names no MLX or mflux version, hardware or commit. mflux 0.23.0 and MLX 0.32.2 are known only from mlx-teacache's lock
file at commit b883378, and the runs used a working commit that was not kept. The figures come from one prompt and one
seed; the
[Qwen-Image-2512 page](https://github.com/IonDen/mlx-teacache/blob/main/docs/variants/qwen-image-2512.md) in the
mlx-teacache repository has the full sweep.

The command was also run on real weights, on a 32 GB M1 Max with mflux 0.24.0 and mlx-teacache 0.14.0: `-q 4`,
seed 42, one prompt, 512×512, at 20 steps (mflux's default guidance, no `--guidance`) and at 50 steps (guidance 4.0),
with the default threshold. The command skipped steps in both runs, and the 20-step image stayed close to the one from
plain `mflux-generate-qwen` with the same flags. These are the two commands for the 20-step run:

```bash
mflux-generate-qwen-teacache --prompt "a red apple on a wooden table" --steps 20 --width 512 --height 512 -q 4 --seed 42
mflux-generate-qwen --prompt "a red apple on a wooden table" --steps 20 --width 512 --height 512 -q 4 --seed 42
```

At 50 steps, the Python API (`QwenImage` plus `apply_teacache`) gave an image pixel-identical to the command's own
50-step image, with the same number of skips. `--low-ram` skipped as many steps as the default 20-step run and gave
an image pixel-identical to it. An image-to-image run (`--image <file> 0.6`, 20 steps) judged only the steps mflux
runs, and skipped some of them. Replaying a `--low-ram` run at the default guidance from its metadata file with
`mflux-generate-qwen-teacache -C` gave an image pixel-identical to the `--low-ram` run it replays. An image made on
mflux 0.24.0 with another guidance does not replay exactly (see [What it changes](details.md#what-it-changes)). Every
result comes from one run with one prompt and one seed.

Qwen-Image runs each step twice, once for the prompt and once for the negative prompt. TeaCache makes one skip
decision per step, and both runs follow it.

## Memory

These results are from mflux 0.24.0. On a 32 GB Mac, every single-seed run described above peaked while the model
loaded, at about the GPU memory macOS recommends for that Mac or a little above it. Plain `mflux-generate-qwen` peaked
the same. With the system and other apps on top, the Mac swapped during each load and then recovered. Close other apps
first.

With one seed, `--low-ram` and `--pid-decode` free the transformer before the image is decoded; the package's tests
check this. The peak was checked with `--low-ram` only, and `--low-ram` did not lower it: the peak comes at load, before
anything is freed. No peak was measured with `--pid-decode`. When several seeds are passed, mflux keeps the
transformer loaded.

Run one seed per command. Two seeds in one command (`--seed 42 43`) used clearly more memory than one, with or
without `--low-ram`. A memory limit stopped those runs before they finished, so the peak is not known. With more than one seed, mflux keeps the
transformer loaded between seeds (its memory saver frees it only for a single seed), so the first decode lands on top
of it. A plain `mflux-generate-qwen` two-seed run was not measured.

## The original Qwen-Image checkpoint

`--model Qwen/Qwen-Image` is refused, in any letter case, before any weights load. The same goes for the
`mflux-community/qwen-image-mflux-q3`, `-q4`, `-q5`, `-q6`, `-q8` and `-bf16` copies of it. mflux would load those
weights on its Qwen-Image-2512 settings, and TeaCache would then use the 2512 numbers on a model they were not fitted
on. The refusal exits with code 2 and names the Python route below.

To run the original checkpoint with TeaCache, use mlx-teacache from Python:

```python
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage
from mlx_teacache import apply_teacache

model = QwenImage(model_config=ModelConfig.from_name("Qwen/Qwen-Image"), quantize=4)
handle = apply_teacache(model)
```

mlx-teacache then picks the original checkpoint's own settings, with a default threshold of 0.30.

## Other checkpoints

`Qwen/Qwen-Image-2512` and the mflux-community copies of it (`mflux-community/qwen-image-2512-mflux-q3`, `-q4`, `-q5`,
`-q6`, `-q8` and `-bf16`) run without the checkpoint warning. Any other `--model` path or repo, a finetune or a local
folder, gets that warning, which names `Qwen/Qwen-Image-2512`, because the command cannot tell what is in it. A local
folder that holds the original Qwen-Image gets it too, not the refusal.

The pre-quantized copies, the unquantized weights and any `-q` value other than 4 are the same model, but TeaCache's
skip counts and image quality there are unmeasured. That includes a copy mflux 0.25.0 loads without being asked for it
by name.
