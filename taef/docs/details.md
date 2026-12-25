# mflux-taef details

Reference detail for the [mflux-taef README](https://github.com/mflux-community/mflux-plugins/blob/main/taef/README.md):
the checks on real weights and the full refusal rules.

## Checked on real weights

These runs were checked by hand on 2026-11-09, and no record of them is committed. The committed 2026-11-17 memory run
([memory page](memory.md)) also compared the saved images, with and without the preview, at 1024×1024 in six settings,
and they were identical.

On 2026-11-09 the TAEF commands below ran on real weights, and the single-seed 512×512 ones were compared with the
plain mflux command with the same options. The machine was an Apple M1 Max with 32 GB, macOS 27.2, Python 3.13,
mflux 0.24.0 and mlx-taef 0.9.0. The prompt was "a red apple on a wooden table" and the seed 42. The models were
`mflux-community/z-image-turbo-mflux-q4` and `mflux-community/z-image-base-mflux-q4`. The first two lines are the plain
commands the TAEF images were compared with; the rest are the TAEF commands:

```bash
mflux-generate-z-image-turbo --model mflux-community/z-image-turbo-mflux-q4 --prompt "a red apple on a wooden table" --steps 8 --seed 42 --width 512 --height 512 --output image.png
mflux-generate-z-image --model mflux-community/z-image-base-mflux-q4 --base-model z-image --prompt "a red apple on a wooden table" --steps 20 --guidance 4.0 --low-ram --seed 42 --width 512 --height 512 --output image.png
mflux-generate-z-image-turbo-taef --model mflux-community/z-image-turbo-mflux-q4 --prompt "a red apple on a wooden table" --steps 8 --seed 42 --width 512 --height 512 --output image.png
mflux-generate-z-image-turbo-taef --model mflux-community/z-image-turbo-mflux-q4 --prompt "a red apple on a wooden table" --steps 8 --seed 42 --width 512 --height 512 --output image.png --taef-frames
mflux-generate-z-image-turbo-taef --model mflux-community/z-image-turbo-mflux-q4 --prompt "a red apple on a wooden table" --steps 8 --seed 42 43 --width 512 --height 512 --output image.png
mflux-generate-z-image-taef --model mflux-community/z-image-base-mflux-q4 --base-model z-image --prompt "a red apple on a wooden table" --steps 20 --guidance 4.0 --low-ram --seed 42 --width 512 --height 512 --output image.png --taef-every 5
mflux-generate-z-image-taef --model mflux-community/z-image-base-mflux-q4 --base-model z-image --prompt "a red apple on a wooden table" --steps 8 --guidance 4.0 --seed 42 --width 1024 --height 1024 --output image.png
```

- Turbo, 512×512: the TAEF image was pixel-identical to the plain one, and a 512×512 preview was written. With
  `--taef-frames` the image was identical again, and 8 per-step preview files were written instead of the single
  preview.
- Turbo with `--seed 42 43`: the seed-42 image was identical to the single-seed plain image, and each seed got its own
  preview.
- Base, 512×512, with `--low-ram` and `--taef-every 5`: the image was identical to the plain one, and a preview was
  written.
- Base, 1024×1024: the TAEF command finished and wrote the image and a 1024×1024 preview.
- Ctrl-C after step 3 of 8 (the Turbo 512×512 TAEF command): mflux printed "Stopping image generation at step", the
  exit code was 0, no image was written, and the preview stayed on disk.

For memory at 1024×1024, see [the memory page](memory.md).

## What the command refuses, in full

The command checks your request before it loads the model. When it refuses a request, it stops with exit code 2 and a
message that says why. These refusals also tell you to run the plain mflux command to generate without previews:

- `--taef-every` below 1;
- a preview file that doesn't end in `.png`, `.jpg`, `.jpeg` or `.webp`;
- a `--taef-preview` with a `{...}` field other than `{seed}`, or a `{seed}` field with more than a width. `{seed}`
  takes a width of one to three digits (padded with spaces, or with zeros when it starts with 0), optionally followed
  by `d`, so `{seed:04d}` and `{seed:3}` run. A conversion such as `{seed!r}`, a bare `{seed:d}`, any other spec and a
  width of more than three digits (`{seed:0004}` included) are refused.

These refusals only explain the problem:

- `--taef-every` together with `--taef-frames`;
- a `--taef-preview` path that is an existing directory or a symbolic link. The check runs before anything loads. With
  `--taef-frames` the same goes for an existing directory or symbolic link at any `<preview name>_stepNN.<suffix>`
  frame name in the preview's folder;
- a preview file name over 255 bytes, which is the most a file name can have. A `{seed:999}` width can reach that. With
  `--taef-frames` the longest frame name is measured. Without this check the model would load and the first save would
  fail, which turns the preview off;
- a preview path that names the same file as `--output`, or, with several seeds, as any seed's output (for example
  `--seed 2 12 --output a.png --taef-preview 'a_seed_1{seed}.png'`). The match ignores letter case, because a default
  macOS volume does. With `--taef-frames` the preview path itself is never written, so `--output` is compared with the
  `<preview name>_stepNN.<suffix>` frame names instead. Without this check the last preview would take the name, and
  mflux would save the final image under another one;
- a `--model` that is not one of mflux's names, not a local path that exists and not a Hugging Face repo id
  (`org/model`). On an mflux whose model-path rules differ from the checked release, the name is left to mflux. A
  missing path restored with `-C` names the file it came from;
- anything mflux's argument checks refuse before it loads anything, with mflux's own message.

### Checks made while the model loads

Checks mflux makes while it loads the model end with mflux's own error, a traceback and exit code 1, as with the plain
mflux command. On mflux 0.25.0, the Turbo command has such checks for `--ssd-stream`: it stops when the run also has a
`-q` bit width (3, 4, 5, 6 or 8; `-q 16`, `bf16`, `none`, `off` and `0` pass), `--compute-precision`, or a LoRA without
`--no-bake-lora`. A setting that `-C` restores from an earlier image counts too.

Without `-q`, the bit-width check does not apply, and for a built-in model mflux usually streams the published copy it
picks by the Mac's memory. Below 64 GB that copy is quantized, and mflux's Z-Image README says that streaming a
quantized model has not been run. To stream the unquantized weights, name the copy from that README's example:
`--model mflux-community/z-image-turbo-mflux-bf16`.
