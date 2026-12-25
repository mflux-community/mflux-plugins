# mflux-teacache details

This page holds the reference detail for [mflux-teacache](https://github.com/mflux-community/mflux-plugins/blob/main/teacache/README.md): what TeaCache was tuned on, and what the commands change.

## What TeaCache was tuned on

TeaCache's settings for Qwen-Image-2512, the 0.25 default threshold included, come from runs of the recipe shown in
the [Qwen-Image page](qwen-image.md): the original weights quantized to 4-bit at load, 768×768, 50 steps and guidance
4.0. The Qwen-Image command's own defaults differ from it: mflux runs 1024×1024, 20 steps and guidance 3.5 unless you
pass other values. Without `-q`, mflux 0.24.0 runs the weights in bfloat16, and mflux 0.25.0 usually loads an
mflux-community copy chosen by the Mac's memory. Those settings run, but how many steps TeaCache skips at 1024×1024, in
bfloat16 or on a copy, and how close the image stays to a plain mflux run, has not been measured. The 512×512 `-q 4`
run on mflux 0.24.0, described on the [Qwen-Image page](qwen-image.md), is a check on real weights; it covers none of
the three. The command doesn't warn about these settings. It warns about the checkpoint, as described on the
[Qwen-Image page](qwen-image.md).

TeaCache's settings for Z-Image, the 0.12 default threshold included, come from runs of one recipe: the
`Tongyi-MAI/Z-Image` checkpoint quantized to 8-bit at load, 512×512, 50 steps and guidance 4.0. The example in the
[README's Usage section](https://github.com/mflux-community/mflux-plugins/blob/main/teacache/README.md#usage) uses
this recipe on mflux 0.24.0. On mflux 0.25.0, add `--model Tongyi-MAI/Z-Image` to it, because `-q 8` alone usually loads
the pre-quantized copy; the Usage section lists the exceptions. Without `--width 512 --height 512`, mflux would run its
default size of 1024×1024, outside the recipe. Leave out `--guidance` and mflux 0.24 and 0.25 run Z-Image at guidance 0,
with classifier-free guidance off.

The settings were fitted on mflux's float32 hidden stream. mflux 0.24 and 0.25 run Z-Image in bfloat16 by default. On
the bfloat16 stream, at the 512×512, 50-step, guidance 4.0 recipe, the default threshold skipped a few fewer steps than
on the float32 stream, and the image stayed very close to plain mflux, according to the
[Z-Image page](https://github.com/IonDen/mlx-teacache/blob/main/docs/variants/z-image-base.md) in the mlx-teacache
repository. That run was on mflux's main branch after the 0.21.0 release; its script and record were not kept, and it
was not repeated on mflux 0.24. Add `--float32` to run on the stream the settings were fitted on.

Other guidance values, step counts, sizes, LoRAs and precisions all run. How many steps TeaCache skips there, and
how close the image stays to a plain mflux run, has not been measured. The command doesn't warn about these, apart
from the short step counts described in the
[README's Usage section](https://github.com/mflux-community/mflux-plugins/blob/main/teacache/README.md#usage). It
warns about the checkpoint only when it is neither `Tongyi-MAI/Z-Image` nor one of the copies listed there, and it
warns about `--compute-precision`.

## What it changes

The command patches the loaded model in memory. For Z-Image it replaces the model's prediction step with
mlx-teacache's gated version; for Qwen-Image it swaps the transformer for a wrapper that does the gating. Nothing on
disk changes, and mflux's own commands behave exactly as before. mflux's
shell completions list only mflux's own commands.

Each image records what TeaCache did, next to mflux's usual metadata: `teacache_threshold`,
`teacache_skipped_steps`, `teacache_active_steps`, `teacache_variant`, `teacache_version` (the mlx-teacache
version), `teacache_plugin_version` (the mflux-teacache version), `teacache_decision_rule_revision` (the revision of
mlx-teacache's skip rule) and `teacache_mflux_version` (the installed mflux package version). The last key is left
out when mflux's package metadata is missing, as in a source checkout on the path; mflux's own `mflux_version` key
can still be there in that case. Replaying a TeaCache image with plain mflux and
`-C` produces the plain run, without TeaCache. Replaying it with this command uses the model's default threshold
unless you pass `--teacache-threshold` again, because the `teacache_*` keys are not read back.

One more thing about replay on Qwen-Image: mflux 0.24.0 writes `"guidance": null` into the sidecar of a Qwen-Image
image, so `-C` replays it at guidance 3.5 whatever the original run used.
mflux 0.25.0 fixes this ([mflux PR 952](https://github.com/mflux-community/mflux/pull/952)) for images made on 0.25.0.
The sidecar of an image made on 0.24.0 still holds `null`, so 0.25.0 also replays it at 3.5 unless you pass
`--guidance` again.
