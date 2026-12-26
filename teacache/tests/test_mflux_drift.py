"""Pins the parts of mflux's Z-Image and Qwen-Image commands this package calls or copies.

Every pinned value is recorded once per mflux source it was reviewed against, under a label that names that source
(a release, or a main commit and the review date). A value no label holds fails. When one fails after an mflux
update: read mflux's diff of the command's file (src/mflux/models/z_image/cli/z_image_generate.py or
src/mflux/models/qwen/cli/qwen_image_generate.py), bring z_image.py or qwen_image.py (and _core.run, if the flow after
load() changed) in line with it, then add the values the failure messages print under a new label."""

import argparse
import ast
import functools
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import sys
import warnings
from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from _fakes import FakeZImage
from _fingerprint import ast_fingerprint, function_body_dumps, parser_fingerprint, statements_fingerprint_from
from mflux.cli.defaults import defaults
from mflux.cli.parser.parsers import CommandLineParser
from mflux.models.common.config.model_config import AVAILABLE_MODELS, ModelConfig
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.qwen.cli import qwen_image_generate
from mflux.models.qwen.cli.qwen_image_generate import QwenImageCommand
from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage
from mflux.models.z_image.cli import z_image_generate
from mflux.models.z_image.cli.z_image_generate import ZImageCommand
from mflux.models.z_image.variants.z_image import ZImage
from mflux.utils.generated_image import GeneratedImage
from mlx_teacache import match_variant

import mflux
from mflux.extras.teacache import _core, qwen_image, z_image

# The reviewed mflux source: PyPI 0.24.0 (tag v.0.24.0, commit 8a7fd0a), the oldest release this package supports.
# The Z-Image values were reviewed on 2026-10-28 and the Qwen-Image values on 2026-10-29, both on CPython 3.13. The
# test job in CI checks the digests of the locked mflux only, on CPython 3.11 and 3.13; the lock has moved past 0.24.0.
RELEASED_0_24 = "mflux v.0.24.0 released"
# mflux main has moved past 0.24.0, and the mflux-main CI job checks main, so main needs a label of its own. Reviewed:
# 17b47e9, where the only pinned part that moved since 0.24.0 is ZImage.generate_image: it now builds
# generation_parameters through ZImage._generation_parameters(), which adds "small_text_encoder": True when the model
# was built with Z-Image Turbo's --small-text-encoder; ZImageCommand.load never passes it. When an mflux release
# carries this change, that release gets its own label, and this one may then be dropped.
MAIN_17B47E9 = "mflux main 17b47e9, unreleased, reviewed 2026-11-08"
# Reviewed: e62f996 (2026-11-26). Since 17b47e9 the pinned parts that moved are ZImage.generate_image and
# ZImage._predict (mflux PR 1021, SSD streaming for Z-Image). ZImage gains ssd_stream (an __init__ keyword, default
# False); generate_image now builds its step as self._predict(self.transformer, compile_predict=not self.ssd_stream),
# and _predict(transformer, compile_predict=True) returns the eager step when compile_predict is False. Nothing else
# generate_image records changed, so FakeZImage.generate_image stands; LoopingFakeZImage.denoise passes compile_predict
# when the installed ZImage.generate_image passes it. _core.run never calls _predict: it loads through
# ZImageCommand.load and generates through ZImageCommand.generate, and both, main() and the Z-Image parser's options
# are unchanged here.
# mlx-teacache replaces model._predict, and only its releases from 0.18.1 accept compile_predict. ssd_stream is not
# reachable from the base Z-Image command: its parser has no --ssd-stream (parsers.py adds the option in a helper this
# parser does not call), and ZImageCommand.load does not pass ssd_stream, so the model keeps False and generate_image
# passes compile_predict=True. parsers.py's other changes against 0.24.0's: positive_float now refuses NaN and
# infinity, which reaches --mlx-cache-limit-gb; add_compute_precision_arguments and add_vae_full_precision_arguments
# gained an optional help-text parameter; a new --stream-lora helper; the --small-text-encoder help is reworded;
# parse_args sets steps_is_default when it fills in the default step count; and CommandLineParser.parse_args's
# --config-from-conf replay restores more fields, and now restores a recorded guidance of 0 too (mflux PR 952: it
# tested the recorded guidance for truth, now for None). On Z-Image that changes no image or warning: an unset
# guidance already reaches Config as 0.0. None of them moves a pinned part.
MAIN_E62F996 = "mflux main e62f996, unreleased, reviewed 2026-11-26"
# Reviewed: 6fd387f (2026-12-12). Every part pinned under e62f996 has the same value here. mflux PR 1029 put the
# GracefulShutdown.cli_entrypoint decorator on main() of both commands: once mflux's callbacks are registered, SIGTERM
# stops a run at the end of the current step or of the next one. The main() digests read a function's arguments and
# body, not its decorators, so they did not move. This package's commands carry it too, through _core.graceful_stop;
# tests/test_graceful_stop.py compares the two. With mflux PR 1039, -q also takes 16, bf16, none, off and 0, and a run
# without -q may load a pre-quantized copy chosen by the Mac's memory. Both reach this package's commands, through
# mflux's parser and load().
# OPTIONS and QWEN_OPTIONS hold option names, not the values an option takes, so QUANTIZE_ACTIONS pins how -q reads its
# value, and PREQUANTIZED_RESOLVE_DIGESTS pins the method that picks the weights.
# mflux PR 1001 dropped the all-True attention masks from the Z-Image transformer's forward, which no pin reads;
# mlx-teacache 0.18.1 still builds them in its copy of that forward, and an all-True mask hides nothing.
MAIN_6FD387F = "mflux main 6fd387f, unreleased, reviewed 2026-12-12"
# Reviewed: PyPI 0.25.0 (tag v.0.25.0, commit eeb5c9f), on 2026-12-24 on CPython 3.13. Every pinned part here has its
# 6fd387f value. This is the first release whose ZImage.generate_image passes compile_predict to _predict, and the first
# with the SIGTERM stop, which this package's commands have too, and with the pre-quantized loading.
# What that loading changes when --model names no other weights: from mflux 0.25.0, a run without -q loads a
# pre-quantized copy chosen by the Mac's memory (from 64 GB up the bf16 copy, which is not quantized), where 0.24.0
# loaded unquantized weights; -q N loads the published copy of that level, where 0.24.0 quantized the original weights
# at load. mflux still reads the original weights when --model names their repo; with -q none (or off, or 0); when -C
# replays an image made from them; when it bakes in a LoRA before quantizing; and when the Hugging Face cache holds all
# of the original weights but not the copy. TeaCache's thresholds were measured on weights quantized at load from the
# original repo (Z-Image 8-bit, Qwen-Image-2512 4-bit), not on these copies and not on unquantized weights.
# What else 0.25.0 gives this package's commands that no pin reads: by default, and not with --float32, Z-Image
# attention normalizes the queries and keys and applies RoPE to them in one Metal kernel (mflux PR 1009). Before the
# Z-Image text encoder runs, the prompt's padding tokens are cut; the encoder's last layer, whose output was never used,
# is skipped; and model.prompt_cache keeps the prompt embeddings, so the next seed with the same prompt does not encode
# it again (mflux PR 1042). The XMP metadata of a saved image now escapes the LoRA names and the model name too, not
# only the prompt (mflux PRs 990 and 994). Since 6fd387f, the --config-from-conf replay reads two more keys, auto_size
# and snapback, which no Z-Image or Qwen-Image text-to-image run records.
RELEASED_0_25 = "mflux v.0.25.0 released"
# The versions each reviewed source reports, in review order: the newest label is the last entry.
REPORTED_VERSIONS = {
    RELEASED_0_24: ("0.24.0",),
    MAIN_17B47E9: ("0.24.0",),
    MAIN_E62F996: ("0.24.0",),
    MAIN_6FD387F: ("0.24.0",),
    RELEASED_0_25: ("0.25.0",),
}

# The build_parser digests are parser_fingerprint values: they read the options and helper calls, and blank a help,
# help_text, description or epilog value only when it is a plain string literal, so rewording such a string moves no
# pin. The keyword itself still counts, and a value that is not a plain string (an f-string, a name, a + concatenation)
# still moves a pin when its source changes. The POST_LOAD digests are statements_fingerprint_from values, and every
# other digest is an ast_fingerprint value.
BUILD_PARSER_DIGESTS = {
    RELEASED_0_24: "dd5d356295c7d1b3",
    MAIN_17B47E9: "dd5d356295c7d1b3",
    MAIN_E62F996: "dd5d356295c7d1b3",
    MAIN_6FD387F: "dd5d356295c7d1b3",
    RELEASED_0_25: "dd5d356295c7d1b3",
}
MAIN_DIGESTS = {
    RELEASED_0_24: "1f3058eda927d0fe",
    MAIN_17B47E9: "1f3058eda927d0fe",
    MAIN_E62F996: "1f3058eda927d0fe",
    MAIN_6FD387F: "1f3058eda927d0fe",
    RELEASED_0_25: "1f3058eda927d0fe",
}
# ZImageCommand.load, which _core.run calls for the model: it builds the ZImage, calls VAEDecodeOptions.apply(args,
# model) and returns the model.
LOAD_DIGESTS = {
    RELEASED_0_24: "d91dfaa735845a7b",
    MAIN_17B47E9: "d91dfaa735845a7b",
    MAIN_E62F996: "d91dfaa735845a7b",
    MAIN_6FD387F: "d91dfaa735845a7b",
    RELEASED_0_25: "d91dfaa735845a7b",
}
# ZImage.generate_image, the method tests/_fakes.py's FakeZImage.generate_image reproduces up to the image record.
GENERATE_IMAGE_DIGESTS = {
    RELEASED_0_24: "88204535dc85b78e",
    MAIN_17B47E9: "061ebd266b779369",
    MAIN_E62F996: "0f58ac0d9f35cc5f",
    MAIN_6FD387F: "0f58ac0d9f35cc5f",
    RELEASED_0_25: "0f58ac0d9f35cc5f",
}
# ZImage._predict, which LoopingFakeZImage.denoise calls with the keywords ZImage.generate_image passes it (refusing
# any outside PREDICT_KEYWORDS in tests/_fakes.py), and which mlx-teacache replaces on the model.
PREDICT_DIGESTS = {
    RELEASED_0_24: "016c64c92ceefbdf",
    MAIN_17B47E9: "016c64c92ceefbdf",
    MAIN_E62F996: "09a1c99925ad1929",
    MAIN_6FD387F: "09a1c99925ad1929",
    RELEASED_0_25: "09a1c99925ad1929",
}

# Every option string and dest of the Z-Image parser, sorted. build_parser's digest sees only the helper calls it
# makes; an option added inside a shared helper (add_image_generator_arguments and the like) shows up only here.
OPTION_STRINGS = (
    "--auto-seeds", "--bake-lora", "--base-model", "--battery-percentage-stop-limit", "--compute-precision",
    "--config-from-conf", "--config-from-metadata", "--float32", "--guidance", "--height", "--help", "--image",
    "--image-path", "--image-strength", "--lora", "--lora-paths", "--lora-scales", "--lora-style", "--low-ram",
    "--make-conf", "--metadata", "--mlx-cache-limit-gb", "--model", "--negative-prompt", "--no-bake-lora",
    "--no-exif", "--no-float32", "--no-metadata", "--no-pid-decode", "--no-vae-full-precision", "--output",
    "--pid-decode", "--pid-degrade-sigma", "--prompt", "--prompt-file", "--quantize", "--scheduler", "--seed",
    "--steps", "--stepwise-image-output-dir", "--vae-full-precision", "--vae-tile-size", "--vae-tiling", "--verbose",
    "--width", "-B", "-C", "-h", "-m", "-q", "-v",
)  # fmt: skip
DESTS = (
    "auto_seeds", "bake_lora", "base_model", "battery_percentage_stop_limit", "compute_precision",
    "config_from_metadata", "float32", "guidance", "height", "help", "image", "image_path", "image_strength", "lora",
    "lora_paths", "lora_scales", "lora_style", "low_ram", "metadata", "mlx_cache_limit_gb", "model", "negative_prompt",
    "no_metadata", "output", "pid_decode", "pid_degrade_sigma", "prompt", "prompt_file", "quantize", "scheduler",
    "seed", "steps", "stepwise_image_output_dir", "vae_full_precision", "vae_tile_size", "vae_tiling", "verbose",
    "width",
)  # fmt: skip
OPTIONS = {
    RELEASED_0_24: (OPTION_STRINGS, DESTS),
    MAIN_17B47E9: (OPTION_STRINGS, DESTS),
    MAIN_E62F996: (OPTION_STRINGS, DESTS),
    MAIN_6FD387F: (OPTION_STRINGS, DESTS),
    RELEASED_0_25: (OPTION_STRINGS, DESTS),
}

# The Qwen-Image command's parts, reviewed on PyPI 0.24.0 (qwen_image_generate.py, variants/txt2img/qwen_image.py and
# the parser helpers the Qwen-Image parser calls: add_lora_arguments keeps bake_by_default=True, and it does not call
# add_cfg_end_arguments).
QWEN_BUILD_PARSER_DIGESTS = {
    RELEASED_0_24: "8c29b8e9b296d0ab",
    MAIN_17B47E9: "8c29b8e9b296d0ab",
    MAIN_E62F996: "8c29b8e9b296d0ab",
    MAIN_6FD387F: "8c29b8e9b296d0ab",
    RELEASED_0_25: "8c29b8e9b296d0ab",
}
QWEN_MAIN_DIGESTS = {
    RELEASED_0_24: "74c1b41aa77a0ef0",
    MAIN_17B47E9: "74c1b41aa77a0ef0",
    MAIN_E62F996: "74c1b41aa77a0ef0",
    MAIN_6FD387F: "74c1b41aa77a0ef0",
    RELEASED_0_25: "74c1b41aa77a0ef0",
}
QWEN_VALIDATE_DIGESTS = {
    RELEASED_0_24: "7e09191dff32f856",
    MAIN_17B47E9: "7e09191dff32f856",
    MAIN_E62F996: "7e09191dff32f856",
    MAIN_6FD387F: "7e09191dff32f856",
    RELEASED_0_25: "7e09191dff32f856",
}
QWEN_LOAD_DIGESTS = {
    RELEASED_0_24: "b18636d16409e098",
    MAIN_17B47E9: "b18636d16409e098",
    MAIN_E62F996: "b18636d16409e098",
    MAIN_6FD387F: "b18636d16409e098",
    RELEASED_0_25: "b18636d16409e098",
}
QWEN_GENERATE_DIGESTS = {
    RELEASED_0_24: "ee92a1a33b87793d",
    MAIN_17B47E9: "ee92a1a33b87793d",
    MAIN_E62F996: "ee92a1a33b87793d",
    MAIN_6FD387F: "ee92a1a33b87793d",
    RELEASED_0_25: "ee92a1a33b87793d",
}
QWEN_GENERATE_IMAGE_DIGESTS = {
    RELEASED_0_24: "9e6846e3f5ed09bb",
    MAIN_17B47E9: "9e6846e3f5ed09bb",
    MAIN_E62F996: "9e6846e3f5ed09bb",
    MAIN_6FD387F: "9e6846e3f5ed09bb",
    RELEASED_0_25: "9e6846e3f5ed09bb",
}
# Per pinned Qwen part: the function, the fingerprint its values are, its recorded values, and what to bring in line
# when it moves.
QWEN_PINS = {
    "qwen_image_generate.build_parser": (
        qwen_image_generate.build_parser,
        parser_fingerprint,
        QWEN_BUILD_PARSER_DIGESTS,
        "qwen_image.build_parser and the refusal tests (an option that skips or caches steps needs a refusal)",
    ),
    "qwen_image_generate.main": (
        qwen_image_generate.main,
        ast_fingerprint,
        QWEN_MAIN_DIGESTS,
        "a new pre-load step in main() needs an after_checks hook in qwen_image.py",
    ),
    "QwenImageCommand.validate": (
        QwenImageCommand.validate,
        ast_fingerprint,
        QWEN_VALIDATE_DIGESTS,
        "qwen_image.validate, which wraps it and refuses the original checkpoint first",
    ),
    "QwenImageCommand.load": (
        QwenImageCommand.load,
        ast_fingerprint,
        QWEN_LOAD_DIGESTS,
        "_core.run, which calls load() directly and applies TeaCache to what it returns",
    ),
    "QwenImageCommand.generate": (
        QwenImageCommand.generate,
        ast_fingerprint,
        QWEN_GENERATE_DIGESTS,
        "_core.run, which passes it the parsed arguments and relies on it resolving --width and --height",
    ),
    "QwenImage.generate_image": (
        QwenImage.generate_image,
        ast_fingerprint,
        QWEN_GENERATE_IMAGE_DIGESTS,
        "FakeQwenImage.generate_image and LoopingFakeQwenImage.denoise in tests/_fakes.py",
    ),
}
# Every option string and dest of the Qwen-Image parser, sorted. Against the Z-Image tuples above it lacks
# --compute-precision, --float32 and --no-float32 (dests compute_precision and float32) and adds nothing.
QWEN_OPTION_STRINGS = (
    "--auto-seeds", "--bake-lora", "--base-model", "--battery-percentage-stop-limit", "--config-from-conf",
    "--config-from-metadata", "--guidance", "--height", "--help", "--image", "--image-path", "--image-strength",
    "--lora", "--lora-paths", "--lora-scales", "--lora-style", "--low-ram", "--make-conf", "--metadata",
    "--mlx-cache-limit-gb", "--model", "--negative-prompt", "--no-bake-lora", "--no-exif", "--no-metadata",
    "--no-pid-decode", "--output", "--pid-decode", "--pid-degrade-sigma", "--prompt", "--prompt-file", "--quantize",
    "--scheduler", "--seed", "--steps", "--stepwise-image-output-dir", "--vae-tile-size", "--vae-tiling", "--verbose",
    "--width", "-B", "-C", "-h", "-m", "-q", "-v",
)  # fmt: skip
QWEN_DESTS = (
    "auto_seeds", "bake_lora", "base_model", "battery_percentage_stop_limit", "config_from_metadata", "guidance",
    "height", "help", "image", "image_path", "image_strength", "lora", "lora_paths", "lora_scales", "lora_style",
    "low_ram", "metadata", "mlx_cache_limit_gb", "model", "negative_prompt", "no_metadata", "output", "pid_decode",
    "pid_degrade_sigma", "prompt", "prompt_file", "quantize", "scheduler", "seed", "steps",
    "stepwise_image_output_dir", "vae_tile_size", "vae_tiling", "verbose", "width",
)  # fmt: skip
QWEN_OPTIONS = {
    RELEASED_0_24: (QWEN_OPTION_STRINGS, QWEN_DESTS),
    MAIN_17B47E9: (QWEN_OPTION_STRINGS, QWEN_DESTS),
    MAIN_E62F996: (QWEN_OPTION_STRINGS, QWEN_DESTS),
    MAIN_6FD387F: (QWEN_OPTION_STRINGS, QWEN_DESTS),
    RELEASED_0_25: (QWEN_OPTION_STRINGS, QWEN_DESTS),
}

# Per adapter: the mirrored mflux main(), its first statement after the pre-load block, and the digest of everything
# from there on (load, callback registration, the per-seed generate/save loop, the except/finally). _core.run mirrors
# that tail; a new adapter adds its row here.
POST_LOAD = {
    "mflux-generate-z-image-teacache": (
        z_image_generate.main,
        "model = ZImageCommand.load(args)",
        {
            RELEASED_0_24: "812cb2e320c4eaee",
            MAIN_17B47E9: "812cb2e320c4eaee",
            MAIN_E62F996: "812cb2e320c4eaee",
            MAIN_6FD387F: "812cb2e320c4eaee",
            RELEASED_0_25: "812cb2e320c4eaee",
        },
    ),
    # mflux's Qwen main() resolves the sizes into a copy of args before its seed loop; _core.run passes the parsed
    # args, which changes no output because QwenImageCommand.generate resolves them again.
    "mflux-generate-qwen-teacache": (
        qwen_image_generate.main,
        "model = QwenImageCommand.load(args)",
        {
            RELEASED_0_24: "ff216a1e1a70ec70",
            MAIN_17B47E9: "ff216a1e1a70ec70",
            MAIN_E62F996: "ff216a1e1a70ec70",
            MAIN_6FD387F: "ff216a1e1a70ec70",
            RELEASED_0_25: "ff216a1e1a70ec70",
        },
    ),
}

# mflux's model-path rules, as (priority, name, check, action value). _core._refuse_unknown_model refuses before load
# the names these rules would send to the "error" rule inside load(): no path that exists and not org/model in shape
# (_core._is_hf_format, a copy of the predicate behind the "is_hf_format" check).
PATH_RESOLUTION_RULES = {
    RELEASED_0_24: [
        (0, "none", "is_none", "Use local filesystem path"),
        (1, "local", "exists_locally", "Use local filesystem path"),
        (2, "hf_cached", "is_hf_cached", "Use cached HuggingFace files (no network)"),
        (3, "hf_download", "is_hf_format", "Download from HuggingFace"),
        (4, "error", "always", "Path not found"),
    ],
    MAIN_17B47E9: [
        (0, "none", "is_none", "Use local filesystem path"),
        (1, "local", "exists_locally", "Use local filesystem path"),
        (2, "hf_cached", "is_hf_cached", "Use cached HuggingFace files (no network)"),
        (3, "hf_download", "is_hf_format", "Download from HuggingFace"),
        (4, "error", "always", "Path not found"),
    ],
    MAIN_E62F996: [
        (0, "none", "is_none", "Use local filesystem path"),
        (1, "local", "exists_locally", "Use local filesystem path"),
        (2, "hf_cached", "is_hf_cached", "Use cached HuggingFace files (no network)"),
        (3, "hf_download", "is_hf_format", "Download from HuggingFace"),
        (4, "error", "always", "Path not found"),
    ],
    MAIN_6FD387F: [
        (0, "none", "is_none", "Use local filesystem path"),
        (1, "local", "exists_locally", "Use local filesystem path"),
        (2, "hf_cached", "is_hf_cached", "Use cached HuggingFace files (no network)"),
        (3, "hf_download", "is_hf_format", "Download from HuggingFace"),
        (4, "error", "always", "Path not found"),
    ],
    RELEASED_0_25: [
        (0, "none", "is_none", "Use local filesystem path"),
        (1, "local", "exists_locally", "Use local filesystem path"),
        (2, "hf_cached", "is_hf_cached", "Use cached HuggingFace files (no network)"),
        (3, "hf_download", "is_hf_format", "Download from HuggingFace"),
        (4, "error", "always", "Path not found"),
    ],
}
# PathResolution._check and _execute, which decide what each rule above tests and does. _core.REVIEWED_PATH_RULES
# names the rules, not what they do; these two pin that.
PATH_RESOLUTION_CHECK_DIGESTS = {
    RELEASED_0_24: "b0f9ed4e22018374",
    MAIN_17B47E9: "b0f9ed4e22018374",
    MAIN_E62F996: "b0f9ed4e22018374",
    MAIN_6FD387F: "b0f9ed4e22018374",
    RELEASED_0_25: "b0f9ed4e22018374",
}
PATH_RESOLUTION_EXECUTE_DIGESTS = {
    RELEASED_0_24: "c7fd6091bc7ea323",
    MAIN_17B47E9: "c7fd6091bc7ea323",
    MAIN_E62F996: "c7fd6091bc7ea323",
    MAIN_6FD387F: "c7fd6091bc7ea323",
    RELEASED_0_25: "c7fd6091bc7ea323",
}

# How --quantize reads its value in both parsers, as (the name of the action's type, its choices sorted or None,
# QUANTIZE_CHOICES sorted, the digest of the type's own def or None where it has none, as int). mflux adds the action in
# one helper the two parsers share. From mflux PR 1039 on, the type is quantize_value: it reads the words itself and
# checks a number against QUANTIZE_CHOICES, so the action has no choices of its own. 6fd387f has the same quantize_value
# and QUANTIZE_CHOICES as 0.25.0. 17b47e9 and e62f996 have no value here or in the next table: neither part was read in
# those commits.
QUANTIZE_ACTIONS = {
    RELEASED_0_24: ("int", (3, 4, 5, 6, 8), (3, 4, 5, 6, 8), None),
    MAIN_6FD387F: ("quantize_value", None, (3, 4, 5, 6, 8), "dfc8b656fece0e0a"),
    RELEASED_0_25: ("quantize_value", None, (3, 4, 5, 6, 8), "dfc8b656fece0e0a"),
}
PREQUANTIZED_RESOLUTION = "mflux.models.common.resolution.prequantized_resolution"
# PrequantizedResolution._resolve, which load() asks for the repo to read the weights from. None: that mflux has no such
# class, and load() reads the model's own repo or the --model path. The digest reads this one method. The repo names,
# levels and memory sizes it takes from other code do not move it;
# test_every_copy_mflux_can_load_is_a_calibrated_copy checks the names.
PREQUANTIZED_RESOLVE_DIGESTS = {
    RELEASED_0_24: None,
    MAIN_6FD387F: "0f3a283030eb3819",
    RELEASED_0_25: "0f3a283030eb3819",
}

REVIEW_FIRST = (
    "review the mflux change first (AGENTS.md, 'When the drift test fails'), then record this value under a label "
    "naming the mflux source you reviewed:"
)


def reviewed_sources(accepted: Mapping[str, object], actual: object) -> set[str]:
    """The labels of the reviewed mflux sources whose recorded value is `actual`; empty for an unreviewed one."""
    return {source for source, value in accepted.items() if value == actual}


def sources_not_ruled_out(accepted: Mapping[str, object], actual: object, labels: tuple[str, ...]) -> set[str]:
    """The labels `actual` leaves possible for the whole set: those under which it is the recorded value, plus those
    under which this part has no value yet (a command added since that source was last reviewed). A part's own test
    still requires a recorded value."""
    return reviewed_sources(accepted, actual) | {label for label in labels if label not in accepted}


def parser_options(module: Any = z_image_generate) -> tuple[tuple[str, ...], tuple[str, ...]]:
    parser = module.build_parser()
    strings = tuple(sorted(option for action in parser._actions for option in action.option_strings))
    dests = tuple(sorted({action.dest for action in parser._actions}))
    return strings, dests


def quantize_action(module: Any = z_image_generate) -> object:
    """How --quantize reads its value, as QUANTIZE_ACTIONS records it. An action of any other shape gives a value no
    label holds, not an error, so the pin's own message says what to review."""
    found = [
        (
            getattr(action.type, "__name__", type(action.type).__name__),
            None if action.choices is None else tuple(sorted(action.choices, key=str)),
            tuple(sorted(defaults.QUANTIZE_CHOICES, key=str)),
            ast_fingerprint(action.type)
            if inspect.isfunction(action.type) and action.type.__name__ != "<lambda>"
            else None,
        )
        for action in module.build_parser()._actions
        if action.dest == "quantize"
    ]
    return found[0] if len(found) == 1 else found


def prequantized_resolve_digest() -> str | None:
    if importlib.util.find_spec(PREQUANTIZED_RESOLUTION) is None:
        return None
    return ast_fingerprint(importlib.import_module(PREQUANTIZED_RESOLUTION).PrequantizedResolution._resolve)


def path_resolution_rules() -> list[tuple[int, str, str, str]]:
    return sorted((rule.priority, rule.name, rule.check, rule.action.value) for rule in PathResolution.RULES)


def test_mflux_path_resolution_rules_are_reviewed_ones() -> None:
    """Bug: mflux adds or reorders a model-path rule (a registry lookup before "error", say), and the plugin's
    refusal of names that are no path and not org/model in shape turns away a --model mflux now loads."""
    actual = path_resolution_rules()
    assert reviewed_sources(PATH_RESOLUTION_RULES, actual), (
        f"PathResolution.RULES changed: review _core._refuse_unknown_model; {REVIEW_FIRST} {actual}"
    )


@pytest.mark.parametrize(
    ("part", "function", "digests"),
    [
        ("PathResolution._check", PathResolution._check, PATH_RESOLUTION_CHECK_DIGESTS),
        ("PathResolution._execute", PathResolution._execute, PATH_RESOLUTION_EXECUTE_DIGESTS),
    ],
)
def test_mflux_path_rule_dispatch_is_a_reviewed_one(part: str, function, digests: dict[str, str]) -> None:
    """Bug: mflux keeps the rule set but changes what a check tests or an action does (exists_locally rejects an
    empty folder, LOCAL starts to raise for ""), and the refusal keeps answering for the old behaviour."""
    actual = ast_fingerprint(function)
    assert reviewed_sources(digests, actual), (
        f"{part} changed: review _core._refuse_unknown_model; {REVIEW_FIRST} {actual}"
    )


# Names no download rule can take (none is org/model in shape), with whether mflux 0.24.0 raises FileNotFoundError
# for each in a folder that holds ./weights/ and ./one.safetensors, with HOME there too.
NAMES_BEFORE_THE_DOWNLOAD_RULE = [
    ("", False), ("weights", False), ("./weights", False), ("~/weights", False),
    ("one.safetensors", False), ("flux-dev", True), ("./no-such-folder", True), ("../no-such-folder", True),
    ("~/no-such-folder", True), ("/no/such/folder", True), ("no/such/folder", True), ("./org", True), ("~/org", True),
]  # fmt: skip


def test_mflux_resolves_an_empty_model_name_to_no_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Bug: mflux starts to treat --model "" as a path (or an error), and the plugin, which lets "" through to run the
    command's default model, sends it into a load that fails or loads the working folder."""
    monkeypatch.chdir(tmp_path)
    assert PathResolution.resolve("") is None


@pytest.mark.parametrize(("name", "raises"), NAMES_BEFORE_THE_DOWNLOAD_RULE)
def test_the_plugin_refuses_exactly_the_names_mflux_cannot_resolve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, raises: bool
) -> None:
    """Bug: the refusal and mflux's own resolve part ways on a name that never reaches a download (the refusal skips
    expanding ~, or mflux starts to resolve a bare name), so the plugin refuses a model mflux loads or lets through a
    name that ends in load()'s traceback."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "weights").mkdir()
    (tmp_path / "one.safetensors").touch()
    assert not PathResolution._is_hf_format(name), "the name would reach the download rule"
    try:
        PathResolution.resolve(name)
        mflux_raises = False
    except FileNotFoundError:
        mflux_raises = True
    try:
        _core._refuse_unknown_model(z_image.build_parser(), z_image.ADAPTER, Namespace(model_path=name))
        refused = False
    except SystemExit:
        refused = True
    assert (refused, mflux_raises) == (raises, raises)


def test_copied_hf_format_check_matches_mflux() -> None:
    """Bug: _core._is_hf_format drifts from mflux's PathResolution._is_hf_format (a check dropped or changed in the
    copy, or mflux changes its own), so the plugin refuses a repo id mflux downloads or lets through a name mflux
    rejects inside load()."""
    assert function_body_dumps(_core._is_hf_format) == function_body_dumps(PathResolution._is_hf_format)


@pytest.mark.parametrize(
    "name",
    [
        # The names tests/test_refusals.py's refusal tests use: refused, a local path, a repo id not on this machine.
        "flux-dev", "./no-such-folder", "../no-such-folder", "~/no-such-folder", "/no/such/folder", "no/such/folder",
        "weights", "./weights", "~/weights", "one.safetensors", "someorg/not-downloaded",
        # org/model names, and near misses.
        "Tongyi-MAI/Z-Image", "Qwen/Qwen-Image-2512", "org/model", "org/", "/model", "./org", "../org", "~/org", "",
        None,
    ],
)  # fmt: skip
def test_copied_hf_format_check_agrees_with_mflux(name: str | None) -> None:
    """Bug: the copy answers differently from mflux's predicate for a name the refusal sees (a ./ prefix not
    excluded, two slashes taken as a repo id), so the plugin and mflux disagree on what is a Hugging Face repo id."""
    assert _core._is_hf_format(name) == PathResolution._is_hf_format(name)


def test_copied_argv_scan_matches_mflux() -> None:
    """Bug: _core._option_was_provided drifts from mflux's CommandLineParser._option_was_provided (the --option=value
    or -qVALUE form dropped from the copy, or mflux changes its own), so the Z-Image negative-prompt warning fires
    where mflux's would not, or stays silent where it would fire."""
    assert ast_fingerprint(_core._option_was_provided) == ast_fingerprint(CommandLineParser._option_was_provided)


@pytest.mark.parametrize(
    ("argv", "names", "provided"),
    [
        (["--negative-prompt", "x"], ("--negative-prompt",), True),
        (["--negative-prompt=x"], ("--negative-prompt",), True),
        (["--negative-promptx"], ("--negative-prompt",), False),
        (["--prompt", "use --negative-prompt"], ("--negative-prompt",), False),
        ([], ("--negative-prompt",), False),
        (["-q", "8"], ("-q",), True),
        (["-q8"], ("-q",), True),
        (["-"], ("-q",), False),
        (["--quantize=8"], ("-q", "--quantize"), True),
        (["--lora-scales", "0.5"], ("--lora-paths", "--lora-scales"), True),
        (["--guidance", "4"], ("--negative-prompt",), False),
    ],
)
def test_copied_argv_scan_agrees_with_mflux(monkeypatch: pytest.MonkeyPatch, argv, names, provided: bool) -> None:
    """Bug: the copy answers differently from mflux's scan for an argv the Z-Image command sees (the --option=value
    form missed, a prefix taken as the option), so the plugin and mflux disagree on whether an option was given."""
    monkeypatch.setattr(sys, "argv", ["mflux-generate-z-image-teacache", *argv])
    assert _core._option_was_provided(*names) == CommandLineParser._option_was_provided(*names) == provided


def _is_private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _is_mflux_module(module: str) -> bool:
    return module == "mflux" or module.startswith("mflux.")


def private_names(source: str) -> list[str]:
    """Every private name the source could reach mflux through: any non-dunder _ attribute (on any object, since the
    scan can't tell an mflux object from another), getattr/hasattr/setattr/delattr with a constant _ name, a _ name
    imported from mflux, and a _ part in an mflux module path. The package's own helpers are bare names imported
    relatively, so they don't count."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and _is_private(node.attr):
            found.append(f".{node.attr}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"getattr", "hasattr", "setattr", "delattr"}
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and _is_private(node.args[1].value)
        ):
            found.append(f"{node.func.id}(..., {node.args[1].value!r})")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and _is_mflux_module(node.module or ""):
            found += [f"from {node.module}" for part in (node.module or "").split(".") if _is_private(part)]
            found += [f"import {alias.name}" for alias in node.names if _is_private(alias.name)]
        elif isinstance(node, ast.Import):
            found += [
                f"import {alias.name}"
                for alias in node.names
                if _is_mflux_module(alias.name) and any(_is_private(part) for part in alias.name.split("."))
            ]
    return found


@pytest.mark.parametrize(
    ("source", "private"),
    [
        ("from mflux.cli.parser.parsers import CommandLineParser\nCommandLineParser._option_was_provided('-m')", True),
        ("from mflux.models.z_image.cli import z_image_generate\nz_image_generate.CommandLineParser._x()", True),
        ("parser = build_parser()\nparser._actions", True),
        ("from mflux.cli.parser.parsers import CommandLineParser as P\nP._option_was_provided('-m')", True),
        ("getattr(PathResolution, '_is_hf_format')", True),
        ("from mflux.cli.parser.parsers import _helper", True),
        ("from mflux.models.common._private import Name", True),
        ("import mflux.models._private", True),
        ("x.__name__", False),
        ("getattr(args, 'model_path', None)", False),
        ("getattr(args, '__doc__')", False),
        ("from mflux.cli.parser.parsers import CommandLineParser", False),
        ("from ._core import _option_was_provided\n_option_was_provided('-m')", False),
        ("import mflux.models.common.resolution.path_resolution", False),
    ],
)
def test_the_private_name_scan_sees_each_shape(source: str, private: bool) -> None:
    """Bug: the scan misses a shape of private use (a module-then-class chain, an instance, an alias, getattr with a
    constant name, a _ part in an mflux module path), so shipped code uses that private name and the scan below stays
    green; or it flags a dunder or the package's own private helpers, and the scan can never pass."""
    assert bool(private_names(source)) == private


def test_shipped_code_uses_no_private_mflux_name() -> None:
    """Bug: the package calls a private mflux name again (PathResolution._is_hf_format, say); with no upper bound on
    mflux, a rename there turns every run that reaches the call into a traceback."""
    paths = sorted(Path(_core.__file__).parent.rglob("*.py"))
    assert "_core.py" in {path.name for path in paths}, "the scan found no shipped code to read"
    found = [f"{path.name} {name}" for path in paths for name in private_names(path.read_text(encoding="utf-8"))]
    assert found == []


def test_mflux_build_parser_is_a_reviewed_one() -> None:
    """Bug: mflux's Z-Image parser gains or drops an option (a step-cache flag, say) and the plugin
    keeps passing through a parser nobody checked against its refusals."""
    actual = parser_fingerprint(z_image_generate.build_parser)
    assert reviewed_sources(BUILD_PARSER_DIGESTS, actual), (
        f"z_image_generate.build_parser changed: {REVIEW_FIRST} {actual}"
    )


def test_mflux_parser_options_are_reviewed_ones() -> None:
    """Bug: mflux adds an option through a shared parser helper (a step-cache or TeaCache-style flag on Z-Image, say);
    build_parser's own digest does not move, and the plugin passes the flag through without a refusal."""
    strings, dests = parser_options()
    assert reviewed_sources(OPTIONS, (strings, dests)), (
        f"z_image_generate.build_parser() options changed: {REVIEW_FIRST}\n{strings}\n{dests}"
    )


@pytest.mark.parametrize("module", [z_image_generate, qwen_image_generate], ids=["z-image", "qwen"])
def test_mflux_quantize_action_is_a_reviewed_one(module: Any) -> None:
    """Bug: mflux reads -q another way (another converter, a level added to QUANTIZE_CHOICES, a word added to
    quantize_value) under the same option name; no other pin moves, and the plugin passes on a value nobody checked
    TeaCache's settings against."""
    actual = quantize_action(module)
    assert reviewed_sources(QUANTIZE_ACTIONS, actual), (
        f"{module.__name__}'s --quantize changed: review the checkpoint warning (_core._warn_unverified_checkpoint); "
        f"{REVIEW_FIRST} {actual}"
    )


def quantize_value(value: str) -> int:
    """Not mflux's -q converter, only a function with its name."""
    return int(value)


@pytest.mark.parametrize(
    "options",
    [
        [],
        [{"type": None}],
        [{"type": functools.partial(int, base=10)}],
        [{"type": str, "choices": [4, "bf16"]}],
        [{"type": lambda value: value}],
        [{"type": quantize_value}],
    ],
    ids=[
        "option-gone",
        "no-converter",
        "converter-without-a-name",
        "choices-of-two-types",
        "converter-a-lambda",
        "another-function-of-the-same-name",
    ],
)
def test_a_quantize_action_of_another_shape_fails_with_the_review_message(
    monkeypatch: pytest.MonkeyPatch, options: list[dict[str, Any]]
) -> None:
    """Bug: quantize_action crashes on an action it does not expect (no option at all, a type without a name or a
    def, choices that do not sort), so the pin and both whole-set checks end in an error that does not say what to
    review; or it reads the digest of another function than the action's own, so a new -q converter passes."""
    parser = argparse.ArgumentParser()
    for option in options:
        parser.add_argument("-q", "--quantize", **option)
    monkeypatch.setattr(z_image_generate, "build_parser", lambda: parser)
    with pytest.raises(AssertionError, match="--quantize changed: review"):
        test_mflux_quantize_action_is_a_reviewed_one(z_image_generate)


def test_mflux_prequantized_resolution_is_a_reviewed_one() -> None:
    """Bug: mflux changes how it decides between the original repo and a copy when no --model is given (another rule for
    -q, a new exception), and TeaCache runs on other weights than the ones reviewed here. The digest sees only this
    method's own code, not a repo name, a level or a memory size that changes elsewhere."""
    actual = prequantized_resolve_digest()
    assert reviewed_sources(PREQUANTIZED_RESOLVE_DIGESTS, actual), (
        f"PrequantizedResolution._resolve changed: review calibrated_copies in z_image.py and qwen_image.py; "
        f"{REVIEW_FIRST} {actual}"
    )


@pytest.mark.skipif(
    importlib.util.find_spec(PREQUANTIZED_RESOLUTION) is None,
    reason="this mflux has no PrequantizedResolution (0.24.0 does not), so load() reads the model's own repo",
)
@pytest.mark.parametrize("adapter", [z_image.ADAPTER, qwen_image.ADAPTER], ids=lambda adapter: adapter.command)
def test_every_copy_mflux_can_load_is_a_calibrated_copy(
    monkeypatch: pytest.MonkeyPatch, adapter: _core.Adapter
) -> None:
    """Bug: mflux loads a copy under a name calibrated_copies does not have (another repo stem, a new level), or a row
    is lost there, so --model with that copy, or a -C replay of its image, gets the checkpoint warning by mistake; or
    every model is skipped, and the test passes without a comparison."""
    resolution = importlib.import_module(PREQUANTIZED_RESOLUTION).PrequantizedResolution
    monkeypatch.setattr(resolution, "_cli_request", None)  # from_cli writes it; this puts it back after the test
    compared = 0
    for key in adapter.family_keys:
        model_config = AVAILABLE_MODELS[key]
        variant = match_variant(model_config, adapter.pipeline)
        if variant is None or variant.default_thresh is None:
            continue  # the command refuses this model (Z-Image Turbo)
        # -q N and -q bf16, then no -q on a Mac of every memory size. Without the loader's file patterns, resolve does
        # not look into the Hugging Face cache.
        repos = {
            resolution.resolve(model_config, None, resolution.from_cli(value))[0]
            for value in (*defaults.QUANTIZE_CHOICES, resolution.BF16)
        }
        for gigabytes in range(1, 1025):
            monkeypatch.setattr(resolution, "_memory_bytes", lambda size=gigabytes * 2**30: size)
            repos.add(resolution.resolve(model_config, None, resolution.from_cli(None))[0])
        copies = repos - {model_config.model_name}
        assert copies, f"mflux loads no copy of {key}: this test compared nothing"
        unlisted = sorted(copies - set(adapter.calibrated_copies))
        assert not unlisted, (
            f"mflux can load {unlisted} for {key}, missing from {adapter.command}'s calibrated_copies: check each "
            f"model card's base_model on the Hub before you add one"
        )
        compared += 1
    assert compared, f"every model of {adapter.command} was skipped: this test compared nothing"


@pytest.mark.parametrize("command", sorted(POST_LOAD))
def test_the_post_load_flow_each_adapter_mirrors_is_a_reviewed_one(command: str) -> None:
    """Bug: mflux changes what its command does after load() (another callback, a different save call, a new except
    clause) and _core.run keeps mirroring the old flow; this names the tail even when a pre-load edit also moved
    main()'s digest."""
    main, first_statement, digests = POST_LOAD[command]
    actual = statements_fingerprint_from(main, first_statement)
    assert reviewed_sources(digests, actual), (
        f"{command}: mflux main() changed after load(): review _core.run; {REVIEW_FIRST} {actual}"
    )


def test_mflux_main_is_a_reviewed_one() -> None:
    """Bug: mflux's main() gains a pre-load step (or Command.prepare) or changes what happens after
    load(), and the copy in z_image.py and _core.run quietly stop matching the plain command."""
    actual = ast_fingerprint(z_image_generate.main)
    assert reviewed_sources(MAIN_DIGESTS, actual), f"z_image_generate.main changed: {REVIEW_FIRST} {actual}"


def test_mflux_generate_image_is_a_reviewed_one() -> None:
    """Bug: mflux's ZImage.generate_image changes what it records or how it resolves guidance, the scheduler or
    generation_parameters, and FakeZImage.generate_image keeps building images the old way, so the sidecar tests here
    pass against a record the real command no longer writes."""
    actual = ast_fingerprint(ZImage.generate_image)
    assert reviewed_sources(GENERATE_IMAGE_DIGESTS, actual), (
        f"ZImage.generate_image changed: re-review FakeZImage.generate_image and LoopingFakeZImage.denoise (which "
        f"reads the keywords this method passes to _predict) in tests/_fakes.py against it; "
        f"{REVIEW_FIRST} {actual}"
    )


def test_mflux_predict_is_a_reviewed_one() -> None:
    """Bug: mflux changes how ZImage._predict builds the step (another parameter, a different meaning for
    compile_predict), and nobody re-checks PREDICT_KEYWORDS and the values LoopingFakeZImage.denoise supplies for
    them, so the real-library tests build a step mflux's generate_image no longer builds, or mlx-teacache's
    replacement meets an argument nobody checked."""
    actual = ast_fingerprint(ZImage._predict)
    assert reviewed_sources(PREDICT_DIGESTS, actual), (
        f"ZImage._predict changed: check how ZImage.generate_image calls it and bring PREDICT_KEYWORDS and "
        f"LoopingFakeZImage.denoise in tests/_fakes.py in line; "
        f"{REVIEW_FIRST} {actual}"
    )


@pytest.mark.skipif(
    not hasattr(ZImage, "_generation_parameters"),
    reason="mflux 0.24.0 builds the generation_parameters dict inline in ZImage.generate_image, which "
    "GENERATE_IMAGE_DIGESTS pins",
)
@pytest.mark.parametrize("float32", [False, True])
@pytest.mark.parametrize("small_text_encoder", [False, True])
def test_the_fake_records_what_mflux_generation_parameters_records(float32: bool, small_text_encoder: bool) -> None:
    """Bug: mflux's ZImage._generation_parameters records a key FakeZImage does not (or not under the same
    condition), so the sidecar tests pass against a record the real command no longer writes."""
    model = FakeZImage(model_config=ModelConfig.z_image_turbo(), float32=float32, small_text_encoder=small_text_encoder)
    image = model.generate_image(seed=1, prompt="p", num_inference_steps=2, width=64, height=64)
    assert image.generation_parameters == ZImage._generation_parameters(model)


def test_mflux_load_is_a_reviewed_one() -> None:
    """Bug: mflux's ZImageCommand.load starts doing more than building the model (another option applied to it, a
    different return), and the plugin, which calls load() directly, changes behaviour with no pin moving."""
    actual = ast_fingerprint(ZImageCommand.load)
    assert reviewed_sources(LOAD_DIGESTS, actual), f"ZImageCommand.load changed: {REVIEW_FIRST} {actual}"


@pytest.mark.parametrize("part", sorted(QWEN_PINS))
def test_mflux_qwen_part_is_a_reviewed_one(part: str) -> None:
    """Bug: mflux changes a part of its Qwen-Image command that the plugin calls, wraps or reproduces (a parser
    option, a pre-load step in main(), what validate accepts, what load builds, the size resolve in generate, what
    generate_image records), and the plugin keeps running it unreviewed."""
    function, fingerprint, digests, review = QWEN_PINS[part]
    actual = fingerprint(function)
    assert reviewed_sources(digests, actual), f"{part} changed: bring {review} in line; {REVIEW_FIRST} {actual}"


def test_mflux_qwen_parser_options_are_reviewed_ones() -> None:
    """Bug: mflux adds an option to the Qwen-Image parser through a shared helper (a step-cache flag, say);
    build_parser's own digest does not move, and the plugin passes the flag through without a refusal."""
    strings, dests = parser_options(qwen_image_generate)
    assert reviewed_sources(QWEN_OPTIONS, (strings, dests)), (
        f"qwen_image_generate.build_parser() options changed: {REVIEW_FIRST}\n{strings}\n{dests}"
    )


def test_a_part_with_no_value_under_a_label_leaves_that_label_open() -> None:
    """Bug: the whole-set check reads a part recorded under the release only (a command added since mflux main was
    last reviewed) as ruling main out, so on mflux main it fails although every part's own pin passes; or it leaves a
    label open where the part has a different value there, so a mix of two sources passes."""
    labels = ("release", "main")
    assert sources_not_ruled_out({"release": "a"}, "a", labels) == {"release", "main"}
    assert sources_not_ruled_out({"release": "a"}, "b", labels) == {"main"}
    assert sources_not_ruled_out({"release": "a", "main": "b"}, "a", labels) == {"release"}
    assert sources_not_ruled_out({"release": "a", "main": "b"}, "c", labels) == set()


def pinned_parts() -> dict[str, tuple[Mapping[str, object], object]]:
    """Per pinned part, its recorded values by label and the value the imported mflux has. A new pin adds its row here:
    the whole-set checks below read the parts from this one place."""
    return {
        "build_parser": (BUILD_PARSER_DIGESTS, parser_fingerprint(z_image_generate.build_parser)),
        "options": (OPTIONS, parser_options()),
        "main": (MAIN_DIGESTS, ast_fingerprint(z_image_generate.main)),
        "load": (LOAD_DIGESTS, ast_fingerprint(ZImageCommand.load)),
        "generate_image": (GENERATE_IMAGE_DIGESTS, ast_fingerprint(ZImage.generate_image)),
        "_predict": (PREDICT_DIGESTS, ast_fingerprint(ZImage._predict)),
        "qwen options": (QWEN_OPTIONS, parser_options(qwen_image_generate)),
        **{part: (digests, fingerprint(function)) for part, (function, fingerprint, digests, _) in QWEN_PINS.items()},
        "path resolution rules": (PATH_RESOLUTION_RULES, path_resolution_rules()),
        "PathResolution._check": (PATH_RESOLUTION_CHECK_DIGESTS, ast_fingerprint(PathResolution._check)),
        "PathResolution._execute": (PATH_RESOLUTION_EXECUTE_DIGESTS, ast_fingerprint(PathResolution._execute)),
        "quantize": (QUANTIZE_ACTIONS, quantize_action()),
        "qwen quantize": (QUANTIZE_ACTIONS, quantize_action(qwen_image_generate)),
        "PrequantizedResolution._resolve": (PREQUANTIZED_RESOLVE_DIGESTS, prequantized_resolve_digest()),
        **{
            f"post-load {command}": (digests, statements_fingerprint_from(main, first_statement))
            for command, (main, first_statement, digests) in POST_LOAD.items()
        },
    }


def pinned_sources(*, recorded_only: bool = False) -> dict[str, set[str]]:
    """Per pinned part, the labels of the reviewed mflux sources it leaves possible (sources_not_ruled_out), or with
    recorded_only those under which its value is recorded (reviewed_sources)."""
    labels = tuple(REPORTED_VERSIONS)

    def possible(accepted: Mapping[str, object], actual: object) -> set[str]:
        if recorded_only:
            return reviewed_sources(accepted, actual)
        return sources_not_ruled_out(accepted, actual, labels)

    return {part: possible(accepted, actual) for part, (accepted, actual) in pinned_parts().items()}


def test_every_pinned_part_has_a_value_under_the_newest_label() -> None:
    """Bug: a new label is added and one pin dict, or REPORTED_VERSIONS, is left without a row for it. The whole-set
    check reads that part as open under the label (sources_not_ruled_out), so on that mflux source it stays green with
    a part nobody recorded. Older labels are not checked: a part added later may have no value under them."""
    used = {label for accepted, _ in pinned_parts().values() for label in accepted}
    unlisted = sorted(used - set(REPORTED_VERSIONS))
    assert not unlisted, f"labels used in the pin dicts but missing from REPORTED_VERSIONS: {unlisted}"
    newest = list(REPORTED_VERSIONS)[-1]
    missing = [part for part, (accepted, _) in pinned_parts().items() if newest not in accepted]
    assert not missing, f"no value under {newest!r} for: {', '.join(missing)}; record each part's value in that source"


def test_every_pinned_part_comes_from_one_reviewed_source() -> None:
    """Bug: each pinned part is checked on its own against every label, so an mflux that pairs one source's parser
    with another source's generate_image (a combination nobody reviewed) passes."""
    found = pinned_sources()
    assert set.intersection(*found.values()), f"no reviewed mflux source holds all of these: {found}"


def _imported_mflux_is_the_installed_one() -> bool:
    """False when a source tree put first on PYTHONPATH shadows the installed mflux: its metadata then describes
    other code."""
    installed = Path(importlib.metadata.distribution("mflux").locate_file("mflux/__init__.py"))
    return mflux.__file__ is not None and installed.resolve() == Path(mflux.__file__).resolve()


@pytest.mark.skipif(not _imported_mflux_is_the_installed_one(), reason="the imported mflux is not the installed one")
def test_the_mflux_version_is_one_the_matched_source_reports() -> None:
    """Bug: an mflux release ships the code last reviewed on main, every pin matches the main label, and nothing asks
    for a label naming that release; or a part has no value under that release's label (the Qwen-Image command left
    out of its review), and the release passes for that command unreviewed."""
    version = importlib.metadata.version("mflux")
    matched = sorted(set.intersection(*pinned_sources(recorded_only=True).values()))
    assert any(version in REPORTED_VERSIONS[source] for source in matched), (
        f"mflux {version} holds the values recorded under {matched}, a source that reports "
        f"{[REPORTED_VERSIONS[source] for source in matched]}: review mflux {version} and record every part's value "
        f"under a label for that release, with its version"
    )


def test_copied_preload_statements_match_mflux_main() -> None:
    """Bug: the copy in z_image.py drifts from mflux's main() (a dropped or changed warning branch),
    so the plugin no longer behaves like mflux-generate-z-image before load."""
    mflux_statements = set(function_body_dumps(z_image_generate.main))
    # The one exemption: z_image.py calls _core's copy of the argv scan (test_copied_argv_scan_matches_mflux) where
    # mflux's main() calls CommandLineParser._option_was_provided. Spelled back to mflux's call before comparing.
    local, mflux_call = (
        "(Name,id='_option_was_provided')",
        "(Attribute,value=(Name,id='CommandLineParser'),attr='_option_was_provided')",
    )
    for copied in (z_image.warn_ineffective_options,):
        dumps = [dump.replace(local, mflux_call) for dump in function_body_dumps(copied)]
        # An empty body would match vacuously.
        assert dumps, f"{copied.__name__} has no statements to compare"
        unmatched = [dump for dump in dumps if dump not in mflux_statements]
        assert unmatched == [], f"{copied.__name__} no longer matches a statement of mflux's main()"


def test_command_steps_keep_the_signatures_the_plugin_calls() -> None:
    """Bug: mflux renames or reorders a ZImageCommand step parameter, and _core.run's positional
    generate(model, args, seed, prompt) call binds the wrong values."""
    assert list(inspect.signature(ZImageCommand.validate).parameters) == ["args"]
    assert list(inspect.signature(ZImageCommand.load).parameters) == ["args"]
    assert list(inspect.signature(ZImageCommand.generate).parameters) == ["model", "args", "seed", "prompt"]
    assert inspect.signature(ZImageCommand.validate).return_annotation is ModelConfig
    assert inspect.signature(ZImageCommand.generate).return_annotation is GeneratedImage


def test_qwen_command_steps_keep_the_signatures_the_plugin_calls() -> None:
    """Bug: mflux renames or reorders a QwenImageCommand step parameter, and _core.run's positional
    generate(model, args, seed, prompt) call (or qwen_image.validate's call) binds the wrong values."""
    assert list(inspect.signature(QwenImageCommand.validate).parameters) == ["args"]
    assert list(inspect.signature(QwenImageCommand.load).parameters) == ["args"]
    assert list(inspect.signature(QwenImageCommand.generate).parameters) == ["model", "args", "seed", "prompt"]
    assert inspect.signature(QwenImageCommand.validate).return_annotation is ModelConfig
    assert inspect.signature(QwenImageCommand.generate).return_annotation is GeneratedImage


def _after_checks_on(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["mflux-generate-z-image-teacache", "--prompt", "x", *argv])
    args = z_image.build_parser().parse_args()
    hook = z_image.ADAPTER.after_checks
    assert hook is not None
    hook(args, ZImageCommand.validate(args))


@pytest.mark.parametrize("argv", [["--vae-tiling"], ["--vae-tile-size", "256"], ["--vae-tile-size=256"]])
def test_vae_tiling_warns_before_load(monkeypatch, argv) -> None:
    """Bug: the pre-load hook leaves out the VAEDecodeOptions.warn_encode_only_tiling() call that mflux's main() makes
    right after parsing, so the plugin runs --vae-tiling, which the Z-Image decode ignores, without the warning
    mflux-generate-z-image prints."""
    with pytest.warns(UserWarning, match="change only the encode of an input image"):
        _after_checks_on(monkeypatch, argv)


def test_vae_tiling_warning_stays_off_without_a_tiling_flag(monkeypatch) -> None:
    """Bug: the plugin warns that --vae-tiling changes only the encode whether or not the flag was given (a bare
    warnings.warn in place of mflux's warn_encode_only_tiling()), so every run gets a false warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _after_checks_on(monkeypatch, [])


def test_vae_tiling_warning_comes_before_the_model_loads(run_command, tmp_path: Path) -> None:
    """Bug: the tiling warning moves behind load() (a post-load hook, or _core.run calling after_checks after load),
    so the plugin prints it after the weights load, not before as mflux-generate-z-image does."""
    models_at_warning: list[int] = []

    def record(message: Warning | str, *args: Any, **kwargs: Any) -> None:
        if "change only the encode of an input image" in str(message):
            models_at_warning.append(len(FakeZImage.instances))

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = record
        run_command(
            ["--prompt", "x", "--seed", "1", "--steps", "5", "--vae-tiling", "--output", str(tmp_path / "o.png")]
        )
    assert models_at_warning == [0]
    assert len(FakeZImage.instances) == 1  # the run did load the model, after the warning


@pytest.mark.parametrize(
    ("argv", "decode_mode", "recorded"), [([], "low_memory", None), (["--vae-full-precision"], "full_precision", True)]
)
def test_vae_full_precision_reaches_the_model_and_the_record(
    run_command, tmp_path: Path, argv, decode_mode, recorded
) -> None:
    """Bug: the plugin loads without mflux's VAEDecodeOptions.apply (or refuses or drops --vae-full-precision), so the
    decode runs in strips although the user asked for the full-image decode; or FakeZImage.generate_image leaves out
    the vae_full_precision key ZImage.generate_image records, and a -C replay of the sidecar loses the decode mode."""
    out = tmp_path / "out.png"
    run_command(["--prompt", "x", "--seed", "1", "--steps", "5", "--make-conf", "--output", str(out), *argv])
    (model,) = FakeZImage.instances
    assert model.vae.decode_mode == decode_mode
    assert json.loads(out.with_suffix(".metadata.json").read_text()).get("vae_full_precision") == recorded


def test_load_returns_the_pipeline_the_adapter_names() -> None:
    """Bug: mflux's load() starts returning another class, and match_variant is asked about the wrong
    pipeline, so the pre-load check accepts or refuses the wrong models."""
    assert inspect.signature(ZImageCommand.load).return_annotation is ZImage
    assert z_image.PIPELINE is ZImage
    assert z_image.ADAPTER.pipeline is ZImage


def test_qwen_load_returns_the_pipeline_the_adapter_names() -> None:
    """Bug: mflux's QwenImageCommand.load starts returning another class, or the Qwen adapter names another pipeline,
    so match_variant is asked about the wrong class and the pre-load check accepts or refuses the wrong models."""
    assert inspect.signature(QwenImageCommand.load).return_annotation is QwenImage
    assert qwen_image.PIPELINE is QwenImage
    assert qwen_image.ADAPTER.pipeline is QwenImage
    assert qwen_image.ADAPTER.load is QwenImageCommand.load
    assert qwen_image.ADAPTER.generate is QwenImageCommand.generate
