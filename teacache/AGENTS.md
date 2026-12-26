# AGENTS.md

Instructions for coding agents working on `mflux-teacache`, the `teacache/` folder of mflux-plugins. People can use
it too; the README covers what the package does. Rules for the whole repository are in the root `AGENTS.md`. Run
every command below from this folder.

## Project summary

- Ships one package, `mflux.extras.teacache`, and two commands: `mflux-generate-z-image-teacache`
  (`mflux.extras.teacache.z_image:main`) and `mflux-generate-qwen-teacache` (`mflux.extras.teacache.qwen_image:main`).
- mflux core loads and generates; mlx-teacache patches the loaded model. This package only connects them.

## Namespace contract (do not break)

This package follows the namespace model of [mflux PR #776](https://github.com/mflux-community/mflux/pull/776).

- All code goes in `src/mflux/extras/teacache/`.
- Never add `src/mflux/__init__.py` (mflux core owns it) or `src/mflux/extras/__init__.py` (`mflux.extras` must stay
  an implicit namespace package shared with other extras).
- Don't change `module-name` in `[tool.uv.build-backend]`. Its dotted name is what makes the build ship a namespace
  package.
- `tests/test_namespace.py` and `tests/test_wheel.py` check this. They must pass.
- Inside the package, use relative imports (`from ._core import run`). ty can't resolve absolute `mflux.extras.*`
  imports through mflux's path extension.

## Commands

| Task | Command |
|---|---|
| Install the dev environment | `uv sync --locked` |
| Tests | `uv run pytest` |
| Tests on Python 3.11 | `UV_PROJECT_ENVIRONMENT=.venv-py311 uv run --python 3.11 pytest` |
| Lint and format check | `uv run ruff check . && uv run ruff format --check .` |
| Type check | `uv run ty check src` |
| Build | `uv build` |

Every uv command against `.venv-py311` needs `--python 3.11`, `uv sync` and `uv run` alike; without it uv rebuilds that
environment on 3.13 from `.python-version`. CI sets `UV_PYTHON` instead.

Run the tests, ruff and ty before you call a change done.

## Code layout

```text
src/mflux/extras/teacache/
  __init__.py   # __version__ only
  _core.py      # Adapter, run(): the flow every command shares; graceful_stop, the decorator on each main()
  z_image.py    # the Z-Image command: parser, the copied pre-load step, ADAPTER, main()
  qwen_image.py # the Qwen-Image command: parser, validate() wrapper (refuses the original checkpoint), ADAPTER, main()
tests/
  _fakes.py         # FakeZImage, LoopingFakeZImage, FakeQwenImage, LoopingFakeQwenImage, FakeTeaCache
  _fingerprint.py   # AST fingerprints for the drift test
  _marks.py         # warning filters shared by test modules
  test_*.py
```

## How a command works

`run(adapter)` reads `sys.argv` through mflux's own parser. Then it refuses, before any weights load
(`parser.error`, exit 2), when it finds:

- a threshold outside (0, 1];
- a `--model` name that is no existing path and not `org/model` in shape (`_refuse_unknown_model`; mflux would fail
  on it at load with a traceback). The message lists `supported_model_names`. The refusal applies only while mflux's
  path rules (`PathResolution.RULES`) equal `REVIEWED_PATH_RULES`; with any other rules, or if they can't be read,
  the name is left to mflux's load;
- a model that mlx-teacache's `match_variant` doesn't accept;
- a distilled model;
- a step-cache setting;
- an active window too short for `check_step_window`, zero active steps included.

A supported model on a checkpoint the coefficients were not fitted on warns and runs. So does any non-default
`--compute-precision`. Then `run` calls mflux's `load()`, applies TeaCache and registers mflux's callbacks
(MemorySaver last). For each seed it calls mflux's `generate()`, records the `teacache_*` metadata if mlx-teacache
committed the generation, prints the skip line and saves the image. A failure after load prints the traceback and
exits 1.

An adapter names mflux's `validate`, `load`, `generate` and `latent_creator` for one command. It adds only the
optional hooks its command needs:

- `before_validate(args)`;
- `after_checks(args, model_config)`;
- `active_steps(args, model_config)`, which defaults to mflux's own `Config.init_time_step`;
- `calibrated_copies`, repo ids that hold the calibrated checkpoint's model at other precisions (8-bit and lower, or
  bf16; each model card declares it as `base_model`). They don't get the checkpoint warning, although both models were
  measured only on the original repo's weights, quantized at load: Z-Image to 8-bit (`-q 8`), Qwen-Image-2512 to 4-bit
  (`-q 4`). Every copy and every other `-q` level is unmeasured. The check ignores case, as the Hub and mlx-teacache
  do. Check the model card on the Hub before you add one, and never add a Turbo repo (`tests/test_refusals.py` checks
  that).

The Z-Image adapter's one hook (`warn_before_load`) calls mflux's tiling warning, then
`warn_ineffective_options`, which copies a block of statements from mflux's `main()`, because mflux has no
`prepare()` step for it yet. Code copied from mflux is listed in `NOTICE`; a new adapter that
copies more adds its file there.

The Qwen-Image adapter has no hook and copies nothing. It wraps mflux's `QwenImageCommand.validate` in its own
`validate`, which refuses before the load. mflux's Qwen-Image command loads any repo it is given on the
Qwen-Image-2512 config, and mlx-teacache cannot tell the original Qwen-Image weights from 2512 there. So when
`--model` names `Qwen/Qwen-Image` or one of its `ORIGINAL_COPIES` (case ignored), `validate` raises
`ModelConfigError` with the pointer to mlx-teacache from Python, and `run` turns it into exit 2. A local folder
can't be identified; it gets the checkpoint warning. Don't add a Hub repo to `calibrated_copies` unless its model
card declares `Qwen/Qwen-Image-2512` as `base_model`, and put copies of the original in `ORIGINAL_COPIES`.

## When the drift test fails

`tests/test_mflux_drift.py` pins mflux's Z-Image `build_parser()`, `main()`, `ZImageCommand.load`,
`ZImage.generate_image` and `ZImage._predict` by AST digest, and the parts of mflux's Qwen-Image command the plugin
calls or wraps (`qwen_image_generate.py` and `QwenImage.generate_image`). The digests ignore formatting, comments and
docstrings, and the `build_parser()` pins also ignore plain help strings (the text of `help`, `help_text`,
`description` and `epilog`), so rewording a plain help string does not fail the test; a help text built with an
f-string still does. It also pins the parser's option strings and dests, the part of `main()` after `load()` (one row
per adapter) and the step signatures, and it checks that the copied block still matches `main()`. It also pins mflux's
path-resolution rules (`PATH_RESOLUTION_RULES`). Two more pins cover what `-q` takes and which weights `load()` reads:
`QUANTIZE_ACTIONS` and `PREQUANTIZED_RESOLVE_DIGESTS`. `QUANTIZE_ACTIONS` holds the type and choices of the
`--quantize` action of both parsers, the levels mflux accepts (`QUANTIZE_CHOICES`) and a digest of the function that
reads them (`quantize_value`; `None` for an mflux without it, as 0.24.0 is). `PREQUANTIZED_RESOLVE_DIGESTS` holds a
digest of `PrequantizedResolution._resolve` (`None` for an mflux that has no such class). That digest reads `_resolve`
alone, so a repo name, a memory size or the list of published levels, which the method takes from other code, can
change without failing it. For the names, `test_every_copy_mflux_can_load_is_a_calibrated_copy` asks mflux which repo it
loads for each `-q` value, and for no `-q` at 1 to 1024 GB of memory, and fails on a copy that `calibrated_copies`
lacks. It is skipped on an mflux without `PrequantizedResolution`, as 0.24.0 is.
Two functions are copied from mflux, not imported: `_is_hf_format` (from `PathResolution`) and `_option_was_provided`
(from `CommandLineParser`). Both are listed in `NOTICE`, and drift tests check that each copy still equals mflux's.
Each pinned value is recorded under a label that names the mflux source it was reviewed against (a release or a `main`
commit). Each label also lists the versions that source reports (`REPORTED_VERSIONS`). A value no label holds fails.
So does a mix of values from different labels, and so does an installed mflux whose version the matched label does not
list.

The version check passes when at least one label holds the installed mflux's value for every part and lists its
version. A second check looks at the newest label, the last entry of `REPORTED_VERSIONS`, whatever mflux is installed:
it must have a value for every part. The same check fails when a pin table uses a label that `REPORTED_VERSIONS`
does not list. An older label may lack a part that was added after it.

When an mflux update turns it red:

1. Read mflux's diff of the command module that moved: `src/mflux/models/z_image/cli/z_image_generate.py` or
   `src/mflux/models/qwen/cli/qwen_image_generate.py`.
2. Bring `z_image.py` or `qwen_image.py` (and `_core.run`, if the flow after `load()` changed) in line with it. A new
   parser option that skips or caches steps needs a refusal and an entry in the refusal tests. Code that uses
   something only the newer mflux has must still import and run on the oldest supported release.
3. If `ZImage.generate_image` changed, bring `FakeZImage.generate_image` in `tests/_fakes.py` in line with it. If
   `ZImage._predict` changed, or the way `ZImage.generate_image` calls it, bring `PREDICT_KEYWORDS` and
   `LoopingFakeZImage.denoise` in `tests/_fakes.py` in line with it. `denoise` passes `_predict` the keywords
   `ZImage.generate_image` passes it, refuses any keyword not in `PREDICT_KEYWORDS`, and supplies each value itself
   (`compile_predict = not self.ssd_stream`). A new keyword goes into `PREDICT_KEYWORDS` and into `denoise` with the
   value mflux gives it; when mflux changes a value it passes, change it in `denoise` too. If `QwenImage.generate_image`
   changed, bring `FakeQwenImage` in `tests/_fakes.py` in line with it.
4. Record the values the failure messages print under a label naming the mflux source you reviewed: the release
   (`mflux v.0.24.0 released`), or the `main` commit and the review date
   (`mflux main <commit>, unreleased, reviewed <date>`), with the versions that source reports. Make the new label
   the last entry of `REPORTED_VERSIONS`. A release keeps its label while the package supports it. Never record a
   value without step 1.

At every mflux update in `uv.lock`, a green one too, check that mflux still has the module
`mflux.cli.graceful_shutdown` and the mark `_graceful_shutdown_wrapped`. `tests/test_graceful_stop.py` reads both, and
if mflux moves one and renames the other in the same release, its SIGTERM test is skipped instead of failing.

## Tests

- No test can download a model. `tests/conftest.py` sets `HF_HUB_OFFLINE=1` and points `HF_HOME`, `HF_HUB_CACHE`
  and `HF_XET_CACHE` at an empty temporary directory before anything imports mflux or huggingface_hub, because both
  read these once, at import.
  It also forces huggingface_hub's offline flag, makes the real model classes refuse to be built, and runs every
  test in its own temporary directory.
  A command's model class is listed in `REAL_PIPELINES` and its mflux command module in `FAKES` (the name the
  module loads the class by, and the fake that replaces it). `isolated_cli` stops every listed class from being built
  and clears each fake's own `instances` and `fail_on_seed`; `run_command` swaps every fake in and runs the adapter
  under its own command name. A new command adds its rows there and a fake with its own `PIPELINE`, `instances` and
  `fail_on_seed`. `tests/test_isolation.py` checks all of that, including that every console script's model class
  and command module are listed.
- Fakes stand in for the mflux model class and for `apply_teacache` only; everything else is real mflux and
  mlx-teacache code. `tests/test_real_teacache.py` runs the real `apply_teacache` on `LoopingFakeZImage` and on
  `LoopingFakeQwenImage`, which run mflux's denoising loop over a tiny transformer with random weights they never
  load. The Qwen tests there also check that both classifier-free guidance branches follow one skip decision, and that
  `--low-ram` and `--pid-decode` release the transformer before the decode. `FakeTeaCache`
  builds its handle with `mlx_teacache.testing.fake_handle` and commits a generation through
  `TeaCacheStats.record` and `finalize_last_generation`. Shipped code uses no private mflux name. The tests use two
  private mlx-teacache names, the `_mflux_versions` module and its `installed_mflux_version`, which
  `test_real_teacache.py` patches to simulate a newer mflux. If an mlx-teacache release changes these, fix the fake,
  not the plugin.
- Each test's docstring starts with `Bug:` and names the one-line bug that turns it red.
- Warnings are errors in the test run, with one exception: mlx-teacache's `TeaCacheUntestedMfluxWarning` is shown, not
  raised (`filterwarnings` in `pyproject.toml`), so a run on an mflux newer than mlx-teacache has checked still
  passes. Expect a warning with `pytest.warns`, or assert there is none with
  `warnings.catch_warnings()` plus `warnings.simplefilter("error")`. Never add a blanket ignore.

## Dependencies and version pins

- Runtime dependencies: `mlx-teacache[mflux]>=0.18.1` and `mflux>=0.24`.
- mlx-teacache's `[mflux]` extra is `mflux>=0.24` with no upper bound, so nothing limits mflux from above. The direct
  `mflux` requirement is a lower bound only: 0.24 is the first mflux that imports with pillow 13
  ([mflux PR 890](https://github.com/mflux-community/mflux/pull/890)).
  Never give an mflux requirement an upper bound here, because a newer mflux runs and warns. `tests/test_wheel.py`
  checks this.
- mlx-teacache 0.18.2 records mflux 0.25.0 as its newest checked release, and 0.18.1 records 0.24.0. Neither warns on
  the release it records. On an mflux newer than the installed mlx-teacache has checked, it issues
  `TeaCacheUntestedMfluxWarning` and TeaCache still applies; on mflux 0.25.0, `pip install -U mlx-teacache` ends the
  warning. The test run shows that warning instead of failing on it (`filterwarnings` in `pyproject.toml`); the release
  job's wheel test installs the newest mflux.
- All of them come from PyPI. Don't add a `sources` table under `[tool.uv]`, or any git or path source, to a committed
  file.
- `ruff` and `ty` are pinned exactly. After you change `pyproject.toml`, run `uv lock` and
  commit `uv.lock`.

## CI

`.github/workflows/teacache.yml` (at the repository root) runs on pull requests and pushes to `main` that touch
`teacache/` or the workflow itself. It also runs all its jobs once a day. The root `lint.yml` runs on every pull
request.

- The `test` job is blocking in this workflow; branch protection requires only the unfiltered `lint / repo` check,
  because a path-filtered check never reports on pull requests that don't touch `teacache/`. It runs ruff, ty and
  pytest, including the built-wheel test, in the locked environment (the mflux release on PyPI) on Python 3.11 and
  3.13.
- The `mflux-main` and `mlx-teacache-main` jobs may fail on pull requests and pushes without blocking them. On the
  daily scheduled run they fail for real, so GitHub sends its failure notice. Each runs the drift test
  (`tests/test_mflux_drift.py`) as one step and the rest of the suite as a second step, so a moved copy of mflux code
  and a broken command show up separately. Their uv cache has its own key (`cache-suffix: git-main`), so they never
  save over the locked cache that the `test` job restores.
- `mflux-main` installs mflux from its `main` branch into the locked environment (mflux's own dependencies can move
  too). A red drift step means mflux changed something this package copies or pins: follow "When the drift test
  fails". When mflux main reports a version newer than the newest one mlx-teacache has verified, mlx-teacache issues
  `TeaCacheUntestedMfluxWarning`. The test run shows it as a warning and does not fail on it (`filterwarnings` in
  `pyproject.toml` lets that one warning through and turns every other into an error), so it fails neither this job
  nor the locked `test` job. An mlx-teacache release that records the new mflux ends the warning; it is not a change
  here.
- `mlx-teacache-main` reinstalls only mlx-teacache, from its `main` branch; mflux and every other package stay at
  the locked versions unless mlx-teacache main needs others. Red here means an mlx-teacache change would break this
  package once released.

## Releases

- The version lives in `pyproject.toml` (`version`); it is not derived from git. A release bumps it in a pull
  request, together with the dated `CHANGELOG.md` heading, which has the form `## [X.Y.Z] - YYYY-MM-DD` (see the
  newest one in `CHANGELOG.md`). `tests/test_changelog.py` fails when the newest release heading differs from
  `version` or is in another form.
- After that pull request merges, the maintainer pushes the tag `teacache-v<version>` on the merge commit. Tags carry
  the plugin's folder name because every plugin in this repository is released on its own.
- `.github/workflows/teacache-release.yml` refuses a tag that differs from `project.version` in
  `teacache/pyproject.toml` or isn't on `main`. Otherwise it runs the test job and builds the wheel and sdist from
  `teacache/`. The `test-wheel` job then installs that wheel into a fresh environment without the lock, so it gets
  the newest mflux and mlx-teacache the requirements allow (what `pip install mflux-teacache` gets), and runs the
  offline test suite against the installed package. There, mlx-teacache's warning about an mflux newer than it has
  verified stays a warning, as it is for users, instead of failing the run. Only after that does it publish to PyPI
  through Trusted Publishing and create the GitHub release.
- The tag checks catch mistakes; they are not the access control. That is the `pypi-teacache` environment the
  publish job uses: before the first tag, configure it with a required reviewer and the deployment tag rule
  `teacache-v*`, and keep both.
- Never upload to PyPI by hand.

## Pull requests

- One topic per pull request. Tests, ruff and ty pass.
- Update `README.md` and the pages under `docs/` when a command, option, refusal or metadata key changes.
- Don't commit personal paths, models, generated images, `.venv*/` or `dist/`.
