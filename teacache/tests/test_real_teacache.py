"""The real mlx_teacache.apply_teacache on a fake model, without weights: the parts of the library's contract the
command relies on and FakeTeaCache cannot show."""

import gc
import importlib.metadata
import json
import tomllib
import warnings
import weakref
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_teacache
import pytest
from _fakes import FakeZImage, LoopingFakeQwenImage, LoopingFakeZImage
from conftest import _clear_fakes
from mflux.callbacks.instances.battery_saver import BatterySaver
from mflux.callbacks.instances.memory_saver import MemorySaver
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import AVAILABLE_MODELS
from mflux.models.qwen.cli import qwen_image_generate
from mflux.models.qwen.model.qwen_transformer.qwen_transformer_block import QwenTransformerBlock
from mflux.models.z_image.cli import z_image_generate
from mflux.models.z_image.latent_creator import ZImageLatentCreator
from mlx_teacache import TeaCacheUncalibratedCheckpointWarning, TeaCacheUntestedMfluxWarning, _mflux_versions
from mlx_teacache.testing import reset_untested_mflux_warning

from mflux.extras.teacache import _core, qwen_image

PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"
LOCK = Path(__file__).parents[1] / "uv.lock"


class _Transformer:
    """Stands in for the transformer the predict closure is built over; only its lifetime matters here."""


def test_the_predict_closure_is_the_only_holder_of_the_transformer() -> None:
    """Bug: mlx-teacache's predict factory or its handle keeps a reference to the transformer it was called with, so
    after mflux drops its predict closure (`del predict` before the after-loop callbacks), --low-ram's MemorySaver
    sets model.transformer = None and the weights still stay resident through the decode."""
    model = FakeZImage(model_config=AVAILABLE_MODELS["z-image"])
    handle = mlx_teacache.apply_teacache(model)
    factory = model._predict
    assert factory.__qualname__.startswith("make_teacache_predict_factory"), factory.__qualname__
    transformer = _Transformer()
    alive = weakref.ref(transformer)
    predict = factory(transformer)
    del transformer
    gc.collect()
    assert alive() is not None, "the closure must hold the transformer while mflux's loop runs"
    del predict
    gc.collect()
    assert alive() is None
    assert model._predict is factory and handle.stats is not None  # both still exist, and neither held it


def _run_with_the_real_library(
    run_command, monkeypatch, tmp_path: Path, *, extra_argv: tuple[str, ...] = (), **extra_kwargs
):
    """Runs the command on LoopingFakeZImage with the real apply_teacache, passing it what run() passes merged with
    extra_kwargs (an extra_kwargs key replaces run()'s, and only one run() left as None), and extra_argv after the
    command's usual arguments. Returns the model, the one handle and the image's JSON sidecar."""
    applied: list[tuple[LoopingFakeZImage, mlx_teacache.TeaCacheHandle]] = []

    def apply_and_keep(flux, **kwargs):
        assert all(kwargs.get(k) is None for k in extra_kwargs if k in kwargs), kwargs
        handle = mlx_teacache.apply_teacache(flux, **{**kwargs, **extra_kwargs})
        applied.append((flux, handle))
        return handle

    monkeypatch.setattr(_core, "apply_teacache", apply_and_keep)
    monkeypatch.setattr(z_image_generate, "ZImage", LoopingFakeZImage)
    # mflux's battery check runs pmset; a laptop below 10 % would stop the run.
    monkeypatch.setattr(BatterySaver, "_get_battery_percentage", lambda self: None)
    out = tmp_path / "out.png"
    run_command(
        ["--prompt", "x", "--seed", "7", "--steps", "6", "--width", "64", "--height", "64", "--make-conf",
         "--output", str(out), *extra_argv]
    )  # fmt: skip
    ((model, handle),) = applied
    return model, handle, json.loads(out.with_suffix(".metadata.json").read_text())


def test_the_real_apply_teacache_commits_what_the_command_records(run_command, monkeypatch, tmp_path: Path) -> None:
    """Bug: the command and the real library disagree on the apply/generate/commit path that FakeTeaCache only
    imitates: run() applies TeaCache where mflux's callbacks never reach its lifecycle callback, or reads the stats
    before the wrapped generate_image commits them, so the image records nothing or another generation's counts."""
    _, handle, recorded = _run_with_the_real_library(run_command, monkeypatch, tmp_path)
    assert handle.stats.generations == 1
    decisions = [step.decision for step in handle.stats.last_generation.decisions]
    assert len(decisions) == 6, decisions
    assert decisions[0] == decisions[-1] == "forced"
    assert recorded["teacache_active_steps"] == 6
    assert recorded["teacache_skipped_steps"] == decisions.count("skipped")
    assert recorded["teacache_threshold"] == 0.12
    assert recorded["teacache_variant"] == "z-image-base"


def test_the_skipped_steps_the_real_library_decides_are_the_ones_the_image_records(
    run_command, monkeypatch, tmp_path: Path
) -> None:
    """Bug: the record counts a label the real gate never writes for a skipped step, so every image says it skipped
    0 steps; or the real gate computes a step these settings let it skip. Caller coefficients are not clamped to a
    calibrated range: a polynomial that predicts almost no change keeps the accumulator under the 0.20 threshold
    passed with it, so the real gate skips every step between the forced first and last except the one that seeds the
    cache. The test checks the whole decision list (forced, computed, skipped, skipped, skipped, forced on
    mlx-teacache 0.18.1) and that the image records its 3 skipped steps."""
    _, handle, recorded = _run_with_the_real_library(
        run_command, monkeypatch, tmp_path, coefficients=(0.0, 0.0, 0.0, 0.0, 1e-4), rel_l1_thresh=0.20
    )
    decisions = [step.decision for step in handle.stats.last_generation.decisions]
    # Exact on purpose: these coefficients price every gated step 1e-4 whatever the random weights measure.
    assert decisions == ["forced", "computed", "skipped", "skipped", "skipped", "forced"], decisions
    assert recorded["teacache_skipped_steps"] == 3
    assert recorded["teacache_active_steps"] == 6


def test_the_real_lifecycle_callback_runs_before_mflux_memory_saver(run_command, monkeypatch, tmp_path: Path) -> None:
    """Bug: run() registers mflux's callbacks before apply_teacache, so MemorySaver's after-loop step (mx.clear_cache,
    or dropping the transformer with --low-ram) runs before mlx-teacache's own after-loop callback releases its cached
    residuals; those buffers go back to MLX's cache pool after the clear and stay resident through the decode.
    test_run.py checks the order with FakeTeaCache's marker; this checks where the real library registers."""
    model, _, _ = _run_with_the_real_library(run_command, monkeypatch, tmp_path)
    after_loop = model.callbacks.after_loop
    teacache_positions = [i for i, cb in enumerate(after_loop) if type(cb).__module__.startswith("mlx_teacache.")]
    saver_positions = [i for i, cb in enumerate(after_loop) if isinstance(cb, MemorySaver)]
    assert len(teacache_positions) == 1, [type(cb) for cb in after_loop]
    assert len(saver_positions) == 1, [type(cb) for cb in after_loop]
    assert teacache_positions[0] < saver_positions[0]


@pytest.fixture
def rearmed_untested_mflux_warning() -> Iterator[None]:
    """The library warns once per process, and an earlier real-library test has usually used that up."""
    reset_untested_mflux_warning()
    yield
    reset_untested_mflux_warning()


# The pair the lock holds, reviewed together: mlx-teacache 0.18.2 verified mflux up to 0.25.0.
REVIEWED_PAIR = ("0.25.0", "0.18.2")


def locked_versions(*names: str) -> tuple[str, ...]:
    """The versions uv.lock pins for these packages, in the order given. Fails when the lock holds a package more than
    once (a fork by Python version or platform): one version per name could hide the other."""
    lock = tomllib.loads(LOCK.read_text(encoding="utf-8"))
    entries = {name: [p["version"] for p in lock["package"] if p["name"] == name] for name in names}
    assert all(len(versions) == 1 for versions in entries.values()), f"uv.lock holds one entry per name: {entries}"
    return tuple(entries[name][0] for name in names)


def test_the_reviewed_pair_is_the_locked_pair() -> None:
    """Bug: uv.lock moves mflux or mlx-teacache to a pair nobody reviewed and REVIEWED_PAIR stays behind, so the test
    below skips on every job and nothing goes red; or the lock forks one of them into two versions and the check reads
    only one."""
    assert locked_versions("mflux", "mlx-teacache") == REVIEWED_PAIR


def test_the_untested_mflux_filter_names_the_class_where_the_library_exports_it() -> None:
    """Bug: pyproject.toml's filterwarnings entry names the warning by an internal module path
    (mlx_teacache.errors), which mlx-teacache's stability promise does not cover; when the library moves that module,
    pytest cannot import the category and no test runs. Another filter entry is no concern of this test."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    entries = pyproject["tool"]["pytest"]["ini_options"]["filterwarnings"]
    categories = [entry.split(":")[2] for entry in entries if entry.count(":") >= 2 and entry.split(":")[2]]
    assert "mlx_teacache.TeaCacheUntestedMfluxWarning" in categories
    assert [
        category for category in categories if category.startswith("mlx_teacache.") and category.count(".") > 1
    ] == []
    assert "TeaCacheUntestedMfluxWarning" in mlx_teacache.__all__


@pytest.mark.usefixtures("rearmed_untested_mflux_warning")
def test_the_reviewed_pair_runs_without_the_untested_mflux_warning(run_command, monkeypatch, tmp_path: Path) -> None:
    """Bug: the library starts warning on the mflux it says it verified, so every run of the locked pair tells the
    user it is unchecked. Any other installed pair skips; the mflux-main and mlx-teacache-main jobs and the wheel
    test can have one."""
    installed = (importlib.metadata.version("mflux"), importlib.metadata.version("mlx-teacache"))
    if installed != REVIEWED_PAIR:
        pytest.skip(f"checks the reviewed pair {REVIEWED_PAIR} (mflux, mlx-teacache); this run has {installed}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run_with_the_real_library(run_command, monkeypatch, tmp_path)
    assert [str(w.message) for w in caught if issubclass(w.category, TeaCacheUntestedMfluxWarning)] == []
    assert (tmp_path / "out.png").is_file()


@pytest.mark.usefixtures("rearmed_untested_mflux_warning")
def test_a_newer_mflux_than_the_library_verified_warns_and_still_saves(
    run_command, monkeypatch, tmp_path: Path
) -> None:
    """Bug: the command swallows or filters mlx-teacache's untested-mflux warning, turns it into a refusal, or records
    the version from anywhere but the handle, so a user on a newer mflux never learns it is unchecked, or gets no image.

    installed_mflux_version is private to the library, and the one place apply_teacache reads the version from both for
    the warning and for handle.mflux_version; nothing public can make it see another mflux."""
    monkeypatch.setattr(_mflux_versions, "installed_mflux_version", lambda: "99.0.0")
    with pytest.warns(TeaCacheUntestedMfluxWarning):
        _, _, recorded = _run_with_the_real_library(run_command, monkeypatch, tmp_path)
    assert (tmp_path / "out.png").is_file()
    assert recorded["teacache_mflux_version"] == "99.0.0"


def test_the_real_handle_fills_both_keys_in_the_z_image_sidecar(run_command, monkeypatch, tmp_path: Path) -> None:
    """Bug: the plugin reads a handle attribute the real library does not set the way the fake does, so the fake's tests
    pass while the real Z-Image command leaves the keys out or records the handle's placeholder."""
    _, handle, recorded = _run_with_the_real_library(run_command, monkeypatch, tmp_path)
    assert recorded["teacache_decision_rule_revision"] == handle.decision_rule_revision
    assert handle.decision_rule_revision >= 1
    assert recorded["teacache_mflux_version"] == importlib.metadata.version("mflux")


@pytest.mark.parametrize("compile_predict", [True, False])
def test_a_z_image_run_does_not_crash_when_mflux_passes_compile_predict(compile_predict: bool) -> None:
    """Bug: mlx-teacache's Z-Image predict replacement accepts only the transformer, or only one value of
    compile_predict, so on an mflux whose ZImage.generate_image calls
    self._predict(self.transformer, compile_predict=not self.ssd_stream), every Z-Image run with TeaCache stops with a
    TypeError after the weights load, before its first denoising step.

    The test does not run the command: it replays by hand the first step of mflux's generate_image loop. The callback
    context starts, the before-loop callbacks run, the factory is called with compile_predict, then one denoising step
    and the in-loop callbacks. True is what mflux passes on the command's path, where the model is not streamed. False
    is what mflux passes for a model loaded with ssd_stream=True, which mlx-teacache 0.18.1 refuses at apply, so False
    is checked only as the keyword's other value. The step returns one noise prediction per latent."""
    model = LoopingFakeZImage(model_config=AVAILABLE_MODELS["z-image"])
    mlx_teacache.apply_teacache(model)
    config = Config(
        model_config=model.model_config,
        num_inference_steps=6,
        width=64,
        height=64,
        guidance=4.0,
        scheduler="flow_match_euler_discrete",
    )
    latents = ZImageLatentCreator.create_noise(7, config.height, config.width)
    text_encodings = mx.random.normal((7, LoopingFakeZImage.CAPTION_DIM), key=mx.random.key(1)).astype(mx.bfloat16)
    ctx = model.callbacks.start(seed=7, prompt="x", config=config)
    ctx.before_loop(latents)
    predict = model._predict(model.transformer, compile_predict=compile_predict)
    t = config.init_time_step  # the first step of mflux's loop over config.time_steps
    sigma_t = config.scheduler.sigmas[t].reshape((1,))
    noise = predict(
        latents=latents,
        timestep=mx.ones_like(sigma_t) - sigma_t,
        sigmas=config.scheduler.sigmas,
        text_encodings=text_encodings,
        negative_encodings=text_encodings,
        guidance=config.guidance,
    )
    ctx.in_loop(t, config.scheduler.step(noise=noise, timestep=t, latents=latents))
    mx.eval(noise)
    assert noise.shape == latents.shape == (16, 1, 8, 8)  # ZImageLatentCreator: (16, 1, height // 8, width // 8)
    assert bool(mx.all(mx.isfinite(noise)))


def test_real_library_warns_once_for_an_unknown_z_image_checkpoint(run_command, monkeypatch, tmp_path: Path) -> None:
    """Bug: for a local folder the plugin's model-path warning is lost (the folder is taken for a known copy of the
    calibrated checkpoint), or the real library warns as well (the command hands it a config named after the folder),
    so the user gets no warning for one unverified Z-Image checkpoint, or two."""
    (tmp_path / "weights").mkdir()  # the test's own directory is the working directory
    with pytest.warns(TeaCacheUncalibratedCheckpointWarning) as caught:
        _run_with_the_real_library(run_command, monkeypatch, tmp_path, extra_argv=("--model", "./weights"))
    messages = [str(w.message) for w in caught if issubclass(w.category, TeaCacheUncalibratedCheckpointWarning)]
    assert len(messages) == 1, messages
    assert messages[0].startswith("./weights may not be Tongyi-MAI/Z-Image,"), messages
    assert (tmp_path / "out.png").is_file()


# Qwen-Image: the real library proxies model.transformer and runs both CFG branches through it.

QWEN_ARGV = ["--prompt", "x", "--seed", "7", "--steps", "6", "--width", "64", "--height", "64"]


@pytest.fixture
def restored_cache_limit() -> Iterator[None]:
    """MemorySaver sets MLX's cache limit for the whole process (1 GB with --low-ram); put it back for later tests."""
    before = mx.set_cache_limit(0)
    mx.set_cache_limit(before)
    yield
    mx.set_cache_limit(before)


def _run_qwen_with_the_real_library(
    run_command,
    monkeypatch,
    tmp_path: Path,
    argv: list[str],
    *,
    on_apply: Any = None,
    **extra_kwargs: Any,
) -> tuple[LoopingFakeQwenImage, mlx_teacache.TeaCacheHandle, Path]:
    """Runs the Qwen command on LoopingFakeQwenImage with the real apply_teacache (what run() passes merged with
    extra_kwargs; an extra_kwargs key replaces run()'s, and only one run() left as None), then on_apply(model) right
    after it, before run() registers mflux's callbacks. Returns the model, the one handle and the output path."""
    applied: list[tuple[LoopingFakeQwenImage, mlx_teacache.TeaCacheHandle]] = []

    def apply_and_keep(flux, **kwargs):
        assert all(kwargs.get(k) is None for k in extra_kwargs if k in kwargs), kwargs
        handle = mlx_teacache.apply_teacache(flux, **{**kwargs, **extra_kwargs})
        applied.append((flux, handle))
        if on_apply is not None:
            on_apply(flux)
        return handle

    monkeypatch.setattr(_core, "apply_teacache", apply_and_keep)
    monkeypatch.setattr(qwen_image_generate, "QwenImage", LoopingFakeQwenImage)
    monkeypatch.setattr(BatterySaver, "_get_battery_percentage", lambda self: None)
    out = tmp_path / "out.png"
    run_command([*argv, "--output", str(out)], qwen_image.ADAPTER)
    ((model, handle),) = applied
    return model, handle, out


def _decisions(handle: mlx_teacache.TeaCacheHandle) -> list[str]:
    return [step.decision for step in handle.stats.last_generation.decisions]


# The gate signal is float32: the float32 latents promote through the tiny transformer's bfloat16 weights, so no
# bfloat16 rounding moves the measured change. The exact decision list below does not hang on one weight draw: on the
# looping fake's keyed weights (mx.random.key(0)) the largest accumulated price is about 0.19 against the 0.25
# threshold, and the forty weight keys 0 to 39 all gave the same list, with a largest accumulated price of 0.184 to
# 0.228 (mflux 0.24.0, mlx-teacache 0.18.1). A red list means re-read mlx-teacache's gate and mflux's Qwen forward for
# what changed, not re-pin the list.


def test_qwen_real_apply_commits_what_the_command_records(run_command, monkeypatch, tmp_path: Path) -> None:
    """Bug: the Qwen command and the real library disagree on the apply/generate/commit path: run() reads the stats
    before the wrapped generate_image commits them, the library records one decision per transformer call (two per
    step), the gate skips a step its accumulator does not allow or computes one it does, or the image records another
    variant, threshold or skip count than the one the library ran.

    The window is exact, from mlx-teacache 0.18.1's gate: step 0 is forced (it only anchors the signal; a forced step
    caches nothing), step 1 has no cached residual yet so it computes and seeds, and step 5 is forced. Steps 2 to 4 are
    gated: each measures the change of the modulated block-0 input, clamps it into qwen-image-2512's calibrated range
    and adds the fit's price to an accumulator; a step under the 0.25 default skips and keeps the sum, a step at or over
    it computes and resets it to 0. On the fake's weights the sum stays under 0.25 through step 4, so all three gated
    steps skip and the sum rises at each."""
    threshold = 0.25  # qwen-image-2512's default, which the command runs with when no threshold is passed
    _, handle, out = _run_qwen_with_the_real_library(run_command, monkeypatch, tmp_path, [*QWEN_ARGV, "--make-conf"])
    recorded = json.loads(out.with_suffix(".metadata.json").read_text())
    assert handle.stats.generations == 1
    decisions = _decisions(handle)
    gated = handle.stats.last_generation.decisions[2:5]
    accumulated = [step.accumulated_distance for step in gated]
    assert all(step.rel_l1 is not None for step in gated), [step.rel_l1 for step in gated]
    for step in gated:  # each gated decision agrees with the accumulator the gate kept
        if step.decision == "skipped":
            assert 0.0 < step.accumulated_distance < threshold, (decisions, accumulated)
        else:
            assert (step.decision, step.accumulated_distance) == ("computed", 0.0), (decisions, accumulated)
    assert decisions == ["forced", "computed", "skipped", "skipped", "skipped", "forced"], (decisions, accumulated)
    assert accumulated[0] < accumulated[1] < accumulated[2], accumulated
    assert recorded["teacache_active_steps"] == 6
    assert recorded["teacache_skipped_steps"] == 3
    assert recorded["teacache_threshold"] == 0.25
    assert recorded["teacache_variant"] == "qwen-image-2512"


def test_the_real_handle_fills_both_keys_in_the_qwen_sidecar(run_command, monkeypatch, tmp_path: Path) -> None:
    """Bug: the Qwen variant's handle does not carry the revision or the mflux version the way the Z-Image one does (the
    library records them after the variant's apply), so the real Qwen command leaves the keys out or records a
    placeholder."""
    _, handle, out = _run_qwen_with_the_real_library(run_command, monkeypatch, tmp_path, [*QWEN_ARGV, "--make-conf"])
    recorded = json.loads(out.with_suffix(".metadata.json").read_text())
    assert recorded["teacache_decision_rule_revision"] == handle.decision_rule_revision
    assert handle.decision_rule_revision >= 1
    assert recorded["teacache_mflux_version"] == importlib.metadata.version("mflux")


def test_both_branches_share_one_decision_and_skip_together(run_command, monkeypatch, tmp_path: Path) -> None:
    """Bug: the negative CFG branch takes its own gate decision, or runs the transformer blocks on a step the positive
    branch skipped, so Qwen's skip saves half of what the record says (or none) and the decisions count two per step.

    With caller coefficients (0, 0, 0, 0, 1e-4) every gated step is priced 1e-4, under the 0.20 threshold passed with
    them, and nothing clamps it: forced, computed (the seed), skipped x3, forced. Three steps compute, each running
    both blocks on both branches: 2 x 2 x 3 = 12 block calls."""
    block_calls = [0]
    real_call = QwenTransformerBlock.__call__

    def counted(self, *args: Any, **kwargs: Any) -> Any:
        block_calls[0] += 1
        return real_call(self, *args, **kwargs)

    monkeypatch.setattr(QwenTransformerBlock, "__call__", counted)
    _, handle, _ = _run_qwen_with_the_real_library(
        run_command, monkeypatch, tmp_path, QWEN_ARGV, coefficients=(0.0, 0.0, 0.0, 0.0, 1e-4), rel_l1_thresh=0.20
    )
    # Exact on purpose: these coefficients price every gated step 1e-4 whatever the random weights measure.
    assert _decisions(handle) == ["forced", "computed", "skipped", "skipped", "skipped", "forced"]
    assert block_calls[0] == 12


class _AliveAtBeforeLoop:
    """Registered on the model right after apply_teacache: at before_loop it records what is alive and takes a weak
    reference to one weight array of the inner transformer, for the decode-time check."""

    def __init__(self, model: LoopingFakeQwenImage, seen: dict[str, Any], weight_refs: list[Any]) -> None:
        self.model = model
        self.seen = seen
        self.weight_refs = weight_refs

    def call_before_loop(self, **kwargs: Any) -> None:
        inner = LoopingFakeQwenImage.transformer_ref and LoopingFakeQwenImage.transformer_ref()
        if inner is not None:
            self.weight_refs.append(weakref.ref(inner.img_in.weight))
        del inner
        self.seen["before_loop"] = _alive(self.model)


def _alive(model: LoopingFakeQwenImage) -> dict[str, bool]:
    gc.collect()
    ref = LoopingFakeQwenImage.transformer_ref
    return {
        "model.transformer": model.transformer is not None,
        "inner transformer": ref is not None and ref() is not None,
    }


def _run_and_watch_the_transformer(run_command, monkeypatch, tmp_path: Path, flags: list[str]) -> dict[str, Any]:
    """Runs one seed with the real library and returns what was alive at before_loop and at decode (decode_hook),
    plus whether the weight array taken at before_loop was still alive at decode. Records only: an assertion
    raised inside the run would end in run()'s own error handling."""
    seen: dict[str, Any] = {}
    weight_refs: list[Any] = []

    def register_watcher(model: LoopingFakeQwenImage) -> None:
        model.callbacks.register(_AliveAtBeforeLoop(model, seen, weight_refs))

    def at_decode(model: LoopingFakeQwenImage) -> None:
        seen["decode"] = _alive(model)
        seen["weight at decode"] = bool(weight_refs) and weight_refs[0]() is not None

    monkeypatch.setattr(LoopingFakeQwenImage, "decode_hook", at_decode)
    _run_qwen_with_the_real_library(run_command, monkeypatch, tmp_path, [*QWEN_ARGV, *flags], on_apply=register_watcher)
    seen["weight taken"] = len(weight_refs) == 1
    return seen


@pytest.mark.usefixtures("restored_cache_limit")
@pytest.mark.parametrize("flag", ["--low-ram", "--pid-decode"])
def test_low_ram_releases_the_qwen_transformer_before_decode(run_command, monkeypatch, tmp_path: Path, flag) -> None:
    """Bug: with --low-ram or --pid-decode (one seed) mflux's MemorySaver sets model.transformer = None after the loop,
    but the TeaCache proxy, its handle or its rollback still holds the real transformer, so the weights stay resident
    through the decode."""
    seen = _run_and_watch_the_transformer(run_command, monkeypatch, tmp_path, [flag])
    assert seen["weight taken"]
    assert seen["before_loop"] == {"model.transformer": True, "inner transformer": True}
    assert seen["decode"] == {"model.transformer": False, "inner transformer": False}
    assert seen["weight at decode"] is False


@pytest.mark.usefixtures("restored_cache_limit")
def test_without_either_flag_the_qwen_transformer_lives_through_decode(run_command, monkeypatch, tmp_path) -> None:
    """Bug: the release check is vacuous: the watcher's weak references die whatever mflux does (a reference taken to
    a temporary, a gc that frees a live model), so the release test passes without MemorySaver dropping anything."""
    seen = _run_and_watch_the_transformer(run_command, monkeypatch, tmp_path, [])
    assert seen["weight taken"]
    assert seen["decode"] == {"model.transformer": True, "inner transformer": True}
    assert seen["weight at decode"] is True


def test_real_library_warns_once_for_an_unknown_qwen_checkpoint(run_command, monkeypatch, tmp_path: Path) -> None:
    """Bug: for a local folder the plugin warns and the real library warns again (or neither does), so the user gets
    two warnings for one unverified checkpoint, or none, or one that does not name the checkpoint the settings were
    tuned on."""
    (tmp_path / "weights").mkdir()  # the test's own directory is the working directory
    with pytest.warns(TeaCacheUncalibratedCheckpointWarning) as caught:
        _run_qwen_with_the_real_library(run_command, monkeypatch, tmp_path, [*QWEN_ARGV, "--model", "./weights"])
    messages = [str(w.message) for w in caught if issubclass(w.category, TeaCacheUncalibratedCheckpointWarning)]
    assert len(messages) == 1, messages
    assert "Qwen/Qwen-Image-2512" in messages[0]


def test_the_looping_qwen_fakes_class_state_is_cleared_between_tests(monkeypatch) -> None:
    """Bug: the per-test reset leaves LoopingFakeQwenImage's class-level decode_hook or transformer_ref set, so a test
    that set the hook without monkeypatch makes every later looping run call it."""
    monkeypatch.setattr(LoopingFakeQwenImage, "decode_hook", lambda model: None)
    monkeypatch.setattr(LoopingFakeQwenImage, "transformer_ref", lambda: None)
    _clear_fakes()
    assert LoopingFakeQwenImage.decode_hook is None
    assert LoopingFakeQwenImage.transformer_ref is None
