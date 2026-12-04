"""The Qwen-Image fakes against the locked mflux source: they record and denoise the way QwenImage.generate_image
does, so the command tests built on them check what the real command writes. Also the call the looping Z-Image fake
makes to build its step function, against the self._predict calls mflux's ZImage.generate_image makes on the releases
reviewed and on shapes a later one could take, and the looping fakes' random weights, which come from their own key and
not from MLX's global random state."""

import ast
import inspect
import re
import textwrap
from collections.abc import Callable
from typing import Any

import _fakes
import mlx.core as mx
import pytest
from _fakes import FakeQwenImage, LoopingFakeQwenImage, LoopingFakeZImage
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage
from mflux.models.z_image.variants.z_image import ZImage
from mlx.utils import tree_flatten


def _function_node(fn: Callable[..., Any]) -> ast.FunctionDef:
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef))


def _keyword_names(fn: Callable[..., Any], callee: str) -> set[str]:
    calls = [
        node for node in ast.walk(_function_node(fn)) if isinstance(node, ast.Call) and ast.unparse(node.func) == callee
    ]
    assert len(calls) == 1, f"{fn.__qualname__} calls {callee} {len(calls)} times"
    return {keyword.arg for keyword in calls[0].keywords if keyword.arg is not None}


def _denoising_loop(fn: Callable[..., Any]) -> str:
    loops = [
        node
        for node in ast.walk(_function_node(fn))
        if isinstance(node, ast.For) and ast.unparse(node.iter) == "config.time_steps"
    ]
    assert len(loops) == 1, f"{fn.__qualname__} has {len(loops)} loops over config.time_steps"
    return ast.dump(loops[0])


def test_fake_qwen_records_what_the_real_method_records() -> None:
    """Bug: FakeQwenImage passes ImageUtil.to_image a keyword the real QwenImage.generate_image does not (for example
    generation_parameters copied from FakeZImage), so the sidecar tests pass against a record the real command never
    writes."""
    for callee in ("ImageUtil.to_image", "Config"):
        real = _keyword_names(QwenImage.generate_image, callee)
        fake = _keyword_names(FakeQwenImage.generate_image, callee)
        assert fake == real, f"{callee}: only the fake passes {fake - real}, only mflux passes {real - fake}"
    real_to_image = _keyword_names(QwenImage.generate_image, "ImageUtil.to_image")
    assert "negative_prompt" in real_to_image and "generation_parameters" not in real_to_image  # mflux 0.22.0


def test_the_looping_fake_runs_mfluxs_qwen_loop_body_verbatim() -> None:
    """Bug: the looping fake's denoising loop differs from QwenImage.generate_image's (one transformer call bound to a
    local, a missing ctx.in_loop or mx.eval, another KeyboardInterrupt path), so a real-library test passes on a loop
    mflux does not run."""
    assert _denoising_loop(LoopingFakeQwenImage.denoise) == _denoising_loop(QwenImage.generate_image)


class _Recorder:
    def __init__(self) -> None:
        self.events: list[str] = []

    def call_before_loop(self, **kwargs: Any) -> None:
        self.events.append("before_loop")

    def call_in_loop(self, *, t: int, **kwargs: Any) -> None:
        self.events.append(f"in_loop {t}")

    def call_after_loop(self, **kwargs: Any) -> None:
        self.events.append("after_loop")


def test_the_looping_fake_qwen_denoises_every_step_then_calls_the_decode_hook(monkeypatch) -> None:
    """Bug: the tiny QwenTransformer does not accept the production-shaped latents and encodings, or decode_hook runs
    before the after-loop callbacks, so the low-RAM tests check the transformer before mflux could have dropped it."""
    model = LoopingFakeQwenImage(model_config=ModelConfig.qwen_image())
    recorder = _Recorder()
    model.callbacks.register(recorder)
    seen: list[tuple[list[str], bool]] = []
    monkeypatch.setattr(
        LoopingFakeQwenImage,
        "decode_hook",
        staticmethod(lambda fake: seen.append((list(recorder.events), fake.transformer is not None))),
    )
    assert LoopingFakeQwenImage.transformer_ref is not None
    assert LoopingFakeQwenImage.transformer_ref() is model.transformer
    assert model.transformer.img_in.weight.dtype == mx.bfloat16

    image = model.generate_image(seed=3, prompt="p", num_inference_steps=4, width=64, height=64, negative_prompt="n")

    assert seen == [(["before_loop", "in_loop 0", "in_loop 1", "in_loop 2", "in_loop 3", "after_loop"], True)]
    assert (image.negative_prompt, image.steps, image.width, image.height) == ("n", 4, 64, 64)


def _predict_of_mflux_0_24(transformer: Any) -> Any:
    """The shape of ZImage._predict in mflux 0.24.0: the transformer only."""
    raise AssertionError("only its signature is read")


def _predict_of_mflux_main(transformer: Any, compile_predict: bool = True) -> Any:
    """The shape of ZImage._predict on mflux main after 0.24.0: compile_predict=False asks for an eager step."""
    raise AssertionError("only its signature is read")


def _generate_image_of_mflux_0_24(self: Any, **kwargs: Any) -> Any:
    """The call ZImage.generate_image makes to build its step on mflux 0.24.0: the transformer only."""
    predict = self._predict(self.transformer)
    raise AssertionError(f"only its source is read, not {predict}")


def _generate_image_of_mflux_main(self: Any, **kwargs: Any) -> Any:
    """The call ZImage.generate_image makes to build its step on mflux main after 0.24.0 (e62f996)."""
    predict = self._predict(self.transformer, compile_predict=not self.ssd_stream)
    raise AssertionError(f"only its source is read, not {predict}")


@pytest.mark.parametrize(
    ("generate_image", "mflux_predict", "ssd_stream", "keywords"),
    [
        (_generate_image_of_mflux_0_24, _predict_of_mflux_0_24, False, {}),
        # _predict still takes compile_predict, but generate_image no longer passes it.
        (_generate_image_of_mflux_0_24, _predict_of_mflux_main, False, {}),
        # generate_image passes compile_predict; the fake follows it, not _predict's signature.
        (_generate_image_of_mflux_main, _predict_of_mflux_0_24, False, {"compile_predict": True}),
        (_generate_image_of_mflux_main, _predict_of_mflux_main, False, {"compile_predict": True}),
        (_generate_image_of_mflux_main, _predict_of_mflux_main, True, {"compile_predict": False}),
    ],
)
def test_the_looping_z_image_fake_builds_its_step_the_way_mflux_does(
    monkeypatch, generate_image, mflux_predict, ssd_stream: bool, keywords: dict[str, bool]
) -> None:
    """Bug: LoopingFakeZImage.denoise picks the keywords it passes self._predict from anything but the installed
    ZImage.generate_image's own call (ZImage._predict's signature, say), so on an mflux whose generate_image passes
    compile_predict=not self.ssd_stream the real-library tests never send that keyword to mlx-teacache's replacement
    and pass while every real Z-Image run fails; or the fake sends a keyword generate_image no longer passes; or it
    sends a fixed value instead of not self.ssd_stream."""
    monkeypatch.setattr(ZImage, "generate_image", generate_image)
    monkeypatch.setattr(ZImage, "_predict", staticmethod(mflux_predict))
    model = LoopingFakeZImage(model_config=ModelConfig.z_image())
    model.ssd_stream = ssd_stream
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    step = LoopingFakeZImage._predict  # the installed mflux's real step builder, copied when _fakes was imported

    def recording_predict(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        return step(*args)

    model._predict = recording_predict
    model.generate_image(seed=1, prompt="p", num_inference_steps=3, width=64, height=64)
    assert len(calls) == 1
    ((args, passed),) = calls
    assert len(args) == 1 and args[0] is model.transformer
    assert passed == keywords


LOOPING_FAKES = [(LoopingFakeZImage, ModelConfig.z_image), (LoopingFakeQwenImage, ModelConfig.qwen_image)]


def _parameters(fake: Any, model_config: Callable[[], ModelConfig]) -> dict[str, mx.array]:
    return dict(tree_flatten(fake(model_config=model_config()).transformer.parameters()))


@pytest.mark.parametrize(("fake", "model_config"), LOOPING_FAKES)
def test_building_a_looping_fake_does_not_reseed_the_global_rng(fake, model_config) -> None:
    """Bug: the fake reseeds MLX's global random state to build its weights, so every unkeyed draw after it repeats
    the same numbers whatever ran before, and a test's result depends on which fake was built last."""
    fake(model_config=model_config())
    first = mx.random.uniform(shape=(8,))
    fake(model_config=model_config())
    second = mx.random.uniform(shape=(8,))
    assert not mx.array_equal(first, second)


@pytest.mark.parametrize(("fake", "model_config"), LOOPING_FAKES)
def test_a_looping_fakes_weights_do_not_depend_on_the_global_rng(fake, model_config) -> None:
    """Bug: one of the fake transformer's randomly initialised tensors is still drawn from MLX's global random state,
    so its weights, and the decisions the real gate takes on them, change with whatever drew before the build."""
    first = _parameters(fake, model_config)
    mx.random.uniform(shape=(8,))  # moves the global random state between the two builds
    second = _parameters(fake, model_config)
    assert list(first) == list(second)
    assert [name for name in first if not mx.array_equal(first[name], second[name])] == []


@pytest.mark.parametrize(("fake", "model_config"), LOOPING_FAKES)
def test_the_redraw_leaves_the_transformers_constant_tensors_alone(monkeypatch, fake, model_config) -> None:
    """Bug: the keyed redraw replaces a tensor mflux builds as a constant (Qwen's norm_out bias is zeros until a
    checkpoint sets it; norm weights are ones) with random numbers, so the fake runs a transformer mflux never builds.

    The constants are the tensors two builds without the redraw agree on although the global random state moved
    between them; the fake must hold the same values there."""
    with monkeypatch.context() as patched:
        patched.setattr(_fakes, "redraw_linears", lambda module, key: None)
        unkeyed = _parameters(fake, model_config)
        mx.random.uniform(shape=(8,))
        moved = _parameters(fake, model_config)
    constants = [name for name in unkeyed if mx.array_equal(unkeyed[name], moved[name])]
    assert constants, "every tensor is random: the comparison below would check nothing"
    assert len(constants) < len(unkeyed), "no tensor is random: the redraw would have nothing to do"
    built = _parameters(fake, model_config)
    assert [name for name in constants if not mx.array_equal(built[name], unkeyed[name])] == []


def _generate_image_with_a_new_predict_keyword(self: Any, **kwargs: Any) -> Any:
    """A later mflux's ZImage.generate_image that passes self._predict a keyword no reviewed release passes."""
    predict = self._predict(self.transformer, compile_predict=not self.ssd_stream, stream_layers=True)
    raise AssertionError(f"only its source is read, not {predict}")


def test_the_looping_z_image_fake_refuses_a_predict_keyword_mflux_never_passed(monkeypatch) -> None:
    """Bug: the fake builds its step from ZImage._predict's signature alone, so on an mflux whose generate_image passes
    self._predict a new keyword the fake leaves it out, the real-library tests pass, and only the drift pins notice
    that every real Z-Image run hands mlx-teacache's replacement a keyword the tests never sent."""
    monkeypatch.setattr(ZImage, "generate_image", _generate_image_with_a_new_predict_keyword)
    model = LoopingFakeZImage(model_config=ModelConfig.z_image())
    with pytest.raises(TypeError, match=r"\['stream_layers'\]"):
        model.generate_image(seed=1, prompt="p", num_inference_steps=3, width=64, height=64)


def _generate_image_with_a_keyword_splat(self: Any, **kwargs: Any) -> Any:
    """A later mflux's ZImage.generate_image that hands self._predict its keywords as a dict."""
    extra = {"compile_predict": not self.ssd_stream}
    predict = self._predict(self.transformer, **extra)
    raise AssertionError(f"only its source is read, not {predict}")


def test_the_looping_z_image_fake_refuses_a_keyword_splat_into_predict(monkeypatch) -> None:
    """Bug: the keyword check drops a ** splat at the self._predict call, so on an mflux that hands _predict a dict of
    keywords the fake passes none of them, and the real-library tests never send what every real Z-Image run sends."""
    monkeypatch.setattr(ZImage, "generate_image", _generate_image_with_a_keyword_splat)
    model = LoopingFakeZImage(model_config=ModelConfig.z_image())
    with pytest.raises(TypeError, match=r"\*\*extra"):
        model.generate_image(seed=1, prompt="p", num_inference_steps=3, width=64, height=64)


def _generate_image_with_two_steps(self: Any, **kwargs: Any) -> Any:
    """A later mflux's ZImage.generate_image that builds a second step function (each call alone is one the fake
    accepts, so only the count can refuse it)."""
    predict = self._predict(self.transformer)
    second = self._predict(self.transformer)
    raise AssertionError(f"only its source is read, not {predict} or {second}")


def test_the_looping_z_image_fake_refuses_a_generate_image_that_calls_predict_twice(monkeypatch) -> None:
    """Bug: the keyword check reads only the first of two self._predict calls, so on an mflux that builds a second
    step function the fake builds one, and the real-library tests never run the step mflux runs with the other."""
    monkeypatch.setattr(ZImage, "generate_image", _generate_image_with_two_steps)
    model = LoopingFakeZImage(model_config=ModelConfig.z_image())
    with pytest.raises(TypeError, match="calls self._predict 2 times"):
        model.generate_image(seed=1, prompt="p", num_inference_steps=3, width=64, height=64)


def _generate_image_with_a_second_positional(self: Any, **kwargs: Any) -> Any:
    """A later mflux's ZImage.generate_image that passes self._predict a new argument by position."""
    predict = self._predict(self.transformer, not self.ssd_stream)
    raise AssertionError(f"only its source is read, not {predict}")


def _generate_image_with_a_positional_splat(self: Any, **kwargs: Any) -> Any:
    """A later mflux's ZImage.generate_image that passes self._predict its positional arguments as a * splat."""
    parts = (self.transformer,)
    predict = self._predict(*parts)
    raise AssertionError(f"only its source is read, not {predict}")


@pytest.mark.parametrize(
    ("generate_image", "shown"),
    [
        (_generate_image_with_a_second_positional, "not self.ssd_stream"),
        (_generate_image_with_a_positional_splat, "*parts"),
    ],
)
def test_the_looping_z_image_fake_refuses_positional_arguments_besides_the_transformer(
    monkeypatch, generate_image, shown: str
) -> None:
    """Bug: the keyword check reads only keywords, so on an mflux that passes self._predict a new argument by position
    (or as a * splat) the fake passes the transformer alone, and the real-library tests never send that argument to
    mlx-teacache's replacement."""
    monkeypatch.setattr(ZImage, "generate_image", generate_image)
    model = LoopingFakeZImage(model_config=ModelConfig.z_image())
    with pytest.raises(TypeError, match=re.escape(shown)):
        model.generate_image(seed=1, prompt="p", num_inference_steps=3, width=64, height=64)


def _generate_image_without_a_step(self: Any, **kwargs: Any) -> Any:
    """A later mflux's ZImage.generate_image that builds its step some other way than self._predict(...)."""
    raise AssertionError("only its source is read")


def test_the_looping_z_image_fake_refuses_a_generate_image_that_does_not_call_predict(monkeypatch) -> None:
    """Bug: the keyword check reads no self._predict call as one without keywords, so on an mflux whose generate_image
    builds its step another way the fake keeps calling _predict and the real-library tests check a path mflux left."""
    monkeypatch.setattr(ZImage, "generate_image", _generate_image_without_a_step)
    model = LoopingFakeZImage(model_config=ModelConfig.z_image())
    with pytest.raises(TypeError, match="calls self._predict 0 times"):
        model.generate_image(seed=1, prompt="p", num_inference_steps=3, width=64, height=64)
