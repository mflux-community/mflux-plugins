"""Fakes at the two boundaries this package owns nothing behind: the mflux model class (weights,
Metal) and mlx_teacache.apply_teacache (it rewires a real transformer). Every call is bound against
the real signature, so a keyword the real code doesn't take fails the test. Modelled on mflux's
tests/cli/helpers/command_fakes.py.

FakeTeaCache builds its handle with mlx_teacache.testing.fake_handle, and commits a generation through
TeaCacheStats.record and finalize_last_generation, the methods of the public stats type the library's own
lifecycle uses."""

import ast
import importlib.metadata
import inspect
import textwrap
import warnings
import weakref
from collections.abc import Callable
from typing import Any, ClassVar

import mlx.core as mx
import mlx.nn as nn
import mlx_teacache
from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.compute_precision.compute_precision import ComputePrecision
from mflux.models.common.config.config import Config
from mflux.models.common.vae.block_decoder import VAEBlockDecoder
from mflux.models.common.vae.vae_decode_options import VAEDecodeOptions
from mflux.models.qwen.latent_creator.qwen_latent_creator import QwenLatentCreator
from mflux.models.qwen.model.qwen_transformer.qwen_transformer import QwenTransformer
from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage
from mflux.models.z_image.latent_creator import ZImageLatentCreator
from mflux.models.z_image.model.z_image_transformer.transformer import ZImageTransformer
from mflux.models.z_image.variants.z_image import ZImage
from mflux.utils.exceptions import StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil
from mlx.utils import tree_unflatten
from mlx_teacache import StepDecision, TeaCacheHandle
from mlx_teacache.testing import fake_handle


class FakeVAE:
    """Stands in for ZImage.vae, which only the decode reads. It carries the decode mode ZImageInitializer sets (row
    strips) for VAEDecodeOptions.apply to switch."""

    def __init__(self) -> None:
        self.decode_mode = VAEBlockDecoder.LOW_MEMORY


class FakeZImage:
    """Stands in for ZImage. Construction is what ZImageCommand.load() does, so an empty
    `instances` means no weights were loaded. generate_image builds its GeneratedImage the way the locked
    mflux's ZImage.generate_image does (guidance forced to 0.0 on a model without guidance, the scheduler
    default resolved, a real Config, the real ImageUtil.to_image with the same keywords), so a save
    writes a real PNG and a real JSON sidecar with the fields mflux writes: steps, guidance, image_path,
    image_strength, pid_*, and float32 / compute_precision / vae_full_precision (and small_text_encoder, on an
    mflux whose ZImage takes it) in generation_parameters.

    Two fields are simpler than the real ones, safe because no test here passes --lora or reads them
    back: lora_paths / lora_scales are the values passed to __init__ (the real LoRALoader resolves
    names to local files), and quantize is the requested bit width (the real WeightApplier can
    resolve it from the checkpoint's stored quantization)."""

    PIPELINE: ClassVar[type] = ZImage
    init_signature = inspect.signature(ZImage.__init__)  # read at import, before conftest blocks the real __init__
    generate_signature = inspect.signature(ZImage.generate_image)
    instances: ClassVar[list["FakeZImage"]] = []
    fail_on_seed: ClassVar[dict[int, BaseException]] = {}

    def __init__(self, **kwargs: Any) -> None:
        bound = self.init_signature.bind(self, **kwargs)
        bound.apply_defaults()
        self.init_kwargs = kwargs
        self.model_config = bound.arguments["model_config"]
        self.float32 = bound.arguments["float32"]
        self.compute_precision = ComputePrecision(bound.arguments["compute_precision"])
        # mflux main after 0.24.0 takes small_text_encoder (the initializer sets it on the model); 0.24.0 has no such
        # keyword, and its ZImage records no such key.
        self.small_text_encoder = bound.arguments.get("small_text_encoder", False)
        # The real ZImageInitializer sets these from the loaded weights and LoRALoader; see the class docstring.
        self.bits = bound.arguments["quantize"]
        self.lora_paths = bound.arguments["lora_paths"]
        self.lora_scales = bound.arguments["lora_scales"]
        self.callbacks = CallbackRegistry()
        self.tiling_config = None
        self.vae = FakeVAE()
        self.generate_calls: list[dict[str, Any]] = []
        # The generation_parameters dict each returned image held, kept by identity: the image may share it.
        self.returned_parameters: list[dict[str, Any]] = []
        type(self).instances.append(self)

    def generate_image(self, **kwargs: Any) -> GeneratedImage:
        bound = self.generate_signature.bind(self, **kwargs)
        bound.apply_defaults()
        self.generate_calls.append(kwargs)
        failure = type(self).fail_on_seed.get(kwargs["seed"])
        if failure is not None:
            raise failure
        call = bound.arguments
        # From here on, the steps of the locked mflux's ZImage.generate_image that decide what the image records:
        # the same guidance and scheduler resolution, a real Config, and the real ImageUtil.to_image with the
        # same keywords. Only the pixels (a blank decode) and generation_time (no tqdm loop) are made up.
        guidance = call["guidance"] if self.model_config.supports_guidance else 0.0
        scheduler = call["scheduler"]
        if scheduler is None:
            scheduler = "flow_match_euler_discrete" if self.model_config.supports_guidance else "linear"
        config = Config(
            width=call["width"],
            height=call["height"],
            guidance=guidance,
            scheduler=scheduler,
            image_path=call["image_path"],
            image_strength=call["image_strength"],
            model_config=self.model_config,
            num_inference_steps=call["num_inference_steps"],
        )
        self.denoise(config=config, seed=call["seed"], prompt=call["prompt"])
        image = ImageUtil.to_image(
            decoded_latents=mx.zeros((1, 3, 16, 16)),
            config=config,
            seed=call["seed"],
            prompt=call["prompt"],
            quantization=self.bits,
            lora_paths=self.lora_paths,
            lora_scales=self.lora_scales,
            image_path=config.image_path,
            image_strength=config.image_strength,
            generation_time=0.01,
            negative_prompt=call["negative_prompt"],
            pid_decode=call["pid_decode"],
            pid_degrade_sigma=call["pid_degrade_sigma"],
            generation_parameters={
                **({"float32": True} if self.float32 else {}),
                **self.compute_precision.generation_parameters(),
                **VAEDecodeOptions.generation_parameters(self),
                **({"small_text_encoder": True} if self.small_text_encoder else {}),
            },
        )
        self.returned_parameters.append(image.generation_parameters)
        return image

    def denoise(self, *, config: Config, seed: int, prompt: str) -> None:
        """No denoising loop and no callbacks: the image is made up, and FakeTeaCache commits its own record."""


def redraw_linears(module: nn.Module, key: mx.array) -> None:
    """Redraws every randomly initialised tensor in module from key, so its weights depend on key alone and no test
    has to set MLX's global random state. In the tiny Z-Image and Qwen transformers of mflux 0.24.0 those are the
    nn.Linear weights and biases: their norms start as ones, Z-Image's pad tokens as zeros, and nothing else draws.
    Each tensor gets its own split key, in named_modules() order, and the distribution nn.Linear's own init uses
    (uniform in +-sqrt(1 / input_dims)). A bias the model sets to zeros itself (Qwen's norm_out, an
    AdaLayerNormContinuous, until a checkpoint sets it) is a constant and stays zeros.

    Building the module still draws its discarded default init from the global random state, as any unkeyed draw
    does; the global state moves on, but nothing here sets it."""
    linears = [(path, layer) for path, layer in module.named_modules() if isinstance(layer, nn.Linear)]
    keys = iter(mx.random.split(key, 2 * len(linears)))
    redrawn: list[tuple[str, mx.array]] = []
    for path, layer in linears:
        scale = (1.0 / layer.weight.shape[1]) ** 0.5
        for name in ("weight", "bias"):
            tensor_key = next(keys)  # drawn whether used or not, so one layer's bias never shifts another's key
            if name not in layer or (name == "bias" and not mx.any(layer[name]).item()):
                continue
            draw = mx.random.uniform(-scale, scale, layer[name].shape, key=tensor_key)
            redrawn.append((f"{path}.{name}", draw))
    module.update(tree_unflatten(redrawn))


def predict_keywords(generate_image: Callable[..., Any]) -> set[str]:
    """The keyword names generate_image passes at its one self._predict(...) call, read from its source; a ** splat
    counts as a keyword of its own (shown as "**" and the splatted name), since it can carry any. Refuses with a
    TypeError when the call passes anything by position besides the transformer, a * splat included."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(generate_image)))
    calls = [
        node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "self._predict"
    ]
    if len(calls) != 1:
        raise TypeError(f"{generate_image.__qualname__} calls self._predict {len(calls)} times; the fake builds one")
    (call,) = calls
    if len(call.args) != 1 or any(isinstance(arg, ast.Starred) for arg in call.args):
        raise TypeError(
            f"{generate_image.__qualname__} passes self._predict {[ast.unparse(arg) for arg in call.args]} by "
            "position; the fake passes the transformer alone"
        )
    return {f"**{ast.unparse(kw.value)}" if kw.arg is None else kw.arg for kw in call.keywords}


class LoopingFakeZImage(FakeZImage):
    """A FakeZImage that runs mflux's denoising loop for real: the callback context (start, before_loop,
    in_loop, after_loop), self._predict(...) called the way the installed mflux calls it, the scheduler steps. The
    transformer is a tiny real ZImageTransformer with random, never-loaded weights, so the real
    mlx_teacache.apply_teacache can patch this model, gate every step and commit its stats. The prompt encoding is a
    fixed random array (no text encoder).

    ssd_stream is False, as on every model mflux's base Z-Image command loads; mflux after 0.24.0 builds the step with
    compile_predict=not ssd_stream.

    PREDICT_KEYWORDS are the keywords mflux's ZImage.generate_image passes to self._predict on the releases reviewed:
    none on 0.24.0, compile_predict on main after it (e62f996). denoise reads the keyword names and the call shape (one
    call, one positional argument) of the installed generate_image's own self._predict call, not its values,
    and passes those keywords with values it supplies itself (compile_predict = not self.ssd_stream); it refuses with a
    TypeError when that call passes a keyword outside PREDICT_KEYWORDS, so a new keyword fails here and not only in
    the drift pins."""

    _predict = staticmethod(ZImage._predict)
    ssd_stream = False
    CAPTION_DIM = 32
    PREDICT_KEYWORDS: ClassVar[frozenset[str]] = frozenset({"compile_predict"})

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.transformer = ZImageTransformer(
            dim=64,
            n_layers=2,
            n_refiner_layers=1,
            n_heads=2,
            cap_feat_dim=self.CAPTION_DIM,
            axes_dims=[8, 12, 12],
            axes_lens=[64, 32, 32],
        )
        # Before set_dtype: the redraw draws float32, and the cast below is what makes the weights bfloat16.
        redraw_linears(self.transformer, mx.random.key(0))
        self.transformer.set_dtype(mx.bfloat16)  # loaded weights are bfloat16

    def denoise(self, *, config: Config, seed: int, prompt: str) -> None:
        latents = ZImageLatentCreator.create_noise(seed, config.height, config.width)
        text_encodings = mx.random.normal((7, self.CAPTION_DIM), key=mx.random.key(1)).astype(mx.bfloat16)
        # mflux encodes a negative prompt only above guidance 1.0.
        negative_encodings = text_encodings if config.guidance > 1.0 else None
        ctx = self.callbacks.start(seed=seed, prompt=prompt, config=config)
        ctx.before_loop(latents)
        # mflux 0.24.0 calls self._predict(self.transformer); mflux main after it (e62f996, z_image.py:119) calls
        # self._predict(self.transformer, compile_predict=not self.ssd_stream). The installed ZImage.generate_image
        # decides which keywords go, not ZImage._predict's signature or self._predict, which mlx-teacache may have
        # replaced.
        passed = predict_keywords(ZImage.generate_image)
        unknown = sorted(passed - self.PREDICT_KEYWORDS)
        if unknown:
            raise TypeError(
                f"{unknown} would reach self._predict, and LoopingFakeZImage passes only "
                f"{sorted(self.PREDICT_KEYWORDS)}: bring denoise in line with the installed ZImage.generate_image"
            )
        keywords = {}
        if "compile_predict" in passed:
            keywords["compile_predict"] = not self.ssd_stream
        predict = self._predict(self.transformer, **keywords)
        for t in config.time_steps:
            sigma_t = config.scheduler.sigmas[t].reshape((1,))
            noise = predict(
                latents=latents,
                timestep=mx.ones_like(sigma_t) - sigma_t,
                sigmas=config.scheduler.sigmas,
                text_encodings=text_encodings,
                negative_encodings=negative_encodings,
                guidance=config.guidance,
            )
            latents = config.scheduler.step(noise=noise, timestep=t, latents=latents)
            ctx.in_loop(t, latents)
            mx.eval(latents)
        del predict
        ctx.after_loop(latents)


class FakeQwenImage:
    """Stands in for QwenImage. Construction is what QwenImageCommand.load() does, so an empty `instances` means no
    weights were loaded. generate_image builds its GeneratedImage the way the locked mflux's
    QwenImage.generate_image does (a real Config with the passed scheduler, the real ImageUtil.to_image with the same
    keywords, negative_prompt included and no generation_parameters), so a save writes the PNG and JSON sidecar the
    real command writes.
    lora_paths / lora_scales and quantize are the values passed to __init__, as in FakeZImage."""

    PIPELINE: ClassVar[type] = QwenImage
    init_signature = inspect.signature(QwenImage.__init__)  # read at import, before conftest blocks the real __init__
    generate_signature = inspect.signature(QwenImage.generate_image)
    instances: ClassVar[list["FakeQwenImage"]] = []
    fail_on_seed: ClassVar[dict[int, BaseException]] = {}

    def __init__(self, **kwargs: Any) -> None:
        bound = self.init_signature.bind(self, **kwargs)
        bound.apply_defaults()
        self.init_kwargs = kwargs
        self.model_config = bound.arguments["model_config"]
        self.bits = bound.arguments["quantize"]
        self.lora_paths = bound.arguments["lora_paths"]
        self.lora_scales = bound.arguments["lora_scales"]
        self.prompt_cache: dict[str, Any] = {}
        self.callbacks = CallbackRegistry()
        self.tiling_config = None
        self.generate_calls: list[dict[str, Any]] = []
        type(self).instances.append(self)

    def generate_image(self, **kwargs: Any) -> GeneratedImage:
        bound = self.generate_signature.bind(self, **kwargs)
        bound.apply_defaults()
        self.generate_calls.append(kwargs)
        failure = type(self).fail_on_seed.get(kwargs["seed"])
        if failure is not None:
            raise failure
        call = bound.arguments
        # The steps of the locked mflux's QwenImage.generate_image that decide what the image records. Only the
        # pixels (a blank decode) and generation_time (no tqdm timing) are made up.
        config = Config(
            width=call["width"],
            height=call["height"],
            guidance=call["guidance"],
            scheduler=call["scheduler"],
            image_path=call["image_path"],
            image_strength=call["image_strength"],
            model_config=self.model_config,
            num_inference_steps=call["num_inference_steps"],
        )
        self.denoise(config=config, seed=call["seed"], prompt=call["prompt"], negative_prompt=call["negative_prompt"])
        return ImageUtil.to_image(
            decoded_latents=mx.zeros((1, 3, 16, 16)),
            config=config,
            seed=call["seed"],
            prompt=call["prompt"],
            quantization=self.bits,
            lora_paths=self.lora_paths,
            lora_scales=self.lora_scales,
            image_path=config.image_path,
            image_strength=config.image_strength,
            generation_time=0.01,
            negative_prompt=call["negative_prompt"],
            pid_decode=call["pid_decode"],
            pid_degrade_sigma=call["pid_degrade_sigma"],
        )

    def denoise(self, *, config: Config, seed: int, prompt: str, negative_prompt: str | None) -> None:
        """No denoising loop and no callbacks: the image is made up, and FakeTeaCache commits its own record."""


class LoopingFakeQwenImage(FakeQwenImage):
    """A FakeQwenImage that runs the locked mflux's Qwen denoising loop body verbatim (tests/test_fakes.py compares it
    with QwenImage.generate_image's): both CFG branches through self.transformer, the guided noise, the scheduler step,
    the callback context and the interruption path. The transformer is a tiny real QwenTransformer with random,
    never-loaded weights. The prompt encodings are fixed random arrays shaped as mflux's encoder returns them (no text
    encoder), the negative one different from the prompt.

    transformer_ref is a weak reference to the last instance's transformer; decode_hook, when set, is called with the
    model after the after-loop callbacks, where mflux decodes, so a test can check what is still alive there."""

    JOINT_ATTENTION_DIM = 32
    transformer_ref: ClassVar["weakref.ref[QwenTransformer] | None"] = None
    decode_hook: ClassVar[Callable[[FakeQwenImage], None] | None] = None

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # head dim 128 is what the rotary embedding's axes (16 + 56 + 56) require.
        self.transformer: QwenTransformer | None = QwenTransformer(
            num_layers=2, attention_head_dim=128, num_attention_heads=1, joint_attention_dim=self.JOINT_ATTENTION_DIM
        )
        # Before set_dtype: the redraw draws float32, and the cast below is what makes the weights bfloat16.
        redraw_linears(self.transformer, mx.random.key(0))
        self.transformer.set_dtype(mx.bfloat16)  # loaded weights are bfloat16
        type(self).transformer_ref = weakref.ref(self.transformer)

    def denoise(self, *, config: Config, seed: int, prompt: str, negative_prompt: str | None) -> None:
        latents = QwenLatentCreator.create_noise(seed, config.height, config.width)
        prompt_embeds = mx.random.normal((1, 7, self.JOINT_ATTENTION_DIM), key=mx.random.key(1))
        prompt_mask = mx.ones((1, 7), dtype=mx.int32)
        negative_prompt_embeds = mx.random.normal((1, 3, self.JOINT_ATTENTION_DIM), key=mx.random.key(2))
        negative_prompt_mask = mx.ones((1, 3), dtype=mx.int32)
        ctx = self.callbacks.start(seed=seed, prompt=prompt, config=config)
        ctx.before_loop(latents)

        for t in config.time_steps:
            try:
                latents = config.scheduler.scale_model_input(latents, t)
                noise = self.transformer(
                    t=t,
                    config=config,
                    hidden_states=latents,
                    encoder_hidden_states=prompt_embeds,
                    encoder_hidden_states_mask=prompt_mask,
                )
                noise_negative = self.transformer(
                    t=t,
                    config=config,
                    hidden_states=latents,
                    encoder_hidden_states=negative_prompt_embeds,
                    encoder_hidden_states_mask=negative_prompt_mask,
                )
                guided_noise = QwenImage.compute_guided_noise(noise, noise_negative, config.guidance)
                latents = config.scheduler.step(noise=guided_noise, timestep=t, latents=latents)
                ctx.in_loop(t, latents)
                mx.eval(latents)
            except KeyboardInterrupt:  # noqa: PERF203
                ctx.interruption(t, latents)
                raise StopImageGenerationException(
                    f"Stopping image generation at step {t + 1}/{config.num_inference_steps}"
                )

        ctx.after_loop(latents)
        hook = type(self).decode_hook
        if hook is not None:
            hook(self)


class LifecycleMarker:
    """Registered by FakeTeaCache where the real library registers its lifecycle callback."""

    def call_before_loop(self, **kwargs: Any) -> None:
        pass

    def call_after_loop(self, **kwargs: Any) -> None:
        pass


def commit_generation(
    handle: TeaCacheHandle,
    *,
    active_steps: int,
    skipped_steps: frozenset[int],
    numerical_miss_step: int | None = None,
) -> None:
    """Records and commits one generation the way mlx-teacache 0.18.1's gate decides it: the first and the last active
    step are always "forced" (apply_teacache's defaults skip_first_n_steps = skip_last_n_steps = 1, which run() keeps;
    _kernel/gate.py), so a skipped_steps entry there is ignored; then the one numerical miss, the skipped steps,
    "computed" for the rest."""
    for step in range(active_steps):
        if step == 0 or step == active_steps - 1:
            decision = "forced"
        elif step == numerical_miss_step:
            decision = "numerical-miss"
        elif step in skipped_steps:
            decision = "skipped"
        else:
            decision = "computed"
        handle.stats.record(
            StepDecision(step_idx=step, timestep=float(step), rel_l1=None, accumulated_distance=0.0, decision=decision)
        )
    handle.stats.finalize_last_generation(num_inference_steps=active_steps, cfg_was_active=False)


class FakeTeaCache:
    """Stands in for mlx_teacache.apply_teacache. Builds a real TeaCacheHandle around a real
    TeaCacheStats and, like the library's generate_image wrapper, commits one generation only when
    generate_image returns normally. Like the library's lifecycle it records ACTIVE steps (an
    image-to-image run starts at mflux's own init_time_step), with the decisions commit_generation
    describes, and it resolves the default threshold and the variant id from the real
    mlx_teacache.match_variant. Its handle records the library's current decision-rule revision and the installed
    mflux, as a real one does, unless a test sets decision_rule_revision or mflux_version (None: no package
    metadata)."""

    real_signature = inspect.signature(mlx_teacache.apply_teacache)

    def __init__(
        self,
        *,
        skipped_steps: frozenset[int] = frozenset({1, 2, 3}),
        numerical_miss_step: int | None = None,
        uncommitted_seeds: frozenset[int] = frozenset(),
        warning: Warning | None = None,
        error: Exception | None = None,
        decision_rule_revision: int | None = None,
        mflux_version: str | None = importlib.metadata.version("mflux"),
    ) -> None:
        self.skipped_steps = skipped_steps
        self.numerical_miss_step = numerical_miss_step
        self.uncommitted_seeds = uncommitted_seeds
        self.warning = warning
        self.error = error
        self.decision_rule_revision = decision_rule_revision
        self.mflux_version = mflux_version
        self.calls: list[dict[str, Any]] = []

    def __call__(self, flux: Any, **kwargs: Any) -> TeaCacheHandle:
        self.real_signature.bind(flux, **kwargs)
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        if self.warning is not None:
            warnings.warn(self.warning, stacklevel=2)
        variant = mlx_teacache.match_variant(flux.model_config, type(flux).PIPELINE)
        assert variant is not None and variant.default_thresh is not None, "the plugin applied an unsupported model"
        requested = kwargs.get("rel_l1_thresh")
        handle = fake_handle(
            rel_l1_thresh=variant.default_thresh if requested is None else requested,
            variant_id=variant.variant_id,
            decision_rule_revision=self.decision_rule_revision,
            mflux_version=self.mflux_version,
        )
        flux.callbacks.register(LifecycleMarker())
        original = flux.generate_image

        def generate_image(**generate_kwargs: Any) -> GeneratedImage:
            image = original(**generate_kwargs)
            if generate_kwargs["seed"] not in self.uncommitted_seeds:
                steps = generate_kwargs["num_inference_steps"]
                active = (
                    steps
                    - Config(
                        model_config=flux.model_config,
                        num_inference_steps=steps,
                        image_path=generate_kwargs.get("image_path"),
                        image_strength=generate_kwargs.get("image_strength"),
                    ).init_time_step
                )
                commit_generation(
                    handle,
                    active_steps=active,
                    skipped_steps=self.skipped_steps,
                    numerical_miss_step=self.numerical_miss_step,
                )
            return image

        flux.generate_image = generate_image
        return handle
