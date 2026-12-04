# mflux-plugins

[mflux](https://github.com/mflux-community/mflux) is the [MLX](https://github.com/ml-explore/mlx) port of FLUX and other image models for Apple Silicon. By default it runs the model in full at every step and shows the image only at the end. These optional add-ons change that, and they do not belong in mflux itself. Each is its own package, installs next to mflux and leaves mflux's own commands unchanged.

You need this if you use mflux and want an image to finish sooner, or want to see it while it is being made.

- `mflux-teacache` runs Z-Image or Qwen-Image-2512 with TeaCache, which skips transformer steps whose input barely changed, so an image can finish sooner. On the settings it was tuned for, the image stays close to the plain one. mlx-teacache [measured the speed-up](https://github.com/IonDen/mlx-teacache/blob/main/docs/benchmarks.md) for Z-Image on mflux 0.18.0; Qwen-Image-2512's speed is not measured yet.
- `mflux-taef` writes a live preview image while Z-Image or Z-Image Turbo generates, so you can stop a run whose composition is wrong.

```bash
uv tool install mflux --with-executables-from mflux-teacache
```

For previews, put `mflux-taef` in place of `mflux-teacache`. Both packages are on PyPI.

## Plugins

Each folder here is its own Python package, with its own tests, version and releases. A plugin puts its code under mflux's `mflux.extras` namespace and adds its own commands.

| Plugin | PyPI package | Module | Commands | Built on | Maintainer | Status |
|---|---|---|---|---|---|---|
| [`teacache/`](teacache/) | `mflux-teacache` | `mflux.extras.teacache` | `mflux-generate-z-image-teacache`, `mflux-generate-qwen-teacache`, more models to follow | [mlx-teacache](https://github.com/IonDen/mlx-teacache) | [@IonDen](https://github.com/IonDen) | 0.3.1 on PyPI |
| [`taef/`](taef/) | `mflux-taef` | `mflux.extras.taef` | `mflux-generate-z-image-turbo-taef`, `mflux-generate-z-image-taef` | [mlx-taef](https://github.com/IonDen/mlx-taef) | [@IonDen](https://github.com/IonDen) | 0.1.0 on PyPI |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how a plugin folder is laid out, pull requests and releases. To propose a plugin or report a problem, open an issue in this repository. To write a plugin, start from [`template/`](template/) and read the guide, [docs/writing-a-plugin.md](docs/writing-a-plugin.md).

## License

Apache-2.0; see [LICENSE](LICENSE). Each plugin folder carries its own copy. A plugin that includes code copied from mflux also has a `NOTICE` file with mflux's MIT license text.
