# Changelog

All notable changes to this crate are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.14.0] - 2026-12-08

### Added

- `GlyphPixelSnap::None` turns off Skia's baseline snapping, as well as hinting, for a run ([#280](https://github.com/DioxusLabs/anyrender/pull/280)).
- `SkiaScenePainter::with_base_color` sets the color `reset` clears to ([#279](https://github.com/DioxusLabs/anyrender/pull/279)).

### Changed

- Updated to AnyRender 0.16 (breaking) ([#280](https://github.com/DioxusLabs/anyrender/pull/280)).
- Upgraded `skrifa` to 0.50 ([#265](https://github.com/DioxusLabs/anyrender/pull/265)).

### Fixed

- `PaintScene::reset` clears to the renderer's base color (transparent for `SkiaImageRenderer`, `base_color` for `SkiaWindowRenderer`) instead of always white ([#273](https://github.com/DioxusLabs/anyrender/pull/273)).
- The `ImageBrush` sampler alpha now multiplies the opacity of filled, stroked and glyph draws ([#268](https://github.com/DioxusLabs/anyrender/pull/268)).
- Dash patterns with an odd number of entries are repeated once, as in SVG, instead of drawing a solid line ([#270](https://github.com/DioxusLabs/anyrender/pull/270)).
- Two-point radial gradients with identical circles and pad extend have a hard edge: the first stop inside the radius and the last outside ([#272](https://github.com/DioxusLabs/anyrender/pull/272)).
- Strokes of width zero or less, including stroked glyphs, draw nothing instead of a hairline ([#271](https://github.com/DioxusLabs/anyrender/pull/271)).
- `push_layer` with a `Filter` without nodes no longer panics and draws the layer unfiltered ([#269](https://github.com/DioxusLabs/anyrender/pull/269)).
- Image brushes drawn from the same image data no longer share the first draw's transform, extend mode and quality ([#281](https://github.com/DioxusLabs/anyrender/pull/281)).

## [0.13.1] - 2026-11-24

### Fixed

- Apply `glyph_transform` around each glyph's origin instead of to the whole positioned run, as documented in AnyRender 0.15.1. It previously also moved glyph origins: a 2x scale moved a glyph at x=50 to x=100. Degenerate transforms now draw nothing ([#215](https://github.com/DioxusLabs/anyrender/pull/215)).
- `ConvolveMatrix` kernels are no longer flipped 180° ([#255](https://github.com/DioxusLabs/anyrender/pull/255)), `bias` is scaled to Skia's 0–255 channel units ([#254](https://github.com/DioxusLabs/anyrender/pull/254)), and `edgeMode=wrap` tiles within the primitive subregion ([#256](https://github.com/DioxusLabs/anyrender/pull/256)).

## [0.13.0] - 2026-11-16

### Added

- `Paint::Pattern` support. Each pattern tile is recorded once as an `SkPicture` and painted with a repeating picture shader.
- `push_mask_layer` support, including luminance masks.
- Support for `Filter::region`.
- Fallible backend constructors and `SkiaBackendPreference`; Windows prefers D3D12 with OpenGL fallback (breaking) ([#126](https://github.com/DioxusLabs/anyrender/pull/126), [#127](https://github.com/DioxusLabs/anyrender/pull/127)).

### Changed

- Updated to AnyRender 0.15, including CSS box shadows, explicit antialiasing, required filter regions and recorded-scene filter images (breaking) ([#117](https://github.com/DioxusLabs/anyrender/pull/117), [#196](https://github.com/DioxusLabs/anyrender/pull/196), [#198](https://github.com/DioxusLabs/anyrender/pull/198), [#176](https://github.com/DioxusLabs/anyrender/pull/176)).
- Upgraded `skia-safe` to 0.157 ([#124](https://github.com/DioxusLabs/anyrender/pull/124), [#183](https://github.com/DioxusLabs/anyrender/pull/183)).
- Upgraded `oaty` to 0.3.
- Implemented expanded SVG filter parameters, colour spaces, tiling and lighter compositing ([#168](https://github.com/DioxusLabs/anyrender/pull/168), [#169](https://github.com/DioxusLabs/anyrender/pull/169), [#170](https://github.com/DioxusLabs/anyrender/pull/170), [#171](https://github.com/DioxusLabs/anyrender/pull/171), [#172](https://github.com/DioxusLabs/anyrender/pull/172), [#174](https://github.com/DioxusLabs/anyrender/pull/174), [#186](https://github.com/DioxusLabs/anyrender/pull/186), [#187](https://github.com/DioxusLabs/anyrender/pull/187)).
- Use zero-copy font and image data; open Apple TTC faces through CoreText without copying ([#125](https://github.com/DioxusLabs/anyrender/pull/125), [#185](https://github.com/DioxusLabs/anyrender/pull/185)).
- Use platform text contrast/gamma, CoreText smoothing for emboldened glyphs, and sRGB Metal layers ([#134](https://github.com/DioxusLabs/anyrender/pull/134), [#135](https://github.com/DioxusLabs/anyrender/pull/135), [#138](https://github.com/DioxusLabs/anyrender/pull/138)).

### Fixed

- Gradients respect `interpolation_alpha_space`. They were always interpolated premultiplied.
- Map variable-font coordinates through `avar` and multiply glyph brush alpha rather than replacing it ([#128](https://github.com/DioxusLabs/anyrender/pull/128), [#131](https://github.com/DioxusLabs/anyrender/pull/131)).
- Keep only alpha for `SourceAlpha` filter inputs and clamp negative diffuse constants to zero ([#203](https://github.com/DioxusLabs/anyrender/pull/203), [#204](https://github.com/DioxusLabs/anyrender/pull/204)).

## [0.12.0] - 2026-10-03

### Changed

- Updated to AnyRender 0.14 and explicit clip fill rules (#105).
- Upgraded `skia-safe` to 0.153.3 (#101).
- Removed the unused `textlayout` feature except on Windows, where it is required for prebuilt binaries (#102).
- Use Metal-only Skia GPU features on macOS and iOS, avoiding unnecessary OpenGL/Vulkan builds (#106).

### Fixed

- Enabled subpixel font positioning (#97).

## [0.11.0] - 2026-08-16

### Changed

- Upgraded `skia-safe` to 0.99 (#82).

### Fixed

- Rounded rect corner radii mapping (#76).
- Box shadow blurs now respect the current transformation matrix (#75).
- The image `Blob` is now held alongside the cached image shader, preventing use-after-free of image data (#77).

## [0.10.0] - 2026-07-23

### Added

- Configurable composite alpha modes, transparency and base color via `SkiaRendererOptions` (#71).
- Implemented additional filter effects: Composite, Blend, Morphology, ConvolveMatrix, Turbulence, DisplacementMap, DiffuseLighting and SpecularLighting ([`c8f476b`](https://github.com/dioxuslabs/anyrender/commit/c8f476b)).

## [0.9.0] - 2026-06-04

### Added

- Support for filter effects (#64).
- Public constructors for `SkiaScenePainter` and `SkiaSceneCache` ([`44566e2`](https://github.com/dioxuslabs/anyrender/commit/44566e2)).

### Changed

- Upgraded `oaty` to 0.2 ([`fd67bcf`](https://github.com/dioxuslabs/anyrender/commit/fd67bcf)) and `hashbrown` to 0.17 ([`e52b858`](https://github.com/dioxuslabs/anyrender/commit/e52b858)).

## [0.8.1] - 2026-05-30

### Fixed

- Require a `skia-safe` version that builds documentation correctly ([`3c20f6b`](https://github.com/dioxuslabs/anyrender/commit/3c20f6b)).

## [0.8.0] - 2026-05-15

### Changed

- Upgraded `skia-safe` to 0.97.0 ([`d57a6cd`](https://github.com/dioxuslabs/anyrender/commit/d57a6cd)).

## [0.7.0] - 2026-05-15

### Changed

- Upgraded to WGPU v29, Vello 0.9 and Sparse Strips 0.0.8 (#62).

## [0.6.0] - 2026-05-10

### Added

- Render `Context` and resource (e.g. wgpu `Texture`) registration (#58).

### Changed

- Made `WindowRenderer::resume` async (with a callback) for wasm-friendly wgpu initialization (#59).

## [0.5.0] - 2026-03-25

### Added

- Support for dash intervals (#51).

### Changed

- Upgraded `skia-safe` to v0.93 (#54).

### Fixed

- Size `render_to_vec` buffers before wrapping pixels (#49).
- Convert `DynamicColor` to sRGB before creating `SkColor4f` (#48).

## [0.4.0] - 2026-01-15

### Changed

- Upgraded to kurbo 0.13, peniko 0.6, wgpu 27, vello 0.7 and vello_cpu/hybrid 0.0.6 (#37).

## [0.3.1] - 2025-12-29

### Fixed

- Fixed the crate on iOS ([`671142c`](https://github.com/dioxuslabs/anyrender/commit/671142c)).

## [0.3.0] - 2025-12-27

### Changed

- Upgraded `skia-safe` from v0.90.0 to v0.91.0 ([`0cdcedf`](https://github.com/dioxuslabs/anyrender/commit/0cdcedf)).

## [0.2.0] - 2025-11-03

### Changed

- Upgraded `skia-safe` to 0.90.0 ([`19696cb`](https://github.com/dioxuslabs/anyrender/commit/19696cb)).

## [0.1.4] - 2025-10-30

### Added

- `push_clip_layer` support (#30).

## [0.1.3] - 2025-10-29

### Added

- Skia raster (software) rendering support (#26).

## [0.1.2] - 2025-10-28

### Added

- Skia cache limits (#24).

### Changed

- Improved the Vulkan backend (#25).

## [0.1.1] - 2025-10-27

### Changed

- Further performance improvements (#23).

## [0.1.0] - 2025-10-27

### Changed

- First stable release, following the `0.1.0-beta` series ([`757c78f`](https://github.com/dioxuslabs/anyrender/commit/757c78f)).

## [0.1.0-beta.4] - 2025-10-27

### Fixed

- Push clip before layer ([`7d8ecb0`](https://github.com/dioxuslabs/anyrender/commit/7d8ecb0)).

## [0.1.0-beta.3] - 2025-10-27

### Added

- Font caching (#22).

### Changed

- Scene improvements (#21).

## [0.1.0-beta.2] - 2025-10-26

### Changed

- Use a mask filter for box shadow blur (#19).
- Use linear image sampling ([`613eeda`](https://github.com/dioxuslabs/anyrender/commit/613eeda)).
- Removed redundant save/restore calls ([`3273d3b`](https://github.com/dioxuslabs/anyrender/commit/3273d3b)).

### Fixed

- Fixed TTC font loading on macOS (#20).

## [0.1.0-beta.1] - 2025-10-25

### Added

- Initial Skia backend for anyrender (#17).
