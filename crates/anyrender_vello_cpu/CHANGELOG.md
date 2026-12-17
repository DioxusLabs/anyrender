# Changelog

All notable changes to this crate are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Changed

- Glyphs are drawn with `anyrender_glyph` in place of Vello's `text` feature and `glifo`, which `vello_cpu` is now built without.
- Rasterized glyphs are cached by default, one image per glyph, within a 16 MiB budget. `set_glyph_caching(false)` turns the cache off for debugging.

## [0.20.0] - 2026-12-08

### Added

- `GlyphPixelSnap::None` turns off vertical baseline snapping, hinting and glyph caching for a run, so its baseline follows fractional transforms ([#280](https://github.com/DioxusLabs/anyrender/pull/280)).

### Changed

- Off Apple platforms, text baselines are rounded to the nearest whole device pixel when the transform has no rotation or skew, as Skia does. They were not snapped vertically before ([#227](https://github.com/DioxusLabs/anyrender/pull/227)).
- Updated to AnyRender 0.16 (breaking) ([#280](https://github.com/DioxusLabs/anyrender/pull/280)).
- Upgraded `vello_cpu` and `vello_common` to 0.5 and `glifo` to 0.6 ([#264](https://github.com/DioxusLabs/anyrender/pull/264)).
- `VelloCpuImageRenderer::resize` resizes the existing render context with `reset_with` instead of creating a new one ([#274](https://github.com/DioxusLabs/anyrender/pull/274)).

## [0.19.0] - 2026-11-16

### Added

- `Paint::Pattern` support. Each pattern tile is rasterized once, cached, and painted as a repeating image.
- `push_mask_layer` support. Luminance masks are rendered as alpha masks for now.
- Filter layers are clipped to `Filter::region`.
- Opt-in support for Vello's (experimental) glyph atlas cache, enabled at runtime via
  `VelloCpuScenePainter::set_glyph_caching` / `VelloCpuImageRenderer::set_glyph_caching`.

### Changed

- Updated to AnyRender 0.15, CSS box shadows, explicit antialiasing and required filter regions (breaking) ([#117](https://github.com/DioxusLabs/anyrender/pull/117), [#196](https://github.com/DioxusLabs/anyrender/pull/196), [#198](https://github.com/DioxusLabs/anyrender/pull/198)).
- Upgraded `vello_cpu`/`vello_common` to 0.4 and `glifo` to 0.5 with PNG glyph support ([#145](https://github.com/DioxusLabs/anyrender/pull/145), [#151](https://github.com/DioxusLabs/anyrender/pull/151)).
- Use rectangle fast paths and isolated non-rectangular clips ([#114](https://github.com/DioxusLabs/anyrender/pull/114), [#115](https://github.com/DioxusLabs/anyrender/pull/115)).

### Fixed

- Match platform glyph-origin snapping on Apple and other platforms ([#137](https://github.com/DioxusLabs/anyrender/pull/137), [#141](https://github.com/DioxusLabs/anyrender/pull/141), [#144](https://github.com/DioxusLabs/anyrender/pull/144)).
- `VelloCpuScenePainter::finish` no longer panics with the `multithreading` feature (it now flushes before rendering).
- On Apple, emboldened glyphs drawn under a scaling transform are lifted by the full embolden
  amount again, matching glifo's emboldening, which scales with the transform.
- `push_mask_layer` pushes one `DestIn` layer, bounded by the enclosing layer, with the mask
  content clipped inside it, instead of an unbounded layer plus a second mask layer. This makes
  masks and multi-shape SVG clip paths about a third faster.
- Do not forward unsupported ColorMatrix/Blend filters to Vello CPU ([#159](https://github.com/DioxusLabs/anyrender/pull/159)).

## [0.18.0] - 2026-10-03

### Changed

- Updated to AnyRender 0.14 and explicit clip fill rules (#105).
- Upgraded `vello_cpu` and `vello_common` to 0.3 and `glifo` to 0.4 (#109).

### Fixed

- Reset the paint transform before drawing box shadows, preventing transforms from previous image or gradient paints from affecting shadows (#111).

## [0.17.0] - 2026-08-24

### Added

- Built-in bounded image cache: converted images are registered in the `vello_cpu`
  image registry once and reused across frames, with age- and byte-budget-based
  eviction plus automatic eviction when the source image data is dropped.
- `ImageCacheConfig` for tuning the eviction policy, and
  `clear_image_cache()` on `VelloCpuScenePainter`/`VelloCpuImageRenderer` for
  explicit cleanup.
- SIMD-accelerated image alpha premultiplication (vendored from
  [vello#1834](https://github.com/linebender/vello/pull/1834)).

### Changed

- `VelloCpuScenePainter` now has private fields; construct it with
  `VelloCpuScenePainter::new` (breaking).

### Removed

- The `experimental_image_cache` feature. The new cache replaces it and is
  always enabled (breaking).

## [0.16.0] - 2026-08-16

### Changed

- Upgraded `vello_cpu` to 0.1 (#80).

## [0.15.0] - 2026-07-23

### Added

- Renderer configuration options, including composite alpha mode support (#71).

## [0.14.0] - 2026-06-04

### Added

- Support for filter effects (#64).

## [0.13.0] - 2026-05-31

### Changed

- Version bump ([`efdb47d`](https://github.com/dioxuslabs/anyrender/commit/efdb47d)).

## [0.12.1] - 2026-05-15

### Fixed

- Don't automatically apply a shift to emboldened glyphs ([`0da6d5d`](https://github.com/dioxuslabs/anyrender/commit/0da6d5d)).

## [0.12.0] - 2026-05-15

### Changed

- Upgraded to WGPU v29, Vello 0.9 and Sparse Strips 0.0.8 (#62).

## [0.11.0] - 2026-05-10

### Added

- Render `Context` and resource (e.g. wgpu `Texture`) registration (#58).

## [0.10.0] - 2026-03-25

### Added

- `experimental_image_cache` feature ([`52effbe`](https://github.com/dioxuslabs/anyrender/commit/52effbe)).

## [0.9.0] - 2026-01-15

### Changed

- Upgraded to kurbo 0.13, peniko 0.6, wgpu 27, vello 0.7 and vello_cpu/hybrid 0.0.6 (#37).

### Fixed

- Buffer size fix ([`d747934`](https://github.com/dioxuslabs/anyrender/commit/d747934)).

## [0.8.1] - 2025-10-30

### Added

- `push_clip_layer` support (#30).

## [0.8.0] - 2025-10-17

### Changed

- Version bump ([`53910a5`](https://github.com/dioxuslabs/anyrender/commit/53910a5)).

## [0.7.0] - 2025-10-06

### Added

- Owned version of `Paint`; the `Scene` API now consistently uses `PaintRef` ([`d7e08b8`](https://github.com/dioxuslabs/anyrender/commit/d7e08b8)).
- Debug timings for the `ImageRenderer` ([`97949e9`](https://github.com/dioxuslabs/anyrender/commit/97949e9)).

### Changed

- CPU renderers are now generic (#1).

---

Versions prior to 0.7.0 predate this repository (the crate was previously
developed in the dioxus-native repository) and are not documented here.
