# Changelog

All notable changes to this crate are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.17.0] - 2026-12-08

### Changed

- Updated to AnyRender 0.16 (breaking). Only `GlyphPixelSnap::Hinted` hints glyphs ([#280](https://github.com/DioxusLabs/anyrender/pull/280)).
- Upgraded `vello` to 0.12.1 ([#264](https://github.com/DioxusLabs/anyrender/pull/264)).

## [0.16.1] - 2026-11-24

### Fixed

- `glyph_transform` is now applied in y-down, glyph-local space for outline glyphs, as documented in AnyRender 0.15.1. It was applied in y-up space, which mirrored shears and vertical offsets ([#216](https://github.com/DioxusLabs/anyrender/pull/216)).

### Known issues

- For COLR glyphs, the translation part of `glyph_transform` is still applied in font units. For bitmap glyphs, the whole transform still acts in bitmap pixel space around the image origin. Outline glyphs are not affected. A fix is planned in Vello.

## [0.16.0] - 2026-11-16

### Added

- `Paint::Pattern` support. Each pattern tile is converted once per frame into a `vello::Scene`, which is appended at each repeat.
- `push_mask_layer` support, using Vello's native luminance mask layers for luminance masks.

### Changed

- Updated to AnyRender 0.15, CSS box shadows and explicit antialiasing parameters (breaking) ([#117](https://github.com/DioxusLabs/anyrender/pull/117), [#198](https://github.com/DioxusLabs/anyrender/pull/198)).
- Upgraded `vello` to 0.12 ([#151](https://github.com/DioxusLabs/anyrender/pull/151)).
- Upgraded `pollster` to 1.0.

## [0.15.0] - 2026-10-03

### Added

- Configurable `desired_maximum_frame_latency` on `VelloRendererOptions`, defaulting to 1 (#93).
- External texture/widget rendering in `VelloImageRenderer` (#108).

### Changed

- Updated to AnyRender 0.14 and explicit clip fill rules (#105).
- Upgraded `vello` to 0.11 and `wgpu` to 30 (#109).

### Fixed

- Reset the scene when surface acquisition or presentation fails, preventing skipped-frame commands from leaking into subsequent frames (#107).

## [0.14.0] - 2026-08-16

### Added

- `pipeline_cache` on `VelloRendererOptions`, and `VelloImageRenderer::with_pipeline_cache`, so a `wgpu::PipelineCache` can reach Vello (#73).

### Changed

- Upgraded `vello` to 0.10 (#80).
- `VelloRendererOptions`' builder methods are no longer `const`, because the options now hold a type with a destructor (#73).

## [0.13.0] - 2026-07-23

### Added

- Configurable composite alpha mode and base color via `VelloRendererOptions`, with builder-pattern methods (#71).

### Changed

- Marked `VelloRendererOptions` as `#[non_exhaustive]` (#71).

## [0.12.0] - 2026-06-23

### Changed

- Bumped `vello` and related backend dependencies ([`e465127`](https://github.com/dioxuslabs/anyrender/commit/e465127)).

## [0.11.0] - 2026-06-04

### Added

- Support for filter effects (#64).

## [0.10.1] - 2026-05-15

### Fixed

- Don't automatically apply a shift to emboldened glyphs ([`0da6d5d`](https://github.com/dioxuslabs/anyrender/commit/0da6d5d)).

## [0.10.0] - 2026-05-15

### Changed

- Upgraded to WGPU v29, Vello 0.9 and Sparse Strips 0.0.8 (#62).

## [0.9.0] - 2026-05-10

### Added

- Render `Context` and resource (e.g. wgpu `Texture`) registration (#58).
- wasm support ([`1f400d9`](https://github.com/dioxuslabs/anyrender/commit/1f400d9)).

### Changed

- Made `WindowRenderer::resume` async (with a callback) for wasm-friendly wgpu initialization (#59).

## [0.8.0] - 2026-03-25

### Fixed

- Handle transient WGPU `SurfaceError`s without panicking (#46).

## [0.7.1] - 2026-02-02

### Fixed

- Fixed a `Timeout` crash when getting the surface texture (via `wgpu_context`) (#38).

## [0.7.0] - 2026-01-15

### Changed

- Upgraded to kurbo 0.13, peniko 0.6, wgpu 27, vello 0.7 and vello_cpu/hybrid 0.0.6 (#37).

## [0.6.2] - 2025-12-27

### Fixed

- Buffer size fix ([`d747934`](https://github.com/dioxuslabs/anyrender/commit/d747934)).

## [0.6.1] - 2025-10-30

### Added

- `push_clip_layer` support (#30).

## [0.6.0] - 2025-10-06

### Added

- Owned version of `Paint`; the `Scene` API now consistently uses `PaintRef` ([`d7e08b8`](https://github.com/dioxuslabs/anyrender/commit/d7e08b8)).
- Re-export `DeviceHandle` ([`eb74b2b`](https://github.com/dioxuslabs/anyrender/commit/eb74b2b)).

### Changed

- CPU renderers are now generic (#1).
- Simplified the `VelloScenePainter` API ([`328a56b`](https://github.com/dioxuslabs/anyrender/commit/328a56b)).

---

Versions prior to 0.6.0 predate this repository (the crate was previously
developed in the dioxus-native repository) and are not documented here.
