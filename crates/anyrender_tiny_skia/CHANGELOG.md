# Changelog

All notable changes to this crate are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-08

### Changed

- Filters are applied with [filtra](https://crates.io/crates/filtra) instead of the crate's own filter kernels, and filter layers are sized like resvg's: origin floored, size rounded up ([#276](https://github.com/DioxusLabs/anyrender/pull/276)).
- Updated to AnyRender 0.16 (breaking) ([#280](https://github.com/DioxusLabs/anyrender/pull/280)).
- Upgraded `skrifa` to 0.50 ([#265](https://github.com/DioxusLabs/anyrender/pull/265)).

## [0.1.1] - 2026-11-24

### Fixed

- `ConvolveMatrix` convolves over the primitive subregion instead of the filter region, so `edgeMode` applies at the subregion's edges ([#258](https://github.com/DioxusLabs/anyrender/pull/258)).
- With `preserve_alpha`, `ConvolveMatrix` no longer applies the source alpha to `bias` twice ([#259](https://github.com/DioxusLabs/anyrender/pull/259)).
- Fixed the broken `tiny_skia` link on the crate docs front page ([#211](https://github.com/DioxusLabs/anyrender/pull/211)).

## [0.1.0] - 2026-11-16

### Added

- Initial release of the tiny-skia backend, with image rendering and optional pixels/softbuffer window renderers ([#179](https://github.com/DioxusLabs/anyrender/pull/179)).
- Pattern paints, masks and SVG filter effects with required regions and recorded-scene image content ([#176](https://github.com/DioxusLabs/anyrender/pull/176), [#188](https://github.com/DioxusLabs/anyrender/pull/188), [#191](https://github.com/DioxusLabs/anyrender/pull/191), [#194](https://github.com/DioxusLabs/anyrender/pull/194), [#196](https://github.com/DioxusLabs/anyrender/pull/196)).
- Explicit antialiasing control on fills, strokes and glyphs ([#198](https://github.com/DioxusLabs/anyrender/pull/198)).

### Fixed

- Clip filter regions precisely, run convolution on the filter region, and allocate filter layers using their region rather than canvas bounds ([#193](https://github.com/DioxusLabs/anyrender/pull/193), [#195](https://github.com/DioxusLabs/anyrender/pull/195), [#197](https://github.com/DioxusLabs/anyrender/pull/197)).
- Run filters in scale-only space under rotation/skew and retain a 2px margin on masked clip layers ([#199](https://github.com/DioxusLabs/anyrender/pull/199), [#201](https://github.com/DioxusLabs/anyrender/pull/201), [#205](https://github.com/DioxusLabs/anyrender/pull/205)).
