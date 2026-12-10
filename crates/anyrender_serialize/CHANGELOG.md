# Changelog

All notable changes to this crate are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.10.0] - 2026-12-08

### Changed

- Glyph runs store their `GlyphPixelSnap` in place of `hint`, in archive format version 4. Archives from older versions still load, with `hint` read as `Hinted` or `Baseline` ([#280](https://github.com/DioxusLabs/anyrender/pull/280)).
- Updated to AnyRender 0.16 (breaking) ([#280](https://github.com/DioxusLabs/anyrender/pull/280)).
- Upgraded `read-fonts` to 0.47 and `skera` to 0.10 ([#265](https://github.com/DioxusLabs/anyrender/pull/265)).

## [0.9.0] - 2026-11-16

### Added

- Serialization of mask layers.
- Serialization of pattern paints ([#191](https://github.com/DioxusLabs/anyrender/pull/191)).

### Changed

- Updated recorded drawing commands for AnyRender 0.15, including CSS box shadows and explicit antialiasing (breaking) ([#117](https://github.com/DioxusLabs/anyrender/pull/117), [#198](https://github.com/DioxusLabs/anyrender/pull/198)).
- Filter image content is now serialized as a recorded scene (breaking) ([#176](https://github.com/DioxusLabs/anyrender/pull/176)).
- Upgraded `zip` to 9.6 and `sha2` to 0.11.

## [0.8.0] - 2026-10-03

### Changed

- Updated to AnyRender 0.14, including clip fill-rule serialization. Archives without explicit clip fill rules remain readable using the nonzero default (#105).

## [0.7.0] - 2026-08-16

### Changed

- Upgraded `skera` to 0.4 and `read-fonts` to 0.41, deduplicating the font stack (#80).

## [0.6.0] - 2026-07-23

### Changed

- Version bump for the AnyRender 0.12 release (#71).

## [0.5.0] - 2026-06-04

### Added

- Support for filter effects (#64).

## [0.4.0] - 2026-05-24

### Changed

- Bumped fontations dependencies ([`2dc40e1`](https://github.com/dioxuslabs/anyrender/commit/2dc40e1)).

## [0.3.0] - 2026-05-15

### Changed

- Upgraded to WGPU v29, Vello 0.9 and Sparse Strips 0.0.8 (#62).

## [0.2.0] - 2026-05-10

### Added

- Render `Context` and resource (e.g. wgpu `Texture`) registration (#58).

## [0.1.1] - 2026-04-21

### Changed

- Improved font serialization (#41).
- Use runtime config for serialization (#42).
- Use `skera` from crates.io ([`e78e467`](https://github.com/dioxuslabs/anyrender/commit/e78e467)).

### Fixed

- Pinned `skera` to avoid build breakage caused by a fontations update ([`2f12eb0`](https://github.com/dioxuslabs/anyrender/commit/2f12eb0)).

## [0.1.0] - 2026-02-07

### Added

- Initial release: serialization of recorded scenes to a portable zip format (#40).
