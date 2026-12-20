mod image_renderer;
mod scene;
mod window_renderer;

// Backends
mod cache;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod ct_collection;
#[cfg(windows)]
mod d3d;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod metal;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
mod opengl;
#[cfg(feature = "vulkan")]
mod vulkan;

pub use image_renderer::SkiaImageRenderer;
pub use scene::{SkiaSceneCache, SkiaScenePainter};
pub use window_renderer::*;

/// Whether Skia rasterizes glyphs with FreeType here (Linux, Android, BSDs).
const FREETYPE_TEXT: bool = !cfg!(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "windows"
));

/// Text contrast and gamma that Chromium builds Skia with on each platform (`SK_GAMMA_CONTRAST`
/// and `SK_GAMMA_EXPONENT` in Chromium's `skia/BUILD.gn`). A gamma of 0 means sRGB.
///
/// Skia's own defaults (contrast 0.5, sRGB gamma) render text noticeably lighter and blurrier
/// than Chrome and Firefox.
const TEXT_CONTRAST_AND_GAMMA: Option<(f32, f32)> = if cfg!(target_os = "ios") {
    None
} else if cfg!(target_os = "macos") {
    Some((0.0, 0.0))
} else if cfg!(target_os = "windows") {
    Some((1.0, 0.0))
} else if cfg!(target_os = "android") {
    Some((0.0, 1.4))
} else {
    Some((0.2, 1.2))
};

/// Text rendering and surface anti-aliasing options for Skia renderers.
///
/// Defaults match Chromium's per-platform text contrast/gamma and subpixel anti-aliasing.
/// Callers targeting rotated, zoomed, or offscreen composited surfaces can use
/// [`SkiaTextOptions::grayscale`] or customize individual fields.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SkiaTextOptions {
    /// Glyph edging mode used when anti-aliasing is enabled for a glyph run.
    ///
    /// Defaults to [`skia_safe::font::Edging::SubpixelAntiAlias`]. Per-draw
    /// `AntiAliasing::Disabled` still overrides this to [`skia_safe::font::Edging::Alias`].
    pub edging: skia_safe::font::Edging,
    /// Optional subpixel geometry for Skia surfaces.
    ///
    /// `None` uses [`skia_safe::SurfaceProps::default`]'s pixel geometry. Set
    /// `Some(PixelGeometry::Unknown)` for grayscale anti-aliasing with no RGB color fringes.
    pub pixel_geometry: Option<skia_safe::PixelGeometry>,
    /// Hinting level used when a glyph run requests hinting (`GlyphPixelSnap::Hinted`).
    ///
    /// `None` uses the platform default (`FontHinting::Slight` on FreeType platforms,
    /// `FontHinting::Normal` elsewhere). Unhinted runs always use `FontHinting::None`.
    pub hinting: Option<skia_safe::FontHinting>,
    /// When `Some(max_px)`, enables FreeType auto-hinting (`Font::set_force_auto_hinting(true)`)
    /// for hinted glyph runs with `font_size < max_px`.
    ///
    /// Defaults to `None` (disabled).
    pub force_auto_hinting_max_size: Option<f32>,
    /// Optional `(contrast, gamma)` passed to [`skia_safe::SurfaceProps::new_with_text_properties`].
    ///
    /// A gamma of `0.0` means sRGB. `None` leaves Skia's built-in surface defaults untouched.
    /// Defaults to Chromium's per-platform values.
    pub contrast_and_gamma: Option<(f32, f32)>,
}

impl Default for SkiaTextOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl SkiaTextOptions {
    /// Creates text options with `anyrender_skia`'s platform defaults.
    pub const fn new() -> Self {
        Self {
            edging: skia_safe::font::Edging::SubpixelAntiAlias,
            pixel_geometry: None,
            hinting: None,
            force_auto_hinting_max_size: None,
            contrast_and_gamma: TEXT_CONTRAST_AND_GAMMA,
        }
    }

    /// Preset for gamma-corrected grayscale anti-aliasing (`Edging::AntiAlias` and
    /// `PixelGeometry::Unknown`), avoiding RGB subpixel color fringes on zoomed,
    /// rotated, or offscreen surfaces.
    pub const fn grayscale() -> Self {
        Self::new()
            .edging(skia_safe::font::Edging::AntiAlias)
            .pixel_geometry(Some(skia_safe::PixelGeometry::Unknown))
    }

    pub const fn edging(self, edging: skia_safe::font::Edging) -> Self {
        Self { edging, ..self }
    }

    pub const fn pixel_geometry(self, pixel_geometry: Option<skia_safe::PixelGeometry>) -> Self {
        Self {
            pixel_geometry,
            ..self
        }
    }

    pub const fn hinting(self, hinting: Option<skia_safe::FontHinting>) -> Self {
        Self { hinting, ..self }
    }

    pub const fn force_auto_hinting_max_size(self, max_size: Option<f32>) -> Self {
        Self {
            force_auto_hinting_max_size: max_size,
            ..self
        }
    }

    pub const fn contrast_and_gamma(self, contrast_and_gamma: Option<(f32, f32)>) -> Self {
        Self {
            contrast_and_gamma,
            ..self
        }
    }

    /// Builds the [`skia_safe::SurfaceProps`] corresponding to these text options.
    pub fn surface_props(&self) -> skia_safe::SurfaceProps {
        let defaults = skia_safe::SurfaceProps::default();
        let geometry = self
            .pixel_geometry
            .unwrap_or_else(|| defaults.pixel_geometry());
        match self.contrast_and_gamma {
            Some((contrast, gamma)) => skia_safe::SurfaceProps::new_with_text_properties(
                defaults.flags(),
                geometry,
                contrast,
                gamma,
            ),
            None => skia_safe::SurfaceProps::new(defaults.flags(), geometry),
        }
    }

    pub(crate) fn resolved_hinting(&self, hint: bool) -> skia_safe::FontHinting {
        if !hint {
            return skia_safe::FontHinting::None;
        }
        self.hinting.unwrap_or(if FREETYPE_TEXT {
            // Slight (vertical-only) hinting is the fontconfig default, and what Chrome and
            // Firefox use on Linux. Full hinting distorts glyph shapes at small sizes.
            skia_safe::FontHinting::Slight
        } else {
            skia_safe::FontHinting::Normal
        })
    }

    pub(crate) fn should_force_auto_hinting(&self, hint: bool, font_size: f32) -> bool {
        hint && self
            .force_auto_hinting_max_size
            .is_some_and(|max_px| font_size < max_px)
    }
}

/// An error initializing a Skia GPU backend.
#[derive(Debug)]
pub(crate) struct BackendError(String);

impl BackendError {
    pub(crate) fn new(message: impl std::fmt::Display) -> Self {
        Self(message.to_string())
    }
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BackendError {}
