//! Types that are used within the Anyrender traits

use peniko::{Brush, BrushRef, Color, Gradient, ImageBrush, ImageBrushRef};
use std::{any::Any, sync::Arc};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{Pattern, ResourceId};

pub type NormalizedCoord = i16;

/// How the content of a mask layer is converted to a mask. See [`PaintScene::push_mask_layer`].
///
/// [`PaintScene::push_mask_layer`]: crate::PaintScene::push_mask_layer
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum MaskMode {
    /// The mask is the alpha of the mask content.
    #[default]
    Alpha,
    /// The mask is the luminance of the mask content multiplied by its alpha.
    Luminance,
}

/// Whether the edges of a shape or glyph are anti-aliased.
///
/// Without anti-aliasing, each pixel is either fully painted or not painted at all, as with
/// SVG's `shape-rendering: crispEdges`. Backends that can't disable anti-aliasing ignore it.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum AntiAliasing {
    /// Edges are anti-aliased.
    #[default]
    Enabled,
    /// Edges are not anti-aliased.
    Disabled,
}

impl AntiAliasing {
    /// Returns `true` if edges are anti-aliased.
    pub fn is_enabled(&self) -> bool {
        *self == Self::Enabled
    }
}

/// How glyphs are fitted to the device pixel grid.
///
/// Only vertical positions are affected: horizontal glyph positions keep the backend's subpixel
/// positioning in every mode. Backends that neither hint nor snap glyphs ignore it.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum GlyphPixelSnap {
    /// Hints glyph outlines and snaps the baseline to a whole device pixel.
    #[default]
    Hinted,
    /// Snaps the baseline to a whole device pixel without hinting outlines.
    Baseline,
    /// Places glyphs at their exact, possibly fractional, vertical positions without hinting, so
    /// text under an animated vertical transform moves smoothly instead of a whole pixel at a time.
    None,
}

impl GlyphPixelSnap {
    /// Returns `true` if glyph outlines are hinted.
    pub fn hints(&self) -> bool {
        *self == Self::Hinted
    }

    /// Returns `true` if the baseline is snapped to a whole device pixel.
    pub fn snaps_baseline(&self) -> bool {
        *self != Self::None
    }
}

/// A positioned glyph.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Glyph {
    pub id: u32,
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Paint<I = ImageBrush, G = Gradient, C = Arc<dyn Any + Send + Sync>, P = Pattern> {
    /// Solid color brush.
    Solid(Color),
    /// Gradient brush.
    Gradient(G),
    /// Image brush.
    Image(I),
    /// Custom paint (referenced by ID)
    Resource(ImageBrush<ResourceId>),
    /// Custom paint (type erased as each backend will have their own)
    #[cfg_attr(feature = "serde", serde(skip))]
    Custom(C),
    /// Pattern brush (a recorded scene repeated as a tile)
    #[cfg_attr(feature = "serde", serde(skip))]
    Pattern(P),
}

impl<I: PartialEq, G: PartialEq, P: PartialEq> PartialEq
    for Paint<I, G, Arc<dyn Any + Send + Sync>, P>
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Solid(l0), Self::Solid(r0)) => l0 == r0,
            (Self::Gradient(l0), Self::Gradient(r0)) => l0 == r0,
            (Self::Image(l0), Self::Image(r0)) => l0 == r0,
            (Self::Resource(l0), Self::Resource(r0)) => l0 == r0,
            (Self::Custom(l0), Self::Custom(r0)) => Arc::ptr_eq(l0, r0),
            (Self::Pattern(l0), Self::Pattern(r0)) => l0 == r0,
            _ => false,
        }
    }
}

pub type PaintRef<'a> =
    Paint<ImageBrushRef<'a>, &'a Gradient, &'a (dyn Any + Send + Sync), &'a Pattern>;

impl Paint {
    pub fn as_ref(&self) -> PaintRef<'_> {
        match self {
            Paint::Solid(color) => Paint::Solid(*color),
            Paint::Gradient(gradient) => Paint::Gradient(gradient),
            Paint::Image(image) => Paint::Image(image.as_ref()),
            Paint::Resource(id) => Paint::Resource(*id),
            Paint::Custom(custom) => Paint::Custom(custom.as_ref()),
            Paint::Pattern(pattern) => Paint::Pattern(pattern),
        }
    }
}

impl<'a> From<&'a Paint> for PaintRef<'a> {
    fn from(paint: &'a Paint) -> Self {
        paint.as_ref()
    }
}

impl<'a> From<PaintRef<'a>> for BrushRef<'a> {
    fn from(value: PaintRef<'a>) -> Self {
        match value {
            Paint::Solid(color) => Brush::Solid(color),
            Paint::Gradient(gradient) => Brush::Gradient(gradient),
            Paint::Image(image) => Brush::Image(image),

            // Custom paints are translated into "invisible" where they are not supported
            Paint::Resource(_) => Brush::Solid(Color::TRANSPARENT),
            Paint::Custom(_) => Brush::Solid(Color::TRANSPARENT),
            Paint::Pattern(_) => Brush::Solid(Color::TRANSPARENT),
        }
    }
}

// #[derive(Clone, Debug)]
// pub enum PaintRef<'a> {
//     /// Solid color brush.
//     Solid(Color),
//     /// Gradient brush.
//     Gradient(&'a Gradient),
//     /// Image brush.
//     Image(ImageBrushRef<'a>),
//     /// Custom paint (type erased as each backend will have their own)
//     Custom(Arc<dyn Any + Send + Sync>),
// }

impl<I, G, C, P> From<Color> for Paint<I, G, C, P> {
    fn from(value: Color) -> Self {
        Paint::Solid(value)
    }
}
impl<'a, I, C, P> From<&'a Gradient> for Paint<I, &'a Gradient, C, P> {
    fn from(value: &'a Gradient) -> Self {
        Paint::Gradient(value)
    }
}
impl<'a, G, C, P> From<ImageBrushRef<'a>> for Paint<ImageBrushRef<'a>, G, C, P> {
    fn from(value: ImageBrushRef<'a>) -> Self {
        Paint::Image(value)
    }
}
impl<I, G, P> From<Arc<dyn Any + Send + Sync>> for Paint<I, G, Arc<dyn Any + Send + Sync>, P> {
    fn from(value: Arc<dyn Any + Send + Sync>) -> Self {
        Paint::Custom(value)
    }
}
impl<I, G, C> From<Pattern> for Paint<I, G, C, Pattern> {
    fn from(value: Pattern) -> Self {
        Paint::Pattern(value)
    }
}
impl<'a, I, G, C> From<&'a Pattern> for Paint<I, G, C, &'a Pattern> {
    fn from(value: &'a Pattern) -> Self {
        Paint::Pattern(value)
    }
}
impl<'a> From<BrushRef<'a>> for PaintRef<'a> {
    fn from(value: BrushRef<'a>) -> Self {
        match value {
            BrushRef::Solid(color) => PaintRef::Solid(color),
            BrushRef::Gradient(gradient) => PaintRef::Gradient(gradient),
            BrushRef::Image(image) => PaintRef::Image(image),
        }
    }
}

/// Alpha mode used when compositing the window surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum CompositeAlphaMode {
    #[default]
    Auto,
    Opaque,
    Transparent,
}

/// Unified renderer configuration options.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub struct RendererConfig {
    /// Background color used to clear the frame.
    pub base_color: Option<Color>,
    /// Alpha mode used when compositing the window surface.
    pub composite_alpha_mode: Option<CompositeAlphaMode>,
}

impl RendererConfig {
    /// Create a new configuration with default (None) values.
    pub const fn new() -> Self {
        Self {
            base_color: None,
            composite_alpha_mode: None,
        }
    }

    /// Set the background color.
    pub const fn base_color(self, base_color: Color) -> Self {
        Self {
            base_color: Some(base_color),
            ..self
        }
    }

    /// Set the composite alpha mode.
    pub const fn composite_alpha_mode(self, mode: CompositeAlphaMode) -> Self {
        Self {
            composite_alpha_mode: Some(mode),
            ..self
        }
    }
}
