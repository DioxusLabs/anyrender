use std::sync::Arc;

use crate::filters::FilterImage;
use crate::{
    AntiAliasing, BoxShadowKind, Filter, Glyph, GlyphPixelSnap, MaskMode, NonUniformRoundedRect,
    NormalizedCoord, Paint, PaintRef, PaintScene, RenderContext,
};
use kurbo::{Affine, BezPath, PathEl, Point, Rect, RoundedRect, Shape, Stroke, Vec2};
use peniko::{BlendMode, Color, Fill, FontData, Style, StyleRef};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

const DEFAULT_TOLERANCE: f64 = 0.1;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum RenderCommand<Font = FontData, Brush = Paint, Image = FilterImage> {
    /// Pushes a new layer clipped by the specified shape and composed with previous layers using the specified blend mode.
    /// Every drawing command after this call will be clipped by the shape until the layer is popped.
    /// However, the transforms are not saved or modified by the layer stack.
    PushLayer(LayerCommand<Image>),
    /// Pushes a new clip layer clipped by the specified shape.
    /// Every drawing command after this call will be clipped by the shape until the layer is popped.
    /// However, the transforms are not saved or modified by the layer stack.
    PushClipLayer(ClipCommand),
    /// Pushes a new mask layer clipped by the specified shape.
    /// Content drawn until the layer is popped is used as a mask for the content drawn before it.
    /// Everything outside of the clip shape counts as fully masked.
    PushMaskLayer(MaskLayerCommand),
    /// Pops the current layer.
    PopLayer,
    /// Strokes a shape using the specified style and brush.
    Stroke(StrokeCommand<Brush>),
    /// Fills a shape using the specified style and brush.
    Fill(FillCommand<Brush>),
    /// Draws a run of glyphs
    GlyphRun(GlyphRunCommand<Font, Brush>),
    /// Draw a rounded rectangle blurred with a gaussian filter.
    BoxShadow(BoxShadowCommand),
}

impl RenderCommand {
    /// Apply the specific transform to the command
    fn apply_transform(mut self, transform: Affine) -> Self {
        match &mut self {
            RenderCommand::PushLayer(cmd) => cmd.transform = transform * cmd.transform,
            RenderCommand::PushClipLayer(cmd) => cmd.transform = transform * cmd.transform,
            RenderCommand::PushMaskLayer(cmd) => cmd.transform = transform * cmd.transform,
            RenderCommand::PopLayer => {}
            RenderCommand::Stroke(cmd) => cmd.transform = transform * cmd.transform,
            RenderCommand::Fill(cmd) => cmd.transform = transform * cmd.transform,
            RenderCommand::GlyphRun(cmd) => cmd.transform = transform * cmd.transform,
            RenderCommand::BoxShadow(cmd) => cmd.transform = transform * cmd.transform,
        };

        self
    }
}

/// Pushes a new layer clipped by the specified shape and composed with previous layers using the specified blend mode.
/// Every drawing command after this call will be clipped by the shape until the layer is popped.
/// However, the transforms are not saved or modified by the layer stack.
#[derive(Clone, Debug, PartialEq)]
///
/// `Image` is the content of the filters' `feImage` primitives.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LayerCommand<Image = FilterImage> {
    #[cfg_attr(feature = "serde", serde(default))]
    pub fill: Fill,
    pub blend: BlendMode,
    pub alpha: f32,
    pub transform: Affine,
    pub clip: RecordedShape,
    pub filter: Option<Arc<Filter<Image>>>,
    pub backdrop_filter: Option<Arc<Filter<Image>>>,
}

/// Pushes a new clip layer clipped by the specified shape.
/// Every drawing command after this call will be clipped by the shape until the layer is popped.
/// However, the transforms are not saved or modified by the layer stack.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ClipCommand {
    #[cfg_attr(feature = "serde", serde(default))]
    pub fill: Fill,
    pub transform: Affine,
    pub clip: RecordedShape,
}

/// Pushes a new mask layer clipped by the specified shape.
/// Content drawn until the layer is popped is used as a mask for the content drawn before it.
/// Everything outside of the clip shape counts as fully masked.
/// However, the transforms are not saved or modified by the layer stack.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MaskLayerCommand {
    #[cfg_attr(feature = "serde", serde(default))]
    pub fill: Fill,
    pub mode: MaskMode,
    pub transform: Affine,
    pub clip: RecordedShape,
}

/// Strokes a shape using the specified style and brush.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct StrokeCommand<Brush = Paint> {
    pub style: Stroke,
    pub transform: Affine,
    pub brush: Brush, // TODO: review ownership to avoid cloning. Should brushes be a "resource"?
    pub brush_transform: Option<Affine>,
    pub shape: RecordedShape,
    /// Whether the edges are anti-aliased.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "AntiAliasing::is_enabled")
    )]
    pub anti_aliasing: AntiAliasing,
}

/// Fills a shape using the specified style and brush.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FillCommand<Brush = Paint> {
    pub fill: Fill,
    pub transform: Affine,
    pub brush: Brush, // TODO: review ownership to avoid cloning. Should brushes be a "resource"?
    pub brush_transform: Option<Affine>,
    pub shape: RecordedShape,
    /// Whether the edges are anti-aliased.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "AntiAliasing::is_enabled")
    )]
    pub anti_aliasing: AntiAliasing,
}

/// Draws a run of glyphs
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GlyphRunCommand<Font = FontData, Brush = Paint> {
    pub font_data: Font,
    pub font_size: f32,
    /// Hinting and baseline snapping. Also reads the `hint` flag of older archives.
    #[cfg_attr(
        feature = "serde",
        serde(alias = "hint", deserialize_with = "pixel_snap::deserialize")
    )]
    pub pixel_snap: GlyphPixelSnap,
    pub normalized_coords: Vec<NormalizedCoord>,
    #[cfg_attr(feature = "serde", serde(default = "Default::default"))]
    pub embolden: kurbo::Vec2,
    pub style: Style,
    pub brush: Brush,
    pub brush_alpha: f32,
    /// Transform of the positioned run.
    pub transform: Affine,
    /// Per-glyph transform in y-down space, applied after sizing and before positioning.
    pub glyph_transform: Option<Affine>,
    pub glyphs: Vec<Glyph>,
    /// Whether the edges are anti-aliased.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "AntiAliasing::is_enabled")
    )]
    pub anti_aliasing: AntiAliasing,
}

/// Draw a box shadow cast by a box
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BoxShadowCommand {
    pub transform: Affine,
    pub box_shape: NonUniformRoundedRect,
    pub offset: Vec2,
    pub spread: f64,
    pub std_dev: f64,
    pub color: Color,
    pub kind: BoxShadowKind,
}

/// A shape stored in a recorded command.
///
/// Rects and rounded rects are kept as-is (rather than being converted to paths) so that backends
/// can still use their fast paths for them when the recording is replayed.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(untagged))]
pub enum RecordedShape {
    Rect(Rect),
    RoundedRect(RoundedRect),
    Path(#[cfg_attr(feature = "serde", serde(with = "svg_path"))] BezPath),
}

impl RecordedShape {
    /// Record `shape`, converting it to a path unless it is a rect or rounded rect.
    pub fn from_shape(shape: &impl Shape, tolerance: f64) -> Self {
        if let Some(rect) = shape.as_rect() {
            Self::Rect(rect)
        } else if let Some(rounded_rect) = shape.as_rounded_rect() {
            Self::RoundedRect(rounded_rect)
        } else {
            Self::Path(shape.into_path(tolerance))
        }
    }
}

impl From<BezPath> for RecordedShape {
    fn from(path: BezPath) -> Self {
        Self::Path(path)
    }
}

impl From<Rect> for RecordedShape {
    fn from(rect: Rect) -> Self {
        Self::Rect(rect)
    }
}

impl From<RoundedRect> for RecordedShape {
    fn from(rounded_rect: RoundedRect) -> Self {
        Self::RoundedRect(rounded_rect)
    }
}

/// Iterator over the path elements of a [`RecordedShape`].
#[allow(clippy::large_enum_variant, reason = "short-lived iterator")]
pub enum RecordedShapePathIter<'a> {
    Rect(<Rect as Shape>::PathElementsIter<'a>),
    RoundedRect(<RoundedRect as Shape>::PathElementsIter<'a>),
    Path(<BezPath as Shape>::PathElementsIter<'a>),
}

impl Iterator for RecordedShapePathIter<'_> {
    type Item = PathEl;

    fn next(&mut self) -> Option<PathEl> {
        match self {
            Self::Rect(iter) => iter.next(),
            Self::RoundedRect(iter) => iter.next(),
            Self::Path(iter) => iter.next(),
        }
    }
}

macro_rules! delegate {
    ($self:ident, $shape:ident => $expr:expr) => {
        match $self {
            RecordedShape::Rect($shape) => $expr,
            RecordedShape::RoundedRect($shape) => $expr,
            RecordedShape::Path($shape) => $expr,
        }
    };
}

impl Shape for RecordedShape {
    type PathElementsIter<'iter> = RecordedShapePathIter<'iter>;

    fn path_elements(&self, tolerance: f64) -> Self::PathElementsIter<'_> {
        match self {
            Self::Rect(rect) => RecordedShapePathIter::Rect(rect.path_elements(tolerance)),
            Self::RoundedRect(rounded_rect) => {
                RecordedShapePathIter::RoundedRect(rounded_rect.path_elements(tolerance))
            }
            Self::Path(path) => RecordedShapePathIter::Path(path.path_elements(tolerance)),
        }
    }

    fn area(&self) -> f64 {
        delegate!(self, shape => shape.area())
    }

    fn perimeter(&self, accuracy: f64) -> f64 {
        delegate!(self, shape => shape.perimeter(accuracy))
    }

    fn winding(&self, pt: Point) -> i32 {
        delegate!(self, shape => shape.winding(pt))
    }

    fn bounding_box(&self) -> Rect {
        delegate!(self, shape => shape.bounding_box())
    }

    fn to_path(&self, tolerance: f64) -> BezPath {
        delegate!(self, shape => shape.to_path(tolerance))
    }

    fn as_rect(&self) -> Option<Rect> {
        delegate!(self, shape => shape.as_rect())
    }

    fn as_rounded_rect(&self) -> Option<RoundedRect> {
        delegate!(self, shape => shape.as_rounded_rect())
    }

    fn as_path_slice(&self) -> Option<&[PathEl]> {
        delegate!(self, shape => shape.as_path_slice())
    }
}

/// A recording of a Scene or Scene Fragment stored as plain data types that can be stored
/// and passed around.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub tolerance: f64,
    pub commands: Vec<RenderCommand>,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            tolerance: DEFAULT_TOLERANCE,
            commands: Vec::new(),
        }
    }
}

impl Scene {
    /// Create a new empty
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_tolerance(tolerance: f64) -> Self {
        Self {
            tolerance,
            commands: Vec::new(),
        }
    }

    fn convert_paint(&mut self, paint_ref: PaintRef<'_>) -> Paint {
        match paint_ref {
            Paint::Solid(color) => Paint::Solid(color),
            Paint::Gradient(gradient) => Paint::Gradient(gradient.clone()),
            Paint::Image(image) => Paint::Image(image.to_owned()),
            // TODO: handle this somehow
            Paint::Resource(id) => Paint::Resource(id),
            Paint::Custom(_) => Paint::Solid(Color::TRANSPARENT),
            Paint::Pattern(pattern) => Paint::Pattern(pattern.clone()),
        }
    }

    /// Draw the recorded commands into `painter`, transformed by `transform`.
    pub fn replay<S: PaintScene + ?Sized>(&self, painter: &mut S, transform: Affine) {
        for cmd in &self.commands {
            match cmd {
                RenderCommand::PushLayer(cmd) => painter.push_layer(
                    cmd.fill,
                    cmd.blend,
                    cmd.alpha,
                    transform * cmd.transform,
                    &cmd.clip,
                    cmd.filter.clone(),
                    cmd.backdrop_filter.clone(),
                ),
                RenderCommand::PushClipLayer(cmd) => {
                    painter.push_clip_layer(cmd.fill, transform * cmd.transform, &cmd.clip)
                }
                RenderCommand::PushMaskLayer(cmd) => painter.push_mask_layer(
                    cmd.fill,
                    cmd.mode,
                    transform * cmd.transform,
                    &cmd.clip,
                ),
                RenderCommand::PopLayer => painter.pop_layer(),
                RenderCommand::Stroke(cmd) => painter.stroke(
                    &cmd.style,
                    transform * cmd.transform,
                    cmd.brush.as_ref(),
                    cmd.brush_transform,
                    &cmd.shape,
                    cmd.anti_aliasing,
                ),
                RenderCommand::Fill(cmd) => painter.fill(
                    cmd.fill,
                    transform * cmd.transform,
                    cmd.brush.as_ref(),
                    cmd.brush_transform,
                    &cmd.shape,
                    cmd.anti_aliasing,
                ),
                RenderCommand::GlyphRun(cmd) => painter.draw_glyphs(
                    &cmd.font_data,
                    cmd.font_size,
                    cmd.pixel_snap,
                    &cmd.normalized_coords,
                    cmd.embolden,
                    &cmd.style,
                    cmd.brush.as_ref(),
                    cmd.brush_alpha,
                    transform * cmd.transform,
                    cmd.glyph_transform,
                    cmd.glyphs.iter().copied(),
                    cmd.anti_aliasing,
                ),
                RenderCommand::BoxShadow(cmd) => painter.draw_box_shadow(
                    transform * cmd.transform,
                    &cmd.box_shape,
                    cmd.offset,
                    cmd.spread,
                    cmd.std_dev,
                    cmd.color,
                    cmd.kind,
                ),
            }
        }
    }
}

impl RenderContext for Scene {}
impl PaintScene for Scene {
    fn reset(&mut self) {
        self.commands.clear()
    }

    fn push_layer(
        &mut self,
        fill: Fill,
        blend: impl Into<BlendMode>,
        alpha: f32,
        transform: Affine,
        clip: &impl Shape,
        filter: Option<Arc<Filter>>,
        backdrop_filter: Option<Arc<Filter>>,
    ) {
        let blend = blend.into();
        let clip = RecordedShape::from_shape(clip, self.tolerance);
        let layer = LayerCommand {
            fill,
            blend,
            alpha,
            transform,
            clip,
            filter,
            backdrop_filter,
        };
        self.commands.push(RenderCommand::PushLayer(layer));
    }

    fn push_clip_layer(&mut self, fill: Fill, transform: Affine, clip: &impl Shape) {
        let clip = RecordedShape::from_shape(clip, self.tolerance);
        let layer = ClipCommand {
            fill,
            transform,
            clip,
        };
        self.commands.push(RenderCommand::PushClipLayer(layer));
    }

    fn push_mask_layer(
        &mut self,
        fill: Fill,
        mode: MaskMode,
        transform: Affine,
        clip: &impl Shape,
    ) {
        let clip = RecordedShape::from_shape(clip, self.tolerance);
        let layer = MaskLayerCommand {
            fill,
            mode,
            transform,
            clip,
        };
        self.commands.push(RenderCommand::PushMaskLayer(layer));
    }

    fn pop_layer(&mut self) {
        self.commands.push(RenderCommand::PopLayer);
    }

    fn stroke<'a>(
        &mut self,
        style: &Stroke,
        transform: Affine,
        paint_ref: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        anti_aliasing: AntiAliasing,
    ) {
        let shape = RecordedShape::from_shape(shape, self.tolerance);
        let brush = self.convert_paint(paint_ref.into());
        let stroke = StrokeCommand {
            style: style.clone(),
            transform,
            brush,
            brush_transform,
            shape,
            anti_aliasing,
        };
        self.commands.push(RenderCommand::Stroke(stroke));
    }

    fn fill<'a>(
        &mut self,
        style: Fill,
        transform: Affine,
        paint: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        anti_aliasing: AntiAliasing,
    ) {
        let shape = RecordedShape::from_shape(shape, self.tolerance);
        let brush = self.convert_paint(paint.into());
        let fill = FillCommand {
            fill: style,
            transform,
            brush,
            brush_transform,
            shape,
            anti_aliasing,
        };
        self.commands.push(RenderCommand::Fill(fill));
    }

    fn draw_glyphs<'a, 's: 'a>(
        &'a mut self,
        font: &'a FontData,
        font_size: f32,
        pixel_snap: GlyphPixelSnap,
        normalized_coords: &'a [NormalizedCoord],
        embolden: kurbo::Vec2,
        style: impl Into<StyleRef<'a>>,
        paint_ref: impl Into<PaintRef<'a>>,
        brush_alpha: f32,
        transform: Affine,
        glyph_transform: Option<Affine>,
        glyphs: impl Iterator<Item = Glyph>,
        anti_aliasing: AntiAliasing,
    ) {
        let brush = self.convert_paint(paint_ref.into());
        let glyph_run = GlyphRunCommand {
            font_data: font.clone(),
            font_size,
            pixel_snap,
            normalized_coords: normalized_coords.to_vec(),
            embolden,
            style: style.into().to_owned(),
            brush,
            brush_alpha,
            transform,
            glyph_transform,
            glyphs: glyphs.into_iter().collect(),
            anti_aliasing,
        };
        self.commands.push(RenderCommand::GlyphRun(glyph_run));
    }

    fn draw_box_shadow(
        &mut self,
        transform: Affine,
        box_shape: &NonUniformRoundedRect,
        offset: Vec2,
        spread: f64,
        std_dev: f64,
        color: Color,
        kind: BoxShadowKind,
    ) {
        let box_shadow = BoxShadowCommand {
            transform,
            box_shape: *box_shape,
            offset,
            spread,
            std_dev,
            color,
            kind,
        };
        self.commands.push(RenderCommand::BoxShadow(box_shadow));
    }

    fn append_scene(&mut self, scene: Scene, scene_transform: Affine) {
        self.commands.extend(
            scene
                .commands
                .into_iter()
                .map(|cmd| cmd.apply_transform(scene_transform)),
        );
    }
}

/// Serde helper that also reads the `hint: bool` that `GlyphPixelSnap` replaced.
#[cfg(feature = "serde")]
mod pixel_snap {
    use serde::{Deserialize, Deserializer};

    use crate::GlyphPixelSnap;

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum PixelSnapOrHint {
        PixelSnap(GlyphPixelSnap),
        Hint(bool),
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<GlyphPixelSnap, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(match PixelSnapOrHint::deserialize(deserializer)? {
            PixelSnapOrHint::PixelSnap(pixel_snap) => pixel_snap,
            PixelSnapOrHint::Hint(true) => GlyphPixelSnap::Hinted,
            PixelSnapOrHint::Hint(false) => GlyphPixelSnap::Baseline,
        })
    }
}

/// Serde helper for serializing `BezPath` as an SVG path string.
#[cfg(feature = "serde")]
mod svg_path {
    use kurbo::BezPath;
    use serde::{self, Deserialize, Deserializer, Serializer};

    use crate::svg_path_parser;

    pub fn serialize<S>(path: &BezPath, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&path.to_svg())
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<BezPath, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        svg_path_parser::parse_svg_path(&s).map_err(serde::de::Error::custom)
    }
}
