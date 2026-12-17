//! A tiny-skia implementation of [`PaintScene`].
//!
//! Every layer is a premultiplied pixmap covering the pixel bounds of its clip shape within its
//! parent. Mask layers cover their parent, and filter layers their whole filter region (which can
//! extend past the parent and the canvas), since their output can depend on content outside it.
//! Transforms are passed straight to tiny-skia (offset by the layer's origin; nothing is
//! accumulated on the layer stack, except that a filter layer whose transform rotates or skews
//! runs in a scale-only space and is resampled into its parent with the rest), and a
//! non-rectangular clip shape becomes a coverage [`Mask`] that is applied when the layer is
//! composited back into its parent. This mirrors how resvg renders SVG
//! groups.

use std::{collections::HashMap, sync::Arc};

use anyrender::{
    AntiAliasing, BoxShadowGeometry, BoxShadowKind, Filter, Glyph, GlyphPixelSnap, MaskMode,
    NonUniformRoundedRect, NormalizedCoord, Paint as AnyPaint, PaintRef, PaintScene, RenderContext,
};
use kurbo::{Affine, PathEl, Point, Shape, Stroke, Vec2};
use peniko::{
    BlendMode, Color, Compose, Extend, Fill, FontData, Gradient, GradientKind, ImageAlphaType,
    ImageBrushRef, ImageData, ImageFormat, ImageQuality, InterpolationAlphaSpace, Mix, StyleRef,
    color::{self, AlphaColor, ColorSpaceTag, Srgb},
};
use skrifa::{
    GlyphId, MetadataProvider,
    instance::{LocationRef, Size},
    outline::{DrawSettings, OutlinePen},
    raw::types::F2Dot14,
};
use tiny_skia::{
    FillRule, FilterQuality, GradientStop, IntRect, LinearGradient, Mask, MaskType, Paint, Path,
    PathBuilder, Pattern, Pixmap, PixmapPaint, RadialGradient, Shader, SpreadMode, SweepGradient,
    Transform,
};

use crate::filter;

/// Tolerance used when flattening kurbo shapes into tiny-skia paths.
const TOLERANCE: f64 = 0.1;

enum LayerKind {
    Root,
    Group {
        blend: tiny_skia::BlendMode,
        alpha: f32,
        /// The filter and the transform from its user space into the layer's space (before
        /// the offset of the layer's rect).
        filter: Option<(Arc<Filter>, Affine)>,
    },
    Clip,
    Mask(MaskMode),
}

struct Layer {
    pixmap: Pixmap,
    /// The canvas-space rect the pixmap covers.
    rect: IntRect,
    /// Coverage of the layer's clip shape, in layer space. `None` means the clip covers the
    /// whole layer.
    clip: Option<Mask>,
    /// Pixel bounds of the clip shape in layer space (used as the filter region).
    region: IntRect,
    /// The clip shape doesn't intersect the parent, so nothing drawn in the layer is visible.
    empty: bool,
    /// Maps canvas space into the space `rect` is in. Identity unless this layer or an ancestor
    /// is a filter layer whose transform rotates or skews.
    space: Affine,
    /// For a filter layer whose transform rotates or skews, the rotation and skew left over
    /// after its filter runs in a scale-only space; it maps this layer's space into its
    /// parent's.
    to_parent: Option<Affine>,
    kind: LayerKind,
}

#[derive(Hash, PartialEq, Eq)]
struct GlyphKey {
    font_id: u64,
    font_index: u32,
    glyph_id: u32,
    size_bits: u32,
    coords: Vec<NormalizedCoord>,
}

pub struct TinySkiaScenePainter {
    width: u32,
    height: u32,
    layers: Vec<Layer>,
    spare_pixmaps: Vec<Pixmap>,
    /// Cached entries, each with the frame it was last used in.
    image_cache: HashMap<(u64, u32, u32), (Arc<Pixmap>, u64)>,
    /// Rasterized pattern tiles, by pattern id and pixel size.
    pattern_cache: HashMap<(u64, u32, u32), (Arc<Pixmap>, u64)>,
    glyph_cache: HashMap<GlyphKey, (Option<Path>, u64)>,
    frame: u64,
}

/// Cache entries unused for this many frames are evicted.
const CACHE_FRAMES: u64 = 4;

impl TinySkiaScenePainter {
    pub fn new(width: u32, height: u32) -> Self {
        let mut painter = Self {
            width: width.max(1),
            height: height.max(1),
            layers: Vec::new(),
            spare_pixmaps: Vec::new(),
            image_cache: HashMap::new(),
            pattern_cache: HashMap::new(),
            glyph_cache: HashMap::new(),
            frame: 0,
        };
        painter.reset();
        painter
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        self.spare_pixmaps.clear();
        self.layers.clear();
        self.reset();
    }

    /// The root pixmap (premultiplied RGBA8).
    pub fn pixmap(&self) -> &Pixmap {
        &self.layers[0].pixmap
    }

    fn full_rect(&self) -> IntRect {
        IntRect::from_xywh(0, 0, self.width, self.height).unwrap()
    }

    /// The canvas inflated by twice its size on each side, as pixel bounds in `space` (which maps
    /// canvas space into a layer's space).
    fn filter_bounds(&self, space: Affine) -> IntRect {
        let (w, h) = (f64::from(self.width), f64::from(self.height));
        let bounds =
            space.transform_rect_bbox(kurbo::Rect::new(-2.0 * w, -2.0 * h, 3.0 * w, 3.0 * h));
        IntRect::from_ltrb(
            bounds.x0.floor() as i32,
            bounds.y0.floor() as i32,
            bounds.x1.ceil() as i32,
            bounds.y1.ceil() as i32,
        )
        .unwrap_or_else(|| self.full_rect())
    }

    fn take_pixmap(&mut self, width: u32, height: u32) -> Pixmap {
        let spare = self
            .spare_pixmaps
            .iter()
            .position(|p| p.width() == width && p.height() == height);
        match spare {
            Some(i) => {
                let mut pixmap = self.spare_pixmaps.swap_remove(i);
                pixmap.fill(tiny_skia::Color::TRANSPARENT);
                pixmap
            }
            None => Pixmap::new(width, height).unwrap(),
        }
    }

    fn recycle(&mut self, pixmap: Pixmap) {
        const MAX_SPARE_PIXMAPS: usize = 16;
        if self.spare_pixmaps.len() >= MAX_SPARE_PIXMAPS {
            self.spare_pixmaps.remove(0);
        }
        self.spare_pixmaps.push(pixmap);
    }

    fn top(&mut self) -> &mut Pixmap {
        &mut self.layers.last_mut().unwrap().pixmap
    }

    fn top_rect(&self) -> IntRect {
        self.layers.last().unwrap().rect
    }

    /// Maps canvas space into the space of the top layer's rect.
    fn space(&self) -> Affine {
        self.layers.last().unwrap().space
    }

    /// Maps a canvas-space transform into the space of the top layer's pixmap.
    fn local(&self, transform: Affine) -> Affine {
        let rect = self.top_rect();
        Affine::translate((-rect.x() as f64, -rect.y() as f64)) * self.space() * transform
    }

    fn push(&mut self, fill: Fill, transform: Affine, clip: &impl Shape, mut kind: LayerKind) {
        let mut space = self.space();
        let mut transform = space * transform;
        let mut parent = self.top_rect();
        // Filters run in a space with only the transform's scale (as resvg and browsers do), so
        // primitives like blurs and offsets follow the user space axes; the layer is then drawn
        // into its parent with the rotation and skew left over.
        let mut to_parent = None;
        if let LayerKind::Group {
            filter: Some(_), ..
        } = kind
            && let Some(rest) = rotation_and_skew(transform)
        {
            let inverse = rest.inverse();
            let bounds = inverse.transform_rect_bbox(kurbo::Rect::new(
                parent.left() as f64,
                parent.top() as f64,
                parent.right() as f64,
                parent.bottom() as f64,
            ));
            if let Some(rect) = IntRect::from_ltrb(
                bounds.x0.floor() as i32,
                bounds.y0.floor() as i32,
                bounds.x1.ceil() as i32,
                bounds.y1.ceil() as i32,
            ) {
                // `inverse * transform` is only the scale (and a translation), but rounding leaves
                // tiny off-diagonal terms and scales like 1.4999999999999998, which primitives
                // that snap to whole pixels (feOffset) turn into a pixel of error. Build it exactly.
                let (sx, sy) = transform_scale(transform);
                let translation = (inverse * transform).translation();
                space = inverse * space;
                transform = Affine::new([sx, 0.0, 0.0, sy, translation.x, translation.y]);
                parent = rect;
                to_parent = Some(rest);
            }
        }
        if let LayerKind::Group {
            filter: Some((_, filter_transform)),
            ..
        } = &mut kind
        {
            *filter_transform = transform;
        }
        let has_filter = matches!(
            kind,
            LayerKind::Group {
                filter: Some(_),
                ..
            }
        );
        let full_extent = matches!(kind, LayerKind::Mask(_));
        let bbox = transform_bbox(transform, clip.bounding_box());
        // A pixel-aligned rect clip is fully expressed by the layer's extent.
        let rect_clip = clip
            .as_rect()
            .filter(|_| is_axis_aligned(transform))
            .map(|r| transform_bbox(transform, r))
            .filter(|r| is_pixel_aligned(*r));
        // Any other clip is a mask, which gets 2px of margin (as resvg's layers do): tiny-skia
        // under-covers an edge lying on the pixmap's boundary and chops curves crossing it.
        let bbox = if has_filter || rect_clip.is_some() {
            bbox
        } else {
            bbox.inflate(2.0, 2.0)
        };
        // A filter can move content from outside its parent (and the canvas) into view, so its
        // layer covers the whole filter region, limited like resvg's to 5x the canvas.
        let bounds = if has_filter {
            self.filter_bounds(space)
        } else {
            parent
        };
        let bbox = if has_filter && bbox.is_finite() {
            // Match resvg's filter target: floor the origin, then round up the size.
            let origin = Point::new(bbox.x0.floor(), bbox.y0.floor());
            kurbo::Rect::from_origin_size(origin, (bbox.width().ceil(), bbox.height().ceil()))
        } else {
            bbox
        };
        let clip_rect = round_out_within(bbox, bounds);
        let rect = match clip_rect {
            _ if full_extent => parent,
            Some(r) => r,
            None => IntRect::from_xywh(parent.x(), parent.y(), 1, 1).unwrap(),
        };
        let empty = clip_rect.is_none() && !full_extent;

        // The filter region is a hard clip (Filter Effects 1 §8). An axis-aligned region uses
        // whole pixels rather than anti-aliasing its edges; other clips still need a mask.
        let hard_filter_clip = has_filter && is_axis_aligned(transform);
        let needs_mask = !empty
            && !hard_filter_clip
            && !rect_clip.is_some_and(|r| {
                r.x0 <= rect.x() as f64
                    && r.y0 <= rect.y() as f64
                    && r.x1 >= rect.right() as f64
                    && r.y1 >= rect.bottom() as f64
            });
        let offset = Affine::translate((-rect.x() as f64, -rect.y() as f64));
        let mask = needs_mask.then(|| shape_mask(fill, offset * transform, clip, rect));
        let region = clip_rect
            .unwrap_or(rect)
            .translate(-rect.x(), -rect.y())
            .unwrap();

        let pixmap = self.take_pixmap(rect.width(), rect.height());
        self.layers.push(Layer {
            pixmap,
            rect,
            clip: mask,
            region,
            empty,
            space,
            to_parent,
            kind,
        });
    }

    fn image_pixmap(&mut self, image: &ImageData) -> Option<Arc<Pixmap>> {
        let key = (image.data.id(), image.width, image.height);
        if let Some((pixmap, used)) = self.image_cache.get_mut(&key) {
            *used = self.frame;
            return Some(pixmap.clone());
        }
        let pixmap = Arc::new(image_to_pixmap(image)?);
        self.image_cache.insert(key, (pixmap.clone(), self.frame));
        Some(pixmap)
    }

    /// Rasterizes one tile of `pattern` at the resolution it is drawn at with `transform` (the
    /// local transform of the shape, including the brush transform). Returns the tile and the
    /// transform mapping its pixels into pattern space.
    fn pattern_pixmap(
        &mut self,
        pattern: &anyrender::Pattern,
        transform: Affine,
    ) -> Option<(Arc<Pixmap>, Affine)> {
        let tile = pattern.tile();
        let (width, height) = anyrender::pattern_raster_size(tile, transform)?;
        let (width, height) = (f64::from(width), f64::from(height));
        // Scale so the tile exactly covers the pixmap, so tiles repeat without seams.
        let scale = Affine::scale_non_uniform(width / tile.width(), height / tile.height());
        let pixel_transform = Affine::translate(tile.origin().to_vec2()) * scale.inverse();
        let (width, height) = (width as u32, height as u32);

        let key = (pattern.id(), width, height);
        if let Some((pixmap, used)) = self.pattern_cache.get_mut(&key) {
            *used = self.frame;
            return Some((pixmap.clone(), pixel_transform));
        }
        let mut painter = TinySkiaScenePainter::new(width, height);
        pattern.scene().replay(
            &mut painter,
            scale * Affine::translate(-tile.origin().to_vec2()),
        );
        while painter.layers.len() > 1 {
            painter.pop_layer();
        }
        let pixmap = Arc::new(painter.layers.swap_remove(0).pixmap);
        self.pattern_cache.insert(key, (pixmap.clone(), self.frame));
        Some((pixmap, pixel_transform))
    }

    /// Builds a tiny-skia paint for `brush` and passes it, along with the current target pixmap,
    /// to `draw`. `transform` is the local transform of the shape being drawn.
    fn with_paint(
        &mut self,
        brush: PaintRef<'_>,
        brush_alpha: f32,
        transform: Affine,
        brush_transform: Option<Affine>,
        anti_aliasing: AntiAliasing,
        draw: impl FnOnce(&mut Pixmap, &Paint<'_>),
    ) {
        let brush_affine = brush_transform.unwrap_or(Affine::IDENTITY);
        let brush_transform = skia_transform(brush_affine);
        let image;
        let shader = match brush {
            AnyPaint::Solid(color) => Shader::SolidColor(to_skia_color(color, brush_alpha)),
            AnyPaint::Gradient(gradient) => {
                match gradient_shader(gradient, brush_alpha, brush_transform) {
                    Some(shader) => shader,
                    None => return,
                }
            }
            AnyPaint::Image(brush) => {
                image = match self.image_pixmap(brush.image) {
                    Some(image) => image,
                    None => return,
                };
                image_shader(&image, &brush, brush_alpha, brush_transform)
            }
            AnyPaint::Pattern(pattern) => {
                let pixel_transform;
                (image, pixel_transform) =
                    match self.pattern_pixmap(pattern, transform * brush_affine) {
                        Some(tile) => tile,
                        None => return,
                    };
                Pattern::new(
                    image.as_ref().as_ref(),
                    SpreadMode::Repeat,
                    FilterQuality::Bicubic,
                    brush_alpha.clamp(0.0, 1.0),
                    skia_transform(brush_affine * pixel_transform),
                )
            }
            AnyPaint::Resource(_) | AnyPaint::Custom(_) => return,
        };
        let paint = Paint {
            shader,
            anti_alias: anti_aliasing.is_enabled(),
            ..Default::default()
        };
        draw(self.top(), &paint);
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_path(
        &mut self,
        fill: Fill,
        transform: Affine,
        brush: PaintRef<'_>,
        brush_alpha: f32,
        brush_transform: Option<Affine>,
        path: &Path,
        anti_aliasing: AntiAliasing,
    ) {
        let local = self.local(transform);
        let transform = skia_transform(local);
        self.with_paint(
            brush,
            brush_alpha,
            local,
            brush_transform,
            anti_aliasing,
            |pixmap, paint| {
                pixmap.fill_path(path, paint, fill_rule(fill), transform, None);
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn stroke_path(
        &mut self,
        style: &Stroke,
        transform: Affine,
        brush: PaintRef<'_>,
        brush_alpha: f32,
        brush_transform: Option<Affine>,
        path: &Path,
        anti_aliasing: AntiAliasing,
    ) {
        if style.width <= 0.0 {
            return;
        }
        let stroke = to_skia_stroke(style);
        let local = self.local(transform);
        let transform = skia_transform(local);
        self.with_paint(
            brush,
            brush_alpha,
            local,
            brush_transform,
            anti_aliasing,
            |pixmap, paint| {
                pixmap.stroke_path(path, paint, &stroke, transform, None);
            },
        );
    }

    fn glyph_path(
        &mut self,
        font: &FontData,
        font_size: f32,
        coords: &[NormalizedCoord],
        glyph_id: u32,
    ) -> Option<Path> {
        let key = GlyphKey {
            font_id: font.data.id(),
            font_index: font.index,
            glyph_id,
            size_bits: font_size.to_bits(),
            coords: coords.to_vec(),
        };
        let frame = self.frame;
        let (path, used) = self.glyph_cache.entry(key).or_insert_with(|| {
            let path = (|| {
                let font_ref = skrifa::FontRef::from_index(font.data.data(), font.index).ok()?;
                let outline = font_ref.outline_glyphs().get(GlyphId::new(glyph_id))?;
                let coords: Vec<F2Dot14> = coords.iter().map(|c| F2Dot14::from_bits(*c)).collect();
                let settings =
                    DrawSettings::unhinted(Size::new(font_size), LocationRef::new(&coords));
                let mut pen = SkiaPen(PathBuilder::new());
                outline.draw(settings, &mut pen).ok()?;
                pen.0.finish()
            })();
            (path, frame)
        });
        *used = frame;
        path.clone()
    }
}

impl RenderContext for TinySkiaScenePainter {}

impl PaintScene for TinySkiaScenePainter {
    fn reset(&mut self) {
        self.frame += 1;
        let frame = self.frame;
        self.image_cache
            .retain(|_, (_, used)| frame - *used <= CACHE_FRAMES);
        self.pattern_cache
            .retain(|_, (_, used)| frame - *used <= CACHE_FRAMES);
        self.glyph_cache
            .retain(|_, (_, used)| frame - *used <= CACHE_FRAMES);
        while self.layers.len() > 1 {
            let layer = self.layers.pop().unwrap();
            self.recycle(layer.pixmap);
        }
        if self.layers.is_empty() {
            let rect = self.full_rect();
            let pixmap = self.take_pixmap(rect.width(), rect.height());
            self.layers.push(Layer {
                pixmap,
                rect,
                clip: None,
                region: rect,
                empty: false,
                space: Affine::IDENTITY,
                to_parent: None,
                kind: LayerKind::Root,
            });
        } else {
            self.layers[0].pixmap.fill(tiny_skia::Color::TRANSPARENT);
        }
    }

    fn push_layer(
        &mut self,
        fill: Fill,
        blend: impl Into<BlendMode>,
        alpha: f32,
        transform: Affine,
        clip: &impl Shape,
        filter: Option<Arc<Filter>>,
        _backdrop_filter: Option<Arc<Filter>>,
    ) {
        let kind = LayerKind::Group {
            blend: to_skia_blend(blend.into()),
            alpha,
            filter: filter.map(|filter| (filter, transform)),
        };
        self.push(fill, transform, clip, kind);
    }

    fn push_clip_layer(&mut self, fill: Fill, transform: Affine, clip: &impl Shape) {
        self.push(fill, transform, clip, LayerKind::Clip);
    }

    fn push_mask_layer(
        &mut self,
        fill: Fill,
        mode: MaskMode,
        transform: Affine,
        clip: &impl Shape,
    ) {
        self.push(fill, transform, clip, LayerKind::Mask(mode));
    }

    fn pop_layer(&mut self) {
        if self.layers.len() <= 1 {
            return;
        }
        let mut layer = self.layers.pop().unwrap();
        if layer.empty {
            self.recycle(layer.pixmap);
            return;
        }
        let parent = self.layers.last_mut().unwrap();
        let (dx, dy) = (
            layer.rect.x() - parent.rect.x(),
            layer.rect.y() - parent.rect.y(),
        );
        match layer.kind {
            LayerKind::Root => unreachable!(),
            LayerKind::Clip => {
                if let Some(clip) = &layer.clip {
                    layer.pixmap.apply_mask(clip);
                }
                parent.pixmap.draw_pixmap(
                    dx,
                    dy,
                    layer.pixmap.as_ref(),
                    &PixmapPaint::default(),
                    Transform::identity(),
                    None,
                );
            }
            LayerKind::Group {
                blend,
                alpha,
                ref filter,
            } => {
                if let Some((filter, transform)) = filter {
                    let local = Affine::translate((-layer.rect.x() as f64, -layer.rect.y() as f64))
                        * *transform;
                    filter::apply(filter, local, &mut layer.pixmap);
                }
                let paint = PixmapPaint {
                    opacity: alpha.clamp(0.0, 1.0),
                    blend_mode: blend,
                    quality: FilterQuality::Nearest,
                };
                if let Some(rest) = layer.to_parent {
                    // The filter output is transparent outside the region, so only the region
                    // is drawn into the parent, resampled with the leftover rotation and skew.
                    if let Some(clip) = &layer.clip {
                        layer.pixmap.apply_mask(clip);
                    }
                    let (x, y) = (layer.rect.x() as f32, layer.rect.y() as f32);
                    let paint = Paint {
                        shader: Pattern::new(
                            layer.pixmap.as_ref(),
                            SpreadMode::Pad,
                            FilterQuality::Bilinear,
                            alpha.clamp(0.0, 1.0),
                            Transform::from_translate(x, y),
                        ),
                        blend_mode: blend,
                        anti_alias: true,
                        ..Default::default()
                    };
                    if let Some(region) = layer.region.translate(layer.rect.x(), layer.rect.y()) {
                        let to_parent =
                            Affine::translate((-parent.rect.x() as f64, -parent.rect.y() as f64))
                                * rest;
                        parent.pixmap.fill_path(
                            &PathBuilder::from_rect(region.to_rect()),
                            &paint,
                            FillRule::Winding,
                            skia_transform(to_parent),
                            None,
                        );
                    }
                } else if blend == tiny_skia::BlendMode::SourceOver {
                    // Source-over is linear in the source, so the clip can be applied to the
                    // layer itself. Other blend modes must leave the parent untouched outside
                    // the clip, which needs a parent-sized mask.
                    if let Some(clip) = &layer.clip {
                        layer.pixmap.apply_mask(clip);
                    }
                    parent.pixmap.draw_pixmap(
                        dx,
                        dy,
                        layer.pixmap.as_ref(),
                        &paint,
                        Transform::identity(),
                        None,
                    );
                } else {
                    let mask = expand_mask(layer.clip.as_ref(), layer.rect, parent.rect);
                    parent.pixmap.draw_pixmap(
                        dx,
                        dy,
                        layer.pixmap.as_ref(),
                        &paint,
                        Transform::identity(),
                        Some(&mask),
                    );
                }
            }
            LayerKind::Mask(mode) => {
                let mask_type = match mode {
                    MaskMode::Alpha => MaskType::Alpha,
                    MaskMode::Luminance => MaskType::Luminance,
                };
                let mut mask = Mask::from_pixmap(layer.pixmap.as_ref(), mask_type);
                if let Some(clip) = &layer.clip {
                    for (m, c) in mask.data_mut().iter_mut().zip(clip.data()) {
                        *m = ((*m as u16 * *c as u16 + 127) / 255) as u8;
                    }
                }
                parent.pixmap.apply_mask(&mask);
            }
        }
        self.recycle(layer.pixmap);
    }

    fn stroke<'a>(
        &mut self,
        style: &Stroke,
        transform: Affine,
        brush: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        anti_aliasing: AntiAliasing,
    ) {
        let Some(path) = to_path(shape) else { return };
        self.stroke_path(
            style,
            transform,
            brush.into(),
            1.0,
            brush_transform,
            &path,
            anti_aliasing,
        );
    }

    fn fill<'a>(
        &mut self,
        style: Fill,
        transform: Affine,
        brush: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        anti_aliasing: AntiAliasing,
    ) {
        let Some(path) = to_path(shape) else { return };
        self.fill_path(
            style,
            transform,
            brush.into(),
            1.0,
            brush_transform,
            &path,
            anti_aliasing,
        );
    }

    fn draw_glyphs<'a, 's: 'a>(
        &'s mut self,
        font: &'a FontData,
        font_size: f32,
        _pixel_snap: GlyphPixelSnap,
        normalized_coords: &'a [NormalizedCoord],
        _embolden: Vec2,
        style: impl Into<StyleRef<'a>>,
        brush: impl Into<PaintRef<'a>>,
        brush_alpha: f32,
        transform: Affine,
        glyph_transform: Option<Affine>,
        glyphs: impl Iterator<Item = Glyph> + Clone,
        anti_aliasing: AntiAliasing,
    ) {
        let style = style.into();
        let brush = brush.into();
        let glyph_transform = glyph_transform.unwrap_or(Affine::IDENTITY);
        // Glyph outlines are merged into a single path so the run is rasterized in one pass.
        let mut run = PathBuilder::new();
        for glyph in glyphs {
            let Some(path) = self.glyph_path(font, font_size, normalized_coords, glyph.id) else {
                continue;
            };
            let glyph_transform =
                Affine::translate((glyph.x as f64, glyph.y as f64)) * glyph_transform;
            if let Some(path) = path.transform(skia_transform(glyph_transform)) {
                run.push_path(&path);
            }
        }
        let Some(path) = run.finish() else { return };
        match style {
            StyleRef::Fill(fill) => self.fill_path(
                fill,
                transform,
                brush,
                brush_alpha,
                None,
                &path,
                anti_aliasing,
            ),
            StyleRef::Stroke(stroke) => self.stroke_path(
                stroke,
                transform,
                brush,
                brush_alpha,
                None,
                &path,
                anti_aliasing,
            ),
        }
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
        let geometry = BoxShadowGeometry::new(box_shape, offset, spread, std_dev, kind);
        if geometry.std_dev <= 0.0 {
            geometry.draw_unblurred(self, transform, color);
            return;
        }
        let transform = self.space() * transform;

        // The shape to blur. For inset shadows, the box (grown so that its outer edge is
        // never reached by the blur) with the shadow's hole cut out of it.
        let path = if geometry.is_inset() {
            let outer = geometry
                .box_shape
                .bounding_box()
                .union(geometry.shadow.bounding_box())
                .inflate(3.0 * geometry.std_dev + 1.0, 3.0 * geometry.std_dev + 1.0);
            let mut path = outer.to_path(TOLERANCE);
            path.extend(geometry.shadow.to_path(TOLERANCE).reverse_subpaths());
            path
        } else {
            geometry.shadow.to_path(TOLERANCE)
        };
        let Some(path) = to_path(&path) else { return };

        // Blur only the area the shadow can reach.
        let (sx, sy) = transform_scale(transform);
        let reach = 3.0 * geometry.std_dev * sx.max(sy) + 2.0;
        let b = path.bounds();
        let bbox = transform_bbox(
            transform,
            kurbo::Rect::new(
                b.left() as f64,
                b.top() as f64,
                b.right() as f64,
                b.bottom() as f64,
            ),
        )
        .inflate(reach, reach);
        // Render the shadow wherever the blur can carry it into the top layer, so the blur
        // sees the shape beyond the layer's edges.
        let top = self.top_rect();
        let margin = reach.ceil() as i32;
        let Some(area) = IntRect::from_ltrb(
            top.left().saturating_sub(margin),
            top.top().saturating_sub(margin),
            top.right().saturating_add(margin),
            top.bottom().saturating_add(margin),
        ) else {
            return;
        };
        let Some(rect) = round_out_within(bbox, area) else {
            return;
        };
        let Some(visible) = rect.intersect(&top) else {
            return;
        };

        // Large blurs are smooth, so render and blur them at a lower resolution (keeping at
        // least 16 low-resolution pixels per standard deviation) and scale the result up.
        let (std_x, std_y) = (geometry.std_dev * sx, geometry.std_dev * sy);
        let scale = (std_x.min(std_y) / 16.0).floor().max(1.0);
        let (w, h) = (
            (rect.width() as f64 / scale).ceil() as u32,
            (rect.height() as f64 / scale).ceil() as u32,
        );
        let to_low_res = Affine::scale(1.0 / scale)
            * Affine::translate((-rect.x() as f64, -rect.y() as f64))
            * transform;

        let mut low_res = self.take_pixmap(w, h);
        let paint = Paint {
            shader: Shader::SolidColor(to_skia_color(color, 1.0)),
            anti_alias: true,
            ..Default::default()
        };
        low_res.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            skia_transform(to_low_res),
            None,
        );
        filter::blur(&mut low_res, std_x / scale, std_y / scale);

        // Only the visible part of the blurred shadow is drawn.
        let mut shadow = self.take_pixmap(visible.width(), visible.height());
        shadow.draw_pixmap(
            0,
            0,
            low_res.as_ref(),
            &PixmapPaint {
                quality: if scale > 1.0 {
                    FilterQuality::Bilinear
                } else {
                    FilterQuality::Nearest
                },
                ..Default::default()
            },
            Transform::from_row(
                scale as f32,
                0.0,
                0.0,
                scale as f32,
                (rect.x() - visible.x()) as f32,
                (rect.y() - visible.y()) as f32,
            ),
            None,
        );
        self.recycle(low_res);
        if geometry.needs_clip() {
            let offset = Affine::translate((-visible.x() as f64, -visible.y() as f64));
            shadow.apply_mask(&shape_mask(
                Fill::NonZero,
                offset * transform,
                &geometry.area,
                visible,
            ));
        }
        let (dx, dy) = (visible.x() - top.x(), visible.y() - top.y());
        self.top().draw_pixmap(
            dx,
            dy,
            shadow.as_ref(),
            &PixmapPaint::default(),
            Transform::identity(),
            None,
        );
        self.recycle(shadow);
    }
}

struct SkiaPen(PathBuilder);

impl OutlinePen for SkiaPen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to(x, -y);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.line_to(x, -y);
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.0.quad_to(cx0, -cy0, x, -y);
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.0.cubic_to(cx0, -cy0, cx1, -cy1, x, -y);
    }
    fn close(&mut self) {
        self.0.close();
    }
}

/// The smallest pixel rect containing the part of `rect` inside `bounds`, or `None` if they
/// don't intersect. NaN edges are treated as unbounded.
fn round_out_within(rect: kurbo::Rect, bounds: IntRect) -> Option<IntRect> {
    let clamp = |v: f64, min: i32, max: i32, default: i32| {
        if v.is_nan() {
            default
        } else {
            v.clamp(min as f64, max as f64) as i32
        }
    };
    let (l, t, r, b) = (bounds.left(), bounds.top(), bounds.right(), bounds.bottom());
    IntRect::from_ltrb(
        clamp(rect.x0.floor(), l, r, l),
        clamp(rect.y0.floor(), t, b, t),
        clamp(rect.x1.ceil(), l, r, r),
        clamp(rect.y1.ceil(), t, b, b),
    )
}

/// The bounding box of `rect` under `transform`. Axis-aligned transforms are applied per axis, so
/// infinite rects stay infinite instead of becoming NaN.
fn transform_bbox(transform: Affine, rect: kurbo::Rect) -> kurbo::Rect {
    if !is_axis_aligned(transform) {
        return transform.transform_rect_bbox(rect);
    }
    let [a, _, _, d, e, f] = transform.as_coeffs();
    kurbo::Rect::new(
        a * rect.x0 + e,
        d * rect.y0 + f,
        a * rect.x1 + e,
        d * rect.y1 + f,
    )
    .abs()
}

fn is_pixel_aligned(rect: kurbo::Rect) -> bool {
    const EPSILON: f64 = 1.0 / 256.0;
    [rect.x0, rect.y0, rect.x1, rect.y1]
        .iter()
        .all(|v| v.is_infinite() || (v - v.round()).abs() < EPSILON)
}

/// Rasterizes `shape` into a coverage mask the size of `rect`. `transform` maps the shape into
/// the mask's space.
fn shape_mask(fill: Fill, transform: Affine, shape: &impl Shape, rect: IntRect) -> Mask {
    let mut mask = Mask::new(rect.width(), rect.height()).unwrap();
    if let Some(path) = to_path(shape) {
        mask.fill_path(&path, fill_rule(fill), true, skia_transform(transform));
    }
    mask
}

/// Places a layer's clip mask (`None` meaning full coverage of `rect`) into a mask covering
/// `parent`. The parts of `rect` outside `parent` are dropped.
fn expand_mask(clip: Option<&Mask>, rect: IntRect, parent: IntRect) -> Mask {
    let mut mask = Mask::new(parent.width(), parent.height()).unwrap();
    let Some(overlap) = rect.intersect(&parent) else {
        return mask;
    };
    let (sx, sy) = (
        (overlap.x() - rect.x()) as usize,
        (overlap.y() - rect.y()) as usize,
    );
    let (dx, dy) = (
        (overlap.x() - parent.x()) as usize,
        (overlap.y() - parent.y()) as usize,
    );
    let (w, ow, pw) = (
        rect.width() as usize,
        overlap.width() as usize,
        parent.width() as usize,
    );
    let data = mask.data_mut();
    for y in 0..overlap.height() as usize {
        let row = &mut data[(dy + y) * pw + dx..][..ow];
        match clip {
            Some(clip) => row.copy_from_slice(&clip.data()[(sy + y) * w + sx..][..ow]),
            None => row.fill(255),
        }
    }
    mask
}

fn is_axis_aligned(transform: Affine) -> bool {
    let [_, b, c, _, _, _] = transform.as_coeffs();
    b == 0.0 && c == 0.0
}

/// The rotation and skew left after dividing `transform`'s scale out of its columns, or `None`
/// if it neither rotates nor skews (or is degenerate).
fn rotation_and_skew(transform: Affine) -> Option<Affine> {
    if is_axis_aligned(transform) {
        return None;
    }
    let [a, b, c, d, _, _] = transform.as_coeffs();
    let (sx, sy) = transform_scale(transform);
    let rest = Affine::new([a / sx, b / sx, c / sy, d / sy, 0.0, 0.0]);
    (rest.determinant().abs() > 1e-6 && rest.as_coeffs().iter().all(|v| v.is_finite()))
        .then_some(rest)
}

pub(crate) fn transform_scale(transform: Affine) -> (f64, f64) {
    let [a, b, c, d, _, _] = transform.as_coeffs();
    (a.hypot(b), c.hypot(d))
}

pub(crate) fn skia_transform(affine: Affine) -> Transform {
    let [a, b, c, d, e, f] = affine.as_coeffs();
    Transform::from_row(a as f32, b as f32, c as f32, d as f32, e as f32, f as f32)
}

fn fill_rule(fill: Fill) -> FillRule {
    match fill {
        Fill::NonZero => FillRule::Winding,
        Fill::EvenOdd => FillRule::EvenOdd,
    }
}

pub(crate) fn to_skia_color(
    color: peniko::color::AlphaColor<Srgb>,
    alpha: f32,
) -> tiny_skia::Color {
    let [r, g, b, a] = color.components;
    tiny_skia::Color::from_rgba(
        r.clamp(0.0, 1.0),
        g.clamp(0.0, 1.0),
        b.clamp(0.0, 1.0),
        (a * alpha).clamp(0.0, 1.0),
    )
    .unwrap_or(tiny_skia::Color::TRANSPARENT)
}

fn to_path(shape: &impl Shape) -> Option<Path> {
    let mut pb = PathBuilder::new();
    for el in shape.path_elements(TOLERANCE) {
        match el {
            PathEl::MoveTo(p) => pb.move_to(p.x as f32, p.y as f32),
            PathEl::LineTo(p) => pb.line_to(p.x as f32, p.y as f32),
            PathEl::QuadTo(p1, p2) => {
                pb.quad_to(p1.x as f32, p1.y as f32, p2.x as f32, p2.y as f32)
            }
            PathEl::CurveTo(p1, p2, p3) => pb.cubic_to(
                p1.x as f32,
                p1.y as f32,
                p2.x as f32,
                p2.y as f32,
                p3.x as f32,
                p3.y as f32,
            ),
            PathEl::ClosePath => pb.close(),
        }
    }
    pb.finish()
}

/// tiny-skia has a single cap for both ends, so `end_cap` is ignored and `start_cap` is used at
/// both ends.
fn to_skia_stroke(style: &Stroke) -> tiny_skia::Stroke {
    let cap = match style.start_cap {
        kurbo::Cap::Butt => tiny_skia::LineCap::Butt,
        kurbo::Cap::Square => tiny_skia::LineCap::Square,
        kurbo::Cap::Round => tiny_skia::LineCap::Round,
    };
    let join = match style.join {
        kurbo::Join::Bevel => tiny_skia::LineJoin::Bevel,
        kurbo::Join::Miter => tiny_skia::LineJoin::Miter,
        kurbo::Join::Round => tiny_skia::LineJoin::Round,
    };
    let dash = if style.dash_pattern.is_empty() {
        None
    } else {
        let mut array: Vec<f32> = style.dash_pattern.iter().map(|d| *d as f32).collect();
        if array.len() % 2 == 1 {
            array.extend_from_within(..);
        }
        tiny_skia::StrokeDash::new(array, style.dash_offset as f32)
    };
    tiny_skia::Stroke {
        width: style.width as f32,
        miter_limit: style.miter_limit as f32,
        line_cap: cap,
        line_join: join,
        dash,
    }
}

fn spread_mode(extend: Extend) -> SpreadMode {
    match extend {
        Extend::Pad => SpreadMode::Pad,
        Extend::Repeat => SpreadMode::Repeat,
        Extend::Reflect => SpreadMode::Reflect,
    }
}

fn gradient_shader(
    gradient: &Gradient,
    alpha: f32,
    transform: Transform,
) -> Option<Shader<'static>> {
    match gradient.stops.len() {
        0 => return None,
        1 => return Some(Shader::SolidColor(stops_color(&gradient.stops[0], alpha))),
        _ => {}
    }
    let stops = if gradient.interpolation_cs == ColorSpaceTag::Srgb
        && gradient.interpolation_alpha_space == InterpolationAlphaSpace::Unpremultiplied
    {
        gradient
            .stops
            .iter()
            .map(|stop| GradientStop::new(stop.offset, stops_color(stop, alpha)))
            .collect()
    } else {
        // tiny-skia interpolates unpremultiplied sRGB, so approximate other interpolation spaces
        // with intermediate stops.
        const TOLERANCE: f32 = 0.01;
        let (cs, hue) = (gradient.interpolation_cs, gradient.hue_direction);
        let mut stops = vec![GradientStop::new(
            gradient.stops[0].offset,
            stops_color(&gradient.stops[0], alpha),
        )];
        for pair in gradient.stops.windows(2) {
            let (from, to) = (&pair[0], &pair[1]);
            let mut push = |t: f32, color: AlphaColor<Srgb>| {
                let offset = from.offset + (to.offset - from.offset) * t;
                stops.push(GradientStop::new(offset, to_skia_color(color, alpha)));
            };
            // The stops are interpolated unpremultiplied, which only matches premultiplied
            // interpolation where alpha is constant.
            if gradient.interpolation_alpha_space == InterpolationAlphaSpace::Premultiplied
                && from.color.components[3] != to.color.components[3]
            {
                const STEPS: usize = 16;
                let interpolator = from.color.interpolate(to.color, cs, hue);
                for step in 1..=STEPS {
                    let t = step as f32 / STEPS as f32;
                    push(t, interpolator.eval(t).to_alpha_color());
                }
            } else {
                for (t, color) in
                    color::gradient_unpremultiplied(from.color, to.color, cs, hue, TOLERANCE)
                        .skip(1)
                {
                    push(t, color);
                }
            }
        }
        stops
    };
    let mode = spread_mode(gradient.extend);
    let point = |p: Point| tiny_skia::Point::from_xy(p.x as f32, p.y as f32);
    match gradient.kind {
        GradientKind::Linear(pos) => {
            LinearGradient::new(point(pos.start), point(pos.end), stops, mode, transform)
        }
        GradientKind::Radial(pos) => RadialGradient::new(
            point(pos.start_center),
            pos.start_radius,
            point(pos.end_center),
            pos.end_radius,
            stops,
            mode,
            transform,
        ),
        GradientKind::Sweep(pos) => SweepGradient::new(
            point(pos.center),
            pos.start_angle.to_degrees(),
            pos.end_angle.to_degrees(),
            stops,
            mode,
            transform,
        ),
    }
}

fn stops_color(stop: &peniko::ColorStop, alpha: f32) -> tiny_skia::Color {
    to_skia_color(stop.color.to_alpha_color::<Srgb>(), alpha)
}

fn image_shader<'a>(
    image: &'a Pixmap,
    brush: &ImageBrushRef<'_>,
    alpha: f32,
    transform: Transform,
) -> Shader<'a> {
    let quality = match brush.sampler.quality {
        ImageQuality::Low => FilterQuality::Nearest,
        ImageQuality::Medium => FilterQuality::Bilinear,
        ImageQuality::High => FilterQuality::Bicubic,
    };
    // tiny-skia has a single spread mode for both axes, so `y_extend` is ignored.
    Pattern::new(
        image.as_ref(),
        spread_mode(brush.sampler.x_extend),
        quality,
        (brush.sampler.alpha * alpha).clamp(0.0, 1.0),
        transform,
    )
}

fn image_to_pixmap(image: &ImageData) -> Option<Pixmap> {
    let mut pixmap = Pixmap::new(image.width, image.height)?;
    let src = image.data.data();
    let len = image.width as usize * image.height as usize * 4;
    if src.len() < len {
        return None;
    }
    let premultiplied = matches!(image.alpha_type, ImageAlphaType::AlphaPremultiplied);
    let src = src[..len].as_chunks::<4>().0;
    for (dst, src) in pixmap.data_mut().as_chunks_mut::<4>().0.iter_mut().zip(src) {
        let [r, g, b, a] = match image.format {
            ImageFormat::Bgra8 => [src[2], src[1], src[0], src[3]],
            _ => [src[0], src[1], src[2], src[3]],
        };
        if premultiplied {
            dst.copy_from_slice(&[r.min(a), g.min(a), b.min(a), a]);
        } else {
            let premul = |c: u8| ((c as u16 * a as u16 + 127) / 255) as u8;
            dst.copy_from_slice(&[premul(r), premul(g), premul(b), a]);
        }
    }
    Some(pixmap)
}

pub(crate) fn to_skia_blend(blend: BlendMode) -> tiny_skia::BlendMode {
    use tiny_skia::BlendMode as B;
    #[allow(deprecated)]
    match blend.mix {
        Mix::Normal => {}
        Mix::Multiply => return B::Multiply,
        Mix::Screen => return B::Screen,
        Mix::Overlay => return B::Overlay,
        Mix::Darken => return B::Darken,
        Mix::Lighten => return B::Lighten,
        Mix::ColorDodge => return B::ColorDodge,
        Mix::ColorBurn => return B::ColorBurn,
        Mix::HardLight => return B::HardLight,
        Mix::SoftLight => return B::SoftLight,
        Mix::Difference => return B::Difference,
        Mix::Exclusion => return B::Exclusion,
        Mix::Hue => return B::Hue,
        Mix::Saturation => return B::Saturation,
        Mix::Color => return B::Color,
        Mix::Luminosity => return B::Luminosity,
    }
    match blend.compose {
        Compose::Clear => B::Clear,
        Compose::Copy => B::Source,
        Compose::Dest => B::Destination,
        Compose::SrcOver => B::SourceOver,
        Compose::DestOver => B::DestinationOver,
        Compose::SrcIn => B::SourceIn,
        Compose::DestIn => B::DestinationIn,
        Compose::SrcOut => B::SourceOut,
        Compose::DestOut => B::DestinationOut,
        Compose::SrcAtop => B::SourceAtop,
        Compose::DestAtop => B::DestinationAtop,
        Compose::Xor => B::Xor,
        Compose::Plus => B::Plus,
        Compose::PlusLighter => B::Plus,
    }
}
