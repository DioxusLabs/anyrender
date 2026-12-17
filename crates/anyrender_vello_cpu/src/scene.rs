use std::collections::HashMap;
use std::sync::Arc;

use anyrender::{
    AntiAliasing, Filter, GlyphPixelSnap, MaskMode, NormalizedCoord, Paint, PaintRef, PaintScene,
    RenderContext,
};
use glifo::FontEmbolden;
use kurbo::{Affine, Diagonal2, Rect, Shape, Stroke};
use peniko::{BlendMode, Color, Compose, Fill, FontData, ImageBrush, Mix, StyleRef};
use vello_common::paint::ImageSource;
use vello_cpu::{PaintType, Pixmap};

use crate::image_cache::{ImageCache, ImageCacheConfig};

const DEFAULT_TOLERANCE: f64 = 0.1;

fn multiply_paint_alpha(paint: PaintType, alpha: f32) -> PaintType {
    if alpha == 1.0 {
        return paint;
    }
    match paint {
        PaintType::Solid(color) => PaintType::Solid(color.multiply_alpha(alpha)),
        PaintType::Gradient(gradient) => PaintType::Gradient(gradient.multiply_alpha(alpha)),
        PaintType::Image(image) => PaintType::Image(image.multiply_alpha(alpha)),
    }
}

/// Rasterized pattern tiles are evicted after going unused for this many frames.
const PATTERN_CACHE_FRAMES: u64 = 2;

/// Whether a glyph run drawn with the given transforms can use Vello's glyph atlas cache.
///
/// Vello only supports caching glyphs that are drawn upright with a uniform scale. It checks
/// this itself when inserting a glyph into the atlas, but not when looking one up, so a skewed
/// (e.g. synthetic italic) or rotated run would otherwise be drawn using upright cached glyphs.
fn supports_glyph_caching(transform: Affine, glyph_transform: Option<Affine>) -> bool {
    let [a, b, c, d, _, _] = (transform * glyph_transform.unwrap_or_default()).as_coeffs();
    b == 0.0 && c == 0.0 && a == d && a > 0.0
}

/// Snaps glyph origins to the horizontal subpixel grid of the platform's native text renderer.
///
/// CoreGraphics (and so Safari and other native Apple text) floors each glyph origin's device x
/// to a grid that depends on the device font size: 1/4px at 9-11ppem, 1/3px at 12-16ppem, 1/2px
/// at 17-33ppem and whole pixels from 34ppem. Vello positions glyphs continuously, so without
/// this, stems land up to 1/2px away from native ones. Elsewhere, x is rounded to the nearest
/// 1/4px, as Skia does for horizontal text (and so Chrome off Apple). On Apple, CoreGraphics
/// also floors the device y of the baseline to a whole pixel (y up, so the baseline moves down
/// in Vello's y-down device space). Elsewhere, the device y of the baseline is rounded to the
/// nearest whole pixel, as Skia's baseline snapping does, so that every line of text has the
/// same vertical sub-pixel position and cached glyph images can be reused between lines.
///
/// CoreGraphics font smoothing also dilates glyphs upwards only: stems grow by the same amount
/// on both sides in x, but the bottom edge stays on the baseline and the top grows by twice
/// that. Vello's embolden grows both sides in y, so emboldened glyphs are raised by the
/// vertical embolden amount, which keeps baselines and other bottom edges as crisp as native.
#[derive(Clone, Copy)]
pub(crate) struct GlyphOriginSnap {
    scale_x: f64,
    offset_x: f64,
    positions_per_px: f64,
    /// Skia rounds to the nearest grid position; CoreGraphics floors.
    round_x: f64,
    /// The transform's y scale and offset when device y is snapped.
    snap_y: Option<(f64, f64)>,
    /// Skia rounds the baseline to the nearest pixel; CoreGraphics moves it down to the next.
    round_y: bool,
    lift_y: f64,
}

impl GlyphOriginSnap {
    pub(crate) fn new(
        transform: Affine,
        font_size: f32,
        embolden: kurbo::Vec2,
        pixel_snap: GlyphPixelSnap,
    ) -> Option<Self> {
        let snap = if cfg!(any(target_os = "macos", target_os = "ios")) {
            Self::core_graphics(transform, font_size, embolden)
        } else {
            Self::skia(transform)
        }?;
        Some(Self {
            snap_y: snap.snap_y.filter(|_| pixel_snap.snaps_baseline()),
            ..snap
        })
    }

    fn skia(transform: Affine) -> Option<Self> {
        let [a, b, c, d, e, f] = transform.as_coeffs();
        if b != 0.0 || c != 0.0 || a <= 0.0 {
            return None;
        }
        Some(Self {
            scale_x: a,
            offset_x: e,
            positions_per_px: 4.0,
            round_x: 0.5,
            snap_y: (d != 0.0 && d.is_finite()).then_some((d, f)),
            round_y: true,
            lift_y: 0.0,
        })
    }

    fn core_graphics(transform: Affine, font_size: f32, embolden: kurbo::Vec2) -> Option<Self> {
        let [a, b, c, d, e, f] = transform.as_coeffs();
        let ppem = font_size as f64 * d.abs();
        if b != 0.0 || c != 0.0 || a <= 0.0 || !ppem.is_finite() || ppem <= 0.0 {
            return None;
        }
        Some(Self {
            scale_x: a,
            offset_x: e,
            // CoreGraphics' grid gets coarser as glyphs grow: n = ceil(100 / (3 * ppem)), at most 5.
            positions_per_px: (100.0 / (3.0 * ppem)).ceil().min(5.0),
            round_x: 0.0,
            snap_y: Some((d, f)),
            round_y: false,
            // glifo scales the embolden amount with the transform, so it is in user units.
            lift_y: embolden.y * d.signum(),
        })
    }

    pub(crate) fn x(self, x: f32) -> f32 {
        let device_x = self.scale_x * x as f64 + self.offset_x;
        let snapped =
            (device_x * self.positions_per_px + self.round_x).floor() / self.positions_per_px;
        ((snapped - self.offset_x) / self.scale_x) as f32
    }

    pub(crate) fn y(self, y: f32) -> f32 {
        let mut y = y as f64;
        if let Some((scale_y, offset_y)) = self.snap_y {
            let device_y = scale_y * y + offset_y;
            let snapped = if self.round_y {
                (device_y + 0.5).floor()
            } else {
                // CoreGraphics tolerates about 1/1000 device px before moving to the next pixel.
                (device_y - 1.0 / 1024.0).ceil()
            };
            y = (snapped - offset_y) / scale_y;
        }
        (y - self.lift_y) as f32
    }
}

#[derive(Clone, Copy)]
enum ClipKind {
    /// A rectangle on Vello's clip stack, with the transform it was pushed with.
    Rect(Rect, Affine),
    /// An isolated clip layer.
    Path,
}

enum LayerKind {
    Layer,
    Clip(ClipKind),
    /// A filter layer, with the number of clip layers pushed around it in
    /// place of rectangle clips, and its filter region (with the transform it
    /// was pushed with), which is on Vello's clip stack inside the layer and
    /// is a clip layer around it.
    Filter(usize, Option<(Rect, Affine)>),
    /// An unclipped `DestIn` layer with a clip inside it.
    Mask(ClipKind),
}

pub struct VelloCpuScenePainter {
    pub(crate) render_ctx: vello_cpu::RenderContext,
    pub(crate) resources: vello_cpu::Resources,
    pub(crate) image_cache: ImageCache,
    /// Rasterized pattern tiles, by pattern id and pixel size, with the frame they were last
    /// used in.
    pattern_cache: HashMap<(u64, u16, u16), (Arc<Pixmap>, u64)>,
    frame: u64,
    layer_stack: Vec<LayerKind>,
    glyph_caching: bool,
}

impl VelloCpuScenePainter {
    pub fn new(width: u16, height: u16) -> Self {
        Self::with_image_cache_config(width, height, ImageCacheConfig::default())
    }

    /// A painter that renders on the calling thread even with the
    /// `multithreading` feature, which filters need.
    pub fn new_single_threaded(width: u16, height: u16) -> Self {
        let settings = vello_cpu::RenderSettings {
            num_threads: 0,
            ..Default::default()
        };
        Self {
            render_ctx: vello_cpu::RenderContext::new_with(width, height, settings),
            ..Self::new(width, height)
        }
    }

    pub fn with_image_cache_config(width: u16, height: u16, config: ImageCacheConfig) -> Self {
        Self {
            render_ctx: vello_cpu::RenderContext::new(width, height),
            resources: vello_cpu::Resources::new(),
            image_cache: ImageCache::new(config),
            pattern_cache: HashMap::new(),
            frame: 0,
            layer_stack: Vec::new(),
            glyph_caching: false,
        }
    }

    /// The rectangles on Vello's clip stack, with their transforms.
    fn clip_rects(&self) -> Vec<(Rect, Affine)> {
        self.layer_stack
            .iter()
            .filter_map(|kind| match kind {
                LayerKind::Clip(ClipKind::Rect(rect, transform))
                | LayerKind::Mask(ClipKind::Rect(rect, transform)) => Some((*rect, *transform)),
                LayerKind::Filter(_, region) => *region,
                _ => None,
            })
            .collect()
    }

    /// Takes the rectangle clips off Vello's clip stack, and pushes clip
    /// layers for the ones that cut into `bounds` (in device pixels), each
    /// covering only `bounds`. Returns how many layers were pushed.
    fn lift_clip_rects(&mut self, bounds: Rect) -> usize {
        let clips = self.clip_rects();
        for _ in &clips {
            self.render_ctx.pop_clip();
        }
        let mut pushed = 0;
        for (rect, transform) in clips {
            let cut = if transform.determinant() != 0.0 {
                let inverse = transform.inverse();
                let local = inverse.transform_rect_bbox(bounds);
                // A clip that contains the layer (up to rounding) is a no-op for it.
                let eps = 1e-3;
                if rect.x0 <= local.x0 + eps
                    && rect.y0 <= local.y0 + eps
                    && rect.x1 >= local.x1 - eps
                    && rect.y1 >= local.y1 - eps
                {
                    continue;
                }
                // Cut outside the layer's bounds, so the cut doesn't anti-alias the layer's edge twice.
                rect.intersect(inverse.transform_rect_bbox(bounds.inflate(2.0, 2.0)))
            } else {
                Rect::ZERO
            };
            self.render_ctx.set_transform(transform);
            self.render_ctx
                .push_clip_layer(&cut.to_path(DEFAULT_TOLERANCE));
            pushed += 1;
        }
        pushed
    }

    /// Undoes [`Self::lift_clip_rects`] once the filter layer is popped.
    fn restore_clip_rects(&mut self, pushed: usize) {
        for _ in 0..pushed {
            self.render_ctx.pop_layer();
        }
        for (rect, transform) in self.clip_rects() {
            self.render_ctx.set_transform(transform);
            self.render_ctx.push_clip_rect(&rect);
        }
    }

    /// Enable or disable caching of rasterized glyphs in Vello's glyph atlas.
    ///
    /// Defaults to `false`.
    ///
    /// Note: Vello considers atlas-backed glyph caching experimental.
    pub fn set_glyph_caching(&mut self, enabled: bool) {
        self.glyph_caching = enabled;
    }

    fn push_clip(&mut self, fill: Fill, transform: Affine, clip: &impl Shape) -> ClipKind {
        self.render_ctx.set_transform(transform);
        self.render_ctx.set_fill_rule(fill);
        if let Some(rect) = clip.as_rect() {
            self.render_ctx.push_clip_rect(&rect);
            ClipKind::Rect(rect, transform)
        } else {
            // An isolated layer (rather than `push_clip_path`) so that overlapping draws are
            // anti-aliased against the clip edge once, instead of once per draw.
            self.render_ctx
                .push_clip_layer(&clip.into_path(DEFAULT_TOLERANCE));
            ClipKind::Path
        }
    }

    fn pop_clip(&mut self, kind: ClipKind) {
        match kind {
            ClipKind::Rect(..) => self.render_ctx.pop_clip(),
            ClipKind::Path => self.render_ctx.pop_layer(),
        }
    }

    fn pop(&mut self, kind: LayerKind) {
        match kind {
            LayerKind::Layer => self.render_ctx.pop_layer(),
            LayerKind::Clip(clip) => self.pop_clip(clip),
            LayerKind::Filter(lifted, region) => {
                if region.is_some() {
                    self.render_ctx.pop_clip();
                }
                self.render_ctx.pop_layer();
                if region.is_some() {
                    self.render_ctx.pop_layer();
                }
                self.restore_clip_rects(lifted);
            }
            LayerKind::Mask(clip) => {
                self.pop_clip(clip);
                self.render_ctx.pop_layer();
            }
        }
    }

    /// Converts `paint` for a draw with `transform`, returning it with its paint transform.
    fn convert_paint(
        &mut self,
        paint: PaintRef<'_>,
        transform: Affine,
        brush_transform: Option<Affine>,
    ) -> (PaintType, Affine) {
        let brush_transform = brush_transform.unwrap_or(Affine::IDENTITY);
        let paint = match paint {
            Paint::Solid(alpha_color) => PaintType::Solid(alpha_color),
            Paint::Gradient(gradient) => PaintType::Gradient(gradient.clone()),
            Paint::Image(image) => PaintType::Image(ImageBrush {
                image: self.image_cache.get_or_register(image.image),
                sampler: image.sampler,
            }),
            Paint::Pattern(pattern) => {
                match self.pattern_pixmap(pattern, transform * brush_transform) {
                    Some((pixmap, pixel_transform)) => {
                        let paint = PaintType::Image(ImageBrush {
                            image: ImageSource::Pixmap(pixmap),
                            sampler: peniko::ImageSampler::new()
                                .with_extend(peniko::Extend::Repeat)
                                .with_quality(peniko::ImageQuality::Medium),
                        });
                        return (paint, brush_transform * pixel_transform);
                    }
                    None => PaintType::Solid(peniko::color::palette::css::TRANSPARENT),
                }
            }
            // TODO: custom paint
            Paint::Resource(_) => PaintType::Solid(peniko::color::palette::css::TRANSPARENT),
            Paint::Custom(_) => PaintType::Solid(peniko::color::palette::css::TRANSPARENT),
        };
        (paint, brush_transform)
    }

    /// Sets the paint and paint transform for a draw with `transform`.
    fn set_paint(
        &mut self,
        paint: PaintRef<'_>,
        transform: Affine,
        brush_transform: Option<Affine>,
    ) {
        let (paint, paint_transform) = self.convert_paint(paint, transform, brush_transform);
        self.render_ctx.set_paint(paint);
        self.render_ctx.set_paint_transform(paint_transform);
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
        let (width, height) = (width as u16, height as u16);

        let key = (pattern.id(), width, height);
        if let Some((pixmap, used)) = self.pattern_cache.get_mut(&key) {
            *used = self.frame;
            return Some((pixmap.clone(), pixel_transform));
        }
        let mut painter = VelloCpuScenePainter::new(width, height);
        pattern.scene().replay(
            &mut painter,
            scale * Affine::translate(-tile.origin().to_vec2()),
        );
        let pixmap = Arc::new(painter.finish());
        self.pattern_cache.insert(key, (pixmap.clone(), self.frame));
        Some((pixmap, pixel_transform))
    }

    /// Advance the image and pattern caches' frame counter and evict stale entries.
    ///
    /// Should be called once per frame, after rendering.
    pub fn maintain(&mut self) {
        self.image_cache.maintain();
        self.frame += 1;
        let frame = self.frame;
        self.pattern_cache
            .retain(|_, (_, used)| frame - *used <= PATTERN_CACHE_FRAMES);
    }

    /// Drop all cached image conversions.
    pub fn clear_image_cache(&mut self) {
        self.image_cache.clear();
        self.pattern_cache.clear();
    }

    pub fn finish(mut self) -> Pixmap {
        let mut pixmap = Pixmap::new(self.render_ctx.width(), self.render_ctx.height());
        self.render_ctx.flush();
        self.render_ctx.render(pixmap.as_mut(), &mut self.resources);
        pixmap
    }
}

impl RenderContext for VelloCpuScenePainter {}
impl PaintScene for VelloCpuScenePainter {
    fn reset(&mut self) {
        self.render_ctx.reset();
        self.layer_stack.clear();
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
        #[cfg(feature = "filters")]
        let (filter, floods, region) = match filter
            .as_deref()
            // The multi-threaded dispatcher doesn't support filters.
            .filter(|_| self.render_ctx.render_settings().num_threads == 0)
            .and_then(crate::filters::convert_filter)
        {
            Some(converted) => (
                Some(converted.filter),
                converted.floods,
                Some(converted.region),
            ),
            None => (None, false, None),
        };

        #[cfg(not(feature = "filters"))]
        let (filter, floods, region): (_, _, Option<Rect>) = {
            let _ = filter;
            (None, false, None)
        };

        let clip_bounds = clip.bounding_box();
        // Vello CPU shifts a filter layer's content into its own viewport and
        // clips the filtered result with the shifted clip stack, cutting it
        // off. So the active rectangle clips that cut into it become clip
        // layers around it.
        let lifted = if filter.is_some() {
            // The filtered output stays inside the layer's clip and filter region.
            let bounds = region.map_or(clip_bounds, |region| clip_bounds.intersect(region));
            self.lift_clip_rects(transform.transform_rect_bbox(bounds))
        } else {
            0
        };

        self.render_ctx.set_transform(transform);
        let region = region.map(|region| {
            // The filter's results are clipped to its region, by a clip layer
            // for the same reason as above.
            self.render_ctx
                .push_clip_layer(&region.to_path(DEFAULT_TOLERANCE));
            (region, transform)
        });
        self.render_ctx.set_fill_rule(fill);
        self.layer_stack.push(if filter.is_some() {
            LayerKind::Filter(lifted, region)
        } else {
            LayerKind::Layer
        });
        let clip = clip.into_path(DEFAULT_TOLERANCE);
        self.render_ctx
            .push_layer(Some(&clip), Some(blend.into()), Some(alpha), None, filter);
        if let Some((region, _)) = region {
            // The source graphic is clipped to the filter region.
            self.render_ctx.push_clip_rect(&region);
        }
        if floods {
            // Vello CPU sizes a filter's output to the painted content, so a
            // transparent fill of the layer's clip makes a flood fill all of it.
            self.render_ctx.set_paint(Color::TRANSPARENT);
            self.render_ctx.fill_path(&clip);
        }
    }

    fn push_mask_layer(
        &mut self,
        fill: Fill,
        _mode: MaskMode,
        transform: Affine,
        clip: &impl Shape,
    ) {
        // One unclipped layer, which vello_cpu bounds by the enclosing clip, so that everything
        // outside of the clip is masked out, with the mask content clipped inside it.
        // Luminance masks aren't supported yet, so they are treated as alpha masks
        self.render_ctx.push_layer(
            None,
            Some(BlendMode::new(Mix::Normal, Compose::DestIn)),
            None,
            None,
            None,
        );
        let clip = self.push_clip(fill, transform, clip);
        self.layer_stack.push(LayerKind::Mask(clip));
    }

    fn push_clip_layer(&mut self, fill: Fill, transform: Affine, clip: &impl Shape) {
        let clip = self.push_clip(fill, transform, clip);
        self.layer_stack.push(LayerKind::Clip(clip));
    }

    fn pop_layer(&mut self) {
        if let Some(kind) = self.layer_stack.pop() {
            self.pop(kind);
        }
    }

    fn stroke<'a>(
        &mut self,
        style: &Stroke,
        transform: Affine,
        paint: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
        anti_aliasing: AntiAliasing,
    ) {
        self.render_ctx
            .set_aliasing_threshold(aliasing_threshold(anti_aliasing));
        self.render_ctx.set_transform(transform);
        self.render_ctx.set_stroke(style.clone());
        self.set_paint(paint.into(), transform, brush_transform);
        self.render_ctx
            .stroke_path(&shape.into_path(DEFAULT_TOLERANCE));
        self.render_ctx.set_aliasing_threshold(None);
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
        self.render_ctx
            .set_aliasing_threshold(aliasing_threshold(anti_aliasing));
        self.render_ctx.set_transform(transform);
        self.render_ctx.set_fill_rule(style);
        self.set_paint(paint.into(), transform, brush_transform);
        if let Some(rect) = shape.as_rect() {
            self.render_ctx.fill_rect(&rect);
        } else {
            self.render_ctx
                .fill_path(&shape.into_path(DEFAULT_TOLERANCE));
        }
        self.render_ctx.set_aliasing_threshold(None);
    }

    fn draw_glyphs<'a, 's: 'a>(
        &'a mut self,
        font: &'a FontData,
        font_size: f32,
        pixel_snap: GlyphPixelSnap,
        normalized_coords: &'a [NormalizedCoord],
        embolden: kurbo::Vec2,
        style: impl Into<StyleRef<'a>>,
        paint: impl Into<PaintRef<'a>>,
        brush_alpha: f32,
        transform: Affine,
        glyph_transform: Option<Affine>,
        glyphs: impl Iterator<Item = anyrender::Glyph> + Clone,
        anti_aliasing: AntiAliasing,
    ) {
        if brush_alpha <= 0.0 || brush_alpha.is_nan() {
            return;
        }
        let brush_alpha = brush_alpha.min(1.0);
        self.render_ctx
            .set_aliasing_threshold(aliasing_threshold(anti_aliasing));
        self.render_ctx.set_transform(transform);
        let (paint, paint_transform) = self.convert_paint(paint.into(), transform, None);
        self.render_ctx
            .set_paint(multiply_paint_alpha(paint, brush_alpha));
        self.render_ctx.set_paint_transform(paint_transform);

        // glifo snaps atlas-cached and hinted glyphs to whole pixels vertically.
        let glyph_caching = anti_aliasing.is_enabled()
            && pixel_snap.snaps_baseline()
            && self.glyph_caching
            && supports_glyph_caching(transform, glyph_transform);
        let hint = pixel_snap.hints();
        let snap = GlyphOriginSnap::new(transform, font_size, embolden, pixel_snap);
        let style: StyleRef<'a> = style.into();
        match style {
            StyleRef::Fill(fill) => {
                self.render_ctx.set_fill_rule(fill);
                let _ = self
                    .render_ctx
                    .glyph_run(&mut self.resources, font)
                    .atlas_cache(glyph_caching)
                    .font_size(font_size)
                    .hint(hint)
                    .normalized_coords(normalized_coords)
                    .font_embolden(FontEmbolden::new(Diagonal2::new(embolden.x, embolden.y)))
                    .glyph_transform(glyph_transform.unwrap_or_default())
                    .fill_glyphs(glyphs.map(|g| vello_cpu::Glyph {
                        id: g.id,
                        x: snap.map_or(g.x, |snap| snap.x(g.x)),
                        y: snap.map_or(g.y, |snap| snap.y(g.y)),
                    }));
            }
            StyleRef::Stroke(stroke) => {
                self.render_ctx.set_stroke(stroke.clone());
                let _ = self
                    .render_ctx
                    .glyph_run(&mut self.resources, font)
                    .atlas_cache(glyph_caching)
                    .font_size(font_size)
                    .hint(hint)
                    .normalized_coords(normalized_coords)
                    .glyph_transform(glyph_transform.unwrap_or_default())
                    .stroke_glyphs(glyphs.map(|g| vello_cpu::Glyph {
                        id: g.id,
                        x: snap.map_or(g.x, |snap| snap.x(g.x)),
                        y: snap.map_or(g.y, |snap| snap.y(g.y)),
                    }));
            }
        }
        self.render_ctx.set_aliasing_threshold(None);
    }
    fn draw_box_shadow(
        &mut self,
        transform: Affine,
        box_shape: &anyrender::NonUniformRoundedRect,
        offset: kurbo::Vec2,
        spread: f64,
        std_dev: f64,
        color: Color,
        kind: anyrender::BoxShadowKind,
    ) {
        let geometry = anyrender::BoxShadowGeometry::new(box_shape, offset, spread, std_dev, kind);
        self.render_ctx.set_transform(transform);
        self.render_ctx.set_paint(PaintType::Solid(color));
        self.render_ctx.reset_paint_transform();
        self.render_ctx.set_fill_rule(Fill::NonZero);
        if geometry.std_dev == 0.0 {
            // A single fill, so a non-isolated clip anti-aliases the clip edge only once.
            let clip = geometry.needs_clip();
            if clip {
                self.render_ctx.push_clip_path(&geometry.area);
            }
            self.render_ctx.fill_path(&geometry.unblurred_path());
            if clip {
                self.render_ctx.pop_clip();
            }
            return;
        }
        // TODO: draw shadows with matching individual radii instead of averaging them
        self.render_ctx.fill_blurred_rounded_rect_in(
            &geometry.area,
            &geometry.shadow.rect,
            geometry.shadow.average_radius() as f32,
            geometry.std_dev as f32,
            geometry.is_inset(),
        );
    }
}

#[cfg(test)]
mod clip_rule_tests {
    use anyrender::{AntiAliasing, PaintScene, recording::Scene, render_to_buffer};
    use kurbo::{Affine, BezPath, Rect};
    use peniko::{Fill, Mix, color::palette::css::RED};

    use crate::VelloCpuImageRenderer;

    fn render_clip(fill: Fill, compositing_layer: bool, replay: bool) -> Vec<u8> {
        let path = BezPath::from_svg("M0 0H100V100H0Z M25 25H75V75H25Z").unwrap();
        let draw = |scene: &mut crate::VelloCpuScenePainter| {
            if replay {
                let mut recording = Scene::new();
                draw_clipped(&mut recording, fill, compositing_layer, &path);
                scene.append_scene(recording, Affine::IDENTITY);
            } else {
                draw_clipped(scene, fill, compositing_layer, &path);
            }
        };
        render_to_buffer::<VelloCpuImageRenderer, _>(draw, 100, 100)
    }

    fn draw_clipped(
        scene: &mut impl PaintScene,
        fill: Fill,
        compositing_layer: bool,
        path: &BezPath,
    ) {
        if compositing_layer {
            scene.push_layer(fill, Mix::Normal, 1.0, Affine::IDENTITY, path, None, None);
        } else {
            scene.push_clip_layer(fill, Affine::IDENTITY, path);
        }
        scene.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            RED,
            None,
            &Rect::new(0.0, 0.0, 100.0, 100.0),
            AntiAliasing::Enabled,
        );
        scene.pop_layer();
    }

    fn assert_pixels(compositing_layer: bool, replay: bool) {
        for fill in [Fill::NonZero, Fill::EvenOdd] {
            let buffer = render_clip(fill, compositing_layer, replay);
            let pixel = |x: usize, y: usize| &buffer[(y * 100 + x) * 4..(y * 100 + x) * 4 + 4];
            assert_eq!(pixel(10, 10), &[255, 0, 0, 255]);
            assert_eq!(
                pixel(50, 50),
                if fill == Fill::EvenOdd {
                    &[0, 0, 0, 0]
                } else {
                    &[255, 0, 0, 255]
                }
            );
        }
    }

    #[test]
    fn clip_layers_respect_fill_rule() {
        assert_pixels(false, false);
    }

    #[test]
    fn compositing_layers_respect_fill_rule() {
        assert_pixels(true, false);
    }

    #[test]
    fn overlapping_fills_in_path_clip_are_antialiased_once() {
        let render = |fills: usize| {
            render_to_buffer::<VelloCpuImageRenderer, _>(
                |scene| {
                    scene.push_clip_layer(
                        Fill::NonZero,
                        Affine::IDENTITY,
                        &kurbo::Circle::new((50.0, 50.0), 40.3),
                    );
                    for _ in 0..fills {
                        scene.fill(
                            Fill::NonZero,
                            Affine::IDENTITY,
                            RED,
                            None,
                            &Rect::new(0.0, 0.0, 100.0, 100.0),
                            AntiAliasing::Enabled,
                        );
                    }
                    scene.pop_layer();
                },
                100,
                100,
            )
        };
        let once = render(1);
        let twice = render(3);
        let edge = (50 * 100 + 90) * 4;
        assert!(once[edge + 3] > 0 && once[edge + 3] < 255);
        assert_eq!(once, twice);
    }

    #[test]
    fn rect_clips_and_fills() {
        let buffer = render_to_buffer::<VelloCpuImageRenderer, _>(
            |scene| {
                scene.push_layer(
                    Fill::NonZero,
                    Mix::Normal,
                    1.0,
                    Affine::IDENTITY,
                    &Rect::new(0.0, 0.0, 80.0, 100.0),
                    None,
                    None,
                );
                scene.push_clip_layer(
                    Fill::NonZero,
                    Affine::translate((20.0, 20.0)),
                    &Rect::new(0.0, 0.0, 80.0, 60.0),
                );
                scene.fill(
                    Fill::NonZero,
                    Affine::IDENTITY,
                    RED,
                    None,
                    &Rect::new(0.0, 0.0, 100.0, 100.0),
                    AntiAliasing::Enabled,
                );
                scene.pop_layer();
                scene.pop_layer();
                scene.fill(
                    Fill::NonZero,
                    Affine::IDENTITY,
                    RED,
                    None,
                    &Rect::new(90.0, 90.0, 100.0, 100.0),
                    AntiAliasing::Enabled,
                );
            },
            100,
            100,
        );
        let pixel = |x: usize, y: usize| &buffer[(y * 100 + x) * 4..(y * 100 + x) * 4 + 4];
        assert_eq!(pixel(50, 50), &[255, 0, 0, 255]);
        assert_eq!(pixel(10, 50), &[0, 0, 0, 0]);
        assert_eq!(pixel(50, 10), &[0, 0, 0, 0]);
        assert_eq!(pixel(50, 90), &[0, 0, 0, 0]);
        assert_eq!(pixel(85, 50), &[0, 0, 0, 0]);
        assert_eq!(pixel(95, 95), &[255, 0, 0, 255]);
    }

    #[test]
    fn scene_replay_preserves_clip_rules() {
        assert_pixels(false, true);
        assert_pixels(true, true);
    }
}

#[cfg(test)]
mod glyph_origin_snap_tests {
    use super::GlyphOriginSnap;
    use anyrender::GlyphPixelSnap;
    use kurbo::Affine;

    fn snapped_device_x(transform: Affine, font_size: f32, x: f32) -> f64 {
        let snap = GlyphOriginSnap::core_graphics(transform, font_size, kurbo::Vec2::ZERO).unwrap();
        transform.as_coeffs()[0] * snap.x(x) as f64 + transform.as_coeffs()[4]
    }

    #[test]
    fn grid_depends_on_device_ppem() {
        for (ppem, step) in [
            (8.0, 0.2),
            (11.0, 0.25),
            (12.0, 1.0 / 3.0),
            (16.0, 1.0 / 3.0),
            (17.0, 0.5),
            (33.0, 0.5),
            (34.0, 1.0),
            (72.0, 1.0),
        ] {
            let snap =
                GlyphOriginSnap::core_graphics(Affine::IDENTITY, ppem, kurbo::Vec2::ZERO).unwrap();
            assert_eq!(snap.positions_per_px, (1.0f64 / step).round(), "{ppem}ppem");
        }
    }

    #[test]
    fn floors_device_x() {
        assert_eq!(snapped_device_x(Affine::IDENTITY, 11.0, 10.7), 10.5);
        assert_eq!(snapped_device_x(Affine::IDENTITY, 16.0, 10.3), 10.0);
        assert_eq!(snapped_device_x(Affine::IDENTITY, 40.0, 10.9), 10.0);
        // 8px at 2x is 16 device ppem, so a 1/3 device px grid.
        let transform = Affine::translate((3.0, 0.0)) * Affine::scale(2.0);
        assert!((snapped_device_x(transform, 8.0, 5.2) - 13.333333).abs() < 1e-4);
    }

    #[test]
    fn rounds_device_x_to_quarter_px_for_skia() {
        let device_x = |transform: Affine, x: f32| {
            let snap = GlyphOriginSnap::skia(transform).unwrap();
            transform.as_coeffs()[0] * snap.x(x) as f64 + transform.as_coeffs()[4]
        };
        assert_eq!(device_x(Affine::IDENTITY, 10.1), 10.0);
        assert_eq!(device_x(Affine::IDENTITY, 10.2), 10.25);
        assert_eq!(device_x(Affine::IDENTITY, 10.9), 11.0);
        let transform = Affine::translate((3.0, 0.0)) * Affine::scale(2.0);
        assert_eq!(device_x(transform, 5.2), 13.5);
        assert!(GlyphOriginSnap::skia(Affine::rotate(0.5)).is_none());
    }

    #[test]
    fn snaps_device_y_down_to_whole_px() {
        let device_y = |transform: Affine, y: f32| {
            let snap = GlyphOriginSnap::core_graphics(transform, 16.0, kurbo::Vec2::ZERO).unwrap();
            transform.as_coeffs()[3] * snap.y(y) as f64 + transform.as_coeffs()[5]
        };
        assert_eq!(device_y(Affine::IDENTITY, 10.0), 10.0);
        assert_eq!(device_y(Affine::IDENTITY, 10.0005), 10.0);
        assert_eq!(device_y(Affine::IDENTITY, 10.1), 11.0);
        assert_eq!(device_y(Affine::IDENTITY, 10.9), 11.0);
        // At scale(1.5), a baseline at y = 7 is 10.5 device px down.
        assert!((device_y(Affine::scale(1.5), 7.0) - 11.0).abs() < 1e-6);
        let transform = Affine::translate((0.0, 0.25)) * Affine::scale(2.0);
        assert!((device_y(transform, 5.0) - 11.0).abs() < 1e-6);
    }

    #[test]
    fn rounds_device_y_to_whole_px_for_skia() {
        let device_y = |transform: Affine, y: f32| {
            let snap = GlyphOriginSnap::skia(transform).unwrap();
            transform.as_coeffs()[3] * snap.y(y) as f64 + transform.as_coeffs()[5]
        };
        assert_eq!(device_y(Affine::IDENTITY, 10.0), 10.0);
        assert_eq!(device_y(Affine::IDENTITY, 10.3), 10.0);
        assert_eq!(device_y(Affine::IDENTITY, 10.5), 11.0);
        assert_eq!(device_y(Affine::IDENTITY, 10.7), 11.0);
        // At scale(1.5), a baseline at y = 7.2 is 10.8 device px down.
        assert!((device_y(Affine::scale(1.5), 7.2) - 11.0).abs() < 1e-6);
        let transform = Affine::translate((0.0, 0.25)) * Affine::scale(2.0);
        assert!((device_y(transform, 5.0) - 10.0).abs() < 1e-6);
        // A flipped y axis.
        let transform = Affine::translate((0.0, 100.0)) * Affine::scale_non_uniform(1.0, -1.0);
        assert!((device_y(transform, 10.3) - 90.0).abs() < 1e-6);
    }

    #[test]
    fn raises_emboldened_glyphs_by_vertical_embolden() {
        let embolden = kurbo::Vec2::new(0.1, 0.3);
        let snap = GlyphOriginSnap::core_graphics(Affine::IDENTITY, 16.0, embolden).unwrap();
        assert!((snap.y(10.0) - 9.7).abs() < 1e-6);
        // The lift is in user units, so at 2x it is 0.6 device px.
        let snap = GlyphOriginSnap::core_graphics(Affine::scale(2.0), 8.0, embolden).unwrap();
        assert!((snap.y(10.0) - 9.7).abs() < 1e-6);
        let snap = GlyphOriginSnap::core_graphics(Affine::IDENTITY, 16.0, kurbo::Vec2::ZERO);
        assert_eq!(snap.unwrap().y(10.0), 10.0);
    }

    #[test]
    fn skips_rotated_runs() {
        assert!(
            GlyphOriginSnap::core_graphics(Affine::rotate(0.3), 16.0, kurbo::Vec2::ZERO).is_none()
        );
    }

    #[test]
    fn leaves_y_unsnapped_without_pixel_snap() {
        let transform = Affine::translate((0.0, 0.25)) * Affine::scale(2.0);
        let snap = |pixel_snap| {
            GlyphOriginSnap::new(transform, 16.0, kurbo::Vec2::ZERO, pixel_snap).unwrap()
        };
        let (snapped, unsnapped) = (snap(GlyphPixelSnap::Baseline), snap(GlyphPixelSnap::None));
        assert_ne!(snapped.y(5.3), 5.3);
        assert_eq!(unsnapped.y(5.3), 5.3);
        assert_eq!(unsnapped.x(5.2), snapped.x(5.2));
    }
}

#[cfg(test)]
mod box_shadow_tests {
    use anyrender::{
        AntiAliasing, BoxShadowKind, NonUniformRoundedRect, PaintScene, render_to_buffer,
    };
    use kurbo::{Affine, Rect, Vec2};
    use peniko::color::palette::css::RED;

    use crate::VelloCpuImageRenderer;

    fn render_unblurred(box_rect: Rect, offset: Vec2, spread: f64, kind: BoxShadowKind) -> Vec<u8> {
        render_to_buffer::<VelloCpuImageRenderer, _>(
            |scene| {
                scene.draw_box_shadow(
                    Affine::IDENTITY,
                    &NonUniformRoundedRect::from(box_rect),
                    offset,
                    spread,
                    0.0,
                    RED,
                    kind,
                );
            },
            100,
            100,
        )
    }

    fn alpha(buffer: &[u8], x: usize, y: usize) -> u8 {
        buffer[(y * 100 + x) * 4 + 3]
    }

    #[test]
    fn unblurred_outset_shadow_is_clipped_to_outside_of_box() {
        let kind = BoxShadowKind::Outset;
        let buffer = render_unblurred(
            Rect::new(20.0, 20.0, 60.0, 60.0),
            Vec2::new(10.0, 10.0),
            2.0,
            kind,
        );
        assert_eq!(alpha(&buffer, 65, 65), 255);
        assert_eq!(alpha(&buffer, 40, 40), 0);
        assert_eq!(alpha(&buffer, 15, 15), 0);
        assert_eq!(alpha(&buffer, 75, 75), 0);

        let kind = BoxShadowKind::OutsetUnclipped;
        let buffer = render_unblurred(Rect::new(20.0, 20.0, 60.0, 60.0), Vec2::ZERO, 0.0, kind);
        assert_eq!(alpha(&buffer, 40, 40), 255);
    }

    #[test]
    fn blurred_shadows_are_clipped_to_box() {
        let render = |kind| {
            render_to_buffer::<VelloCpuImageRenderer, _>(
                |scene| {
                    scene.draw_box_shadow(
                        Affine::IDENTITY,
                        &NonUniformRoundedRect::from(Rect::new(20.0, 20.0, 80.0, 80.0)),
                        Vec2::ZERO,
                        10.0,
                        2.0,
                        RED,
                        kind,
                    );
                },
                100,
                100,
            )
        };
        let inset = render(BoxShadowKind::Inset);
        assert!(alpha(&inset, 22, 50) > 250);
        assert_eq!(alpha(&inset, 50, 50), 0);
        assert_eq!(alpha(&inset, 15, 50), 0);

        let outset = render(BoxShadowKind::Outset);
        assert!(alpha(&outset, 15, 50) > 250);
        assert_eq!(alpha(&outset, 50, 50), 0);
        assert_eq!(alpha(&outset, 2, 50), 0);
    }

    #[test]
    fn blurred_inset_shadow_keeps_background() {
        for box_shape in [
            NonUniformRoundedRect::from(Rect::new(20.0, 20.0, 80.0, 80.0)),
            NonUniformRoundedRect::from(kurbo::RoundedRect::new(20.0, 20.0, 80.0, 80.0, 8.0)),
        ] {
            let buffer = render_to_buffer::<VelloCpuImageRenderer, _>(
                |scene| {
                    scene.fill(
                        peniko::Fill::NonZero,
                        Affine::IDENTITY,
                        peniko::color::palette::css::WHITE,
                        None,
                        &Rect::new(0.0, 0.0, 100.0, 100.0),
                        AntiAliasing::Enabled,
                    );
                    scene.draw_box_shadow(
                        Affine::IDENTITY,
                        &box_shape,
                        Vec2::ZERO,
                        5.0,
                        2.0,
                        RED,
                        BoxShadowKind::Inset,
                    );
                },
                100,
                100,
            );
            let center = (50 * 100 + 50) * 4;
            assert_eq!(&buffer[center..center + 4], &[255, 255, 255, 255]);
            let edge = (50 * 100 + 21) * 4;
            assert!(buffer[edge + 1] < 8 && buffer[edge + 2] < 8 && buffer[edge + 3] == 255);
        }
    }

    #[test]
    fn unblurred_inset_shadow_surrounds_hole() {
        let buffer = render_unblurred(
            Rect::new(20.0, 20.0, 80.0, 80.0),
            Vec2::ZERO,
            10.0,
            BoxShadowKind::Inset,
        );
        assert_eq!(alpha(&buffer, 25, 50), 255);
        assert_eq!(alpha(&buffer, 50, 50), 0);
        assert_eq!(alpha(&buffer, 10, 10), 0);
    }
}

/// The coverage above which vello_cpu fully paints a pixel when anti-aliasing is disabled.
fn aliasing_threshold(anti_aliasing: AntiAliasing) -> Option<u8> {
    (!anti_aliasing.is_enabled()).then_some(127)
}
