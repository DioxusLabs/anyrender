use std::sync::Arc;

use anyrender::filters::component_transfer::TransferFunction;
use anyrender::filters::composite::CompositeOperator;
use anyrender::filters::displacement::ColorChannel;
use anyrender::filters::lighting::{DistantLightSource, LightSource};
use anyrender::filters::morphology::MorphologyOperator;
use anyrender::filters::turbulence::TurbulenceType;
use anyrender::filters::{
    EdgeMode, Filter, FilterColorSpace, FilterEffect, FilterId, FilterInput, FilterSource,
};
use anyrender::{AntiAliasing, GlyphPixelSnap, PaintScene, RenderContext};
use peniko::color::{AlphaColor, LinearSrgb, Srgb};
use skia_safe::{
    BlendMode as SkBlendMode, BlurStyle, Canvas, ClipOp, Color, ColorFilter, ColorSpace, Data,
    Font, FontArguments, FontMgr, GlyphId, Image, ImageFilter, MaskFilter, Paint, PaintCap,
    PaintJoin, PaintStyle, PathEffect, Picture, PictureRecorder, Point, Point3, RRect, TileMode,
    Typeface,
    canvas::{GlyphPositions, SaveLayerRec},
    font_arguments::{VariationPosition, variation_position::Coordinate},
};

use crate::SkiaTextOptions;

use crate::cache::{
    FontCacheKey, FontCacheKeyBorrowed, GenerationalCache, NormalizedTypefaceCacheKey,
    NormalizedTypefaceCacheKeyBorrowed,
};
use crate::scene::sk_peniko::color4f_from_alpha_color;

pub struct SkiaSceneCache {
    paint: Paint,
    dash_intervals: Vec<f32>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    extracted_font_data: GenerationalCache<(u64, u32), peniko::FontData>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    collection_descriptors:
        GenerationalCache<u64, Option<crate::ct_collection::CollectionDescriptors>>,
    typeface: GenerationalCache<(u64, u32), Typeface>,
    normalized_typeface: GenerationalCache<NormalizedTypefaceCacheKey, Typeface>,
    image: GenerationalCache<u64, Image>,
    pattern_picture: GenerationalCache<u64, Picture>,
    font: GenerationalCache<FontCacheKey, Font>,
    font_mgr: FontMgr,
    glyph_id_buf: Vec<GlyphId>,
    glyph_pos_buf: Vec<Point>,
}

impl SkiaSceneCache {
    /// Create a new `SkiaSceneCache`
    pub fn new() -> Self {
        Default::default()
    }

    /// Increment the generation on the caches. Should be called once per frame.
    pub fn next_gen(&mut self) {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        self.collection_descriptors.next_gen();
        self.typeface.next_gen();
        self.normalized_typeface.next_gen();
        self.image.next_gen();
        self.pattern_picture.next_gen();
        self.font.next_gen();
    }
}

impl Default for SkiaSceneCache {
    fn default() -> Self {
        Self {
            paint: Paint::default(),
            dash_intervals: Vec::new(),
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            extracted_font_data: GenerationalCache::new(10),
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            collection_descriptors: GenerationalCache::new(10),
            typeface: GenerationalCache::new(1),
            normalized_typeface: GenerationalCache::new(1),
            image: GenerationalCache::new(1),
            pattern_picture: GenerationalCache::new(1),
            font: GenerationalCache::new(10),
            font_mgr: FontMgr::new(),
            glyph_id_buf: Default::default(),
            glyph_pos_buf: Default::default(),
        }
    }
}

pub struct SkiaScenePainter<'a> {
    pub(crate) inner: &'a Canvas,
    pub(crate) cache: &'a mut SkiaSceneCache,
    /// The colour the renderer cleared the canvas to, restored by `reset`.
    pub(crate) base_color: Color,
    /// Text rendering options used when rasterizing glyphs.
    pub(crate) text_options: SkiaTextOptions,
}

impl SkiaScenePainter<'_> {
    pub fn new<'a>(canvas: &'a Canvas, cache: &'a mut SkiaSceneCache) -> SkiaScenePainter<'a> {
        SkiaScenePainter {
            inner: canvas,
            cache,
            base_color: Color::TRANSPARENT,
            text_options: SkiaTextOptions::default(),
        }
    }

    /// Set the color `reset` clears the canvas to. Defaults to transparent.
    pub fn with_base_color(self, base_color: Color) -> Self {
        Self { base_color, ..self }
    }

    /// Set text rendering options for glyph runs painted by this painter.
    pub const fn with_text_options(self, text_options: SkiaTextOptions) -> Self {
        Self {
            text_options,
            ..self
        }
    }

    fn reset_paint(&mut self) {
        self.cache.paint.reset();
        self.cache.paint.set_anti_alias(true);
    }

    /// Multiplies the paint's alpha (including a solid brush's own alpha) by `alpha`.
    fn set_paint_alpha(&mut self, alpha: f32) {
        let alpha = self.cache.paint.alpha_f() * alpha;
        self.cache.paint.set_alpha_f(alpha);
    }

    fn set_paint_filter(&mut self, filter: ImageFilter) {
        self.cache.paint.set_image_filter(filter);
    }

    fn set_paint_blend_mode(&mut self, blend_mode: impl Into<peniko::BlendMode>) {
        self.cache
            .paint
            .set_blend_mode(sk_peniko::blend_mode_from(blend_mode.into()));
    }

    fn set_matrix(&self, transform: kurbo::Affine) {
        self.inner.set_matrix(&sk_kurbo::m44_from_affine(transform));
    }

    fn clip(&self, fill: peniko::Fill, shape: &impl kurbo::Shape) {
        self.clip_with_op(fill, shape, ClipOp::Intersect);
    }

    fn clip_with_op(&self, fill: peniko::Fill, shape: &impl kurbo::Shape, op: ClipOp) {
        if let Some(rect) = shape.as_rect() {
            self.inner.clip_rect(sk_kurbo::rect_from(rect), op, true);
        } else if let Some(rrect) = shape.as_rounded_rect() {
            self.inner.clip_rrect(sk_kurbo::rrect_from(rrect), op, true);
        } else {
            let mut path = sk_kurbo::path_from_shape(shape);
            path.set_fill_type(sk_peniko::path_fill_type_from_fill(fill));
            self.inner.clip_path(&path, op, true);
        }
    }

    fn set_paint_brush<'a>(
        &mut self,
        brush: impl Into<anyrender::PaintRef<'a>>,
        brush_transform: Option<kurbo::Affine>,
    ) {
        let brush: anyrender::PaintRef<'a> = brush.into();
        match brush {
            anyrender::Paint::Solid(alpha_color) => {
                self.cache.paint.set_color4f(
                    sk_peniko::color4f_from_alpha_color(alpha_color),
                    &ColorSpace::new_srgb(),
                );
            }
            anyrender::Paint::Gradient(gradient) => {
                self.cache
                    .paint
                    .set_shader(sk_peniko::shader_from_gradient(gradient, brush_transform));
            }
            anyrender::Paint::Image(image_brush) => {
                // Only the decoded image is cached: the shader depends on this brush's
                // transform and sampler, which differ between draws of the same image.
                let blob_id = image_brush.image.data.id();
                let image = match self.cache.image.hit(&blob_id) {
                    Some(image) => image.clone(),
                    None => {
                        let image = sk_peniko::image_from_image_data(image_brush.image);
                        self.cache.image.insert(blob_id, image.clone());
                        image
                    }
                };
                self.cache.paint.set_shader(sk_peniko::shader_from_image(
                    image,
                    image_brush.sampler,
                    brush_transform,
                ));
                self.set_paint_alpha(image_brush.sampler.alpha);
            }

            anyrender::Paint::Pattern(pattern) => {
                // The picture is recorded by `record_pattern` before the paint is reset.
                if let Some(picture) = self.cache.pattern_picture.hit(&pattern.id()) {
                    // The picture has the tile's top-left corner at the origin.
                    let tile = pattern.tile();
                    let local_matrix = sk_kurbo::matrix_from_affine(
                        brush_transform.unwrap_or(kurbo::Affine::IDENTITY)
                            * kurbo::Affine::translate(tile.origin().to_vec2()),
                    );
                    let shader = picture.to_shader(
                        (TileMode::Repeat, TileMode::Repeat),
                        skia_safe::FilterMode::Linear,
                        Some(&local_matrix),
                        &sk_kurbo::rect_from(tile.with_origin(kurbo::Point::ORIGIN)),
                    );
                    self.cache.paint.set_shader(shader);
                }
            }

            // Render unsupported custom paints as transparent
            anyrender::Paint::Resource(_) | anyrender::Paint::Custom(_) => {
                self.cache.paint.set_color4f(
                    sk_peniko::color4f_from_alpha_color(AlphaColor::TRANSPARENT),
                    &ColorSpace::new_srgb(),
                );
            }
        }
    }

    /// Records one tile of `pattern` as a picture, if it isn't cached already, for
    /// `set_paint_brush` to draw it with a picture shader.
    fn record_pattern(&mut self, brush: &anyrender::PaintRef<'_>) {
        let anyrender::Paint::Pattern(pattern) = brush else {
            return;
        };
        if self.cache.pattern_picture.hit(&pattern.id()).is_some() {
            return;
        }
        let tile = pattern.tile();
        let bounds = sk_kurbo::rect_from(tile.with_origin(kurbo::Point::ORIGIN));
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(bounds, false);
        pattern.scene().replay(
            &mut SkiaScenePainter::new(canvas, self.cache).with_text_options(self.text_options),
            kurbo::Affine::translate(-tile.origin().to_vec2()),
        );
        if let Some(picture) = recorder.finish_recording_as_picture(Some(&bounds)) {
            self.cache.pattern_picture.insert(pattern.id(), picture);
        }
    }

    fn set_paint_style<'a>(&mut self, style: impl Into<peniko::StyleRef<'a>>) {
        match style.into() {
            peniko::StyleRef::Fill(_) => {
                self.cache.paint.set_style(PaintStyle::Fill);
            }
            peniko::StyleRef::Stroke(stroke) => {
                self.cache.paint.set_style(PaintStyle::Stroke);
                self.cache.paint.set_stroke(true);
                self.cache.paint.set_stroke_width(stroke.width as f32);
                self.cache.paint.set_stroke_miter(stroke.miter_limit as f32);
                self.cache.paint.set_stroke_join(match stroke.join {
                    kurbo::Join::Bevel => PaintJoin::Bevel,
                    kurbo::Join::Miter => PaintJoin::Miter,
                    kurbo::Join::Round => PaintJoin::Round,
                });
                self.cache.paint.set_stroke_cap(match stroke.start_cap {
                    kurbo::Cap::Butt => PaintCap::Butt,
                    kurbo::Cap::Square => PaintCap::Square,
                    kurbo::Cap::Round => PaintCap::Round,
                });
                if stroke.dash_pattern.is_empty() {
                    self.cache.paint.set_path_effect(None);
                } else {
                    self.cache.dash_intervals.clear();
                    self.cache
                        .dash_intervals
                        .extend(stroke.dash_pattern.iter().map(|dash| *dash as f32));
                    // Skia needs an even count; the SVG rule repeats an odd pattern once.
                    if self.cache.dash_intervals.len() % 2 == 1 {
                        self.cache.dash_intervals.extend_from_within(..);
                    }
                    self.cache.paint.set_path_effect(PathEffect::dash(
                        self.cache.dash_intervals.as_slice(),
                        stroke.dash_offset as f32,
                    ));
                }
            }
        }
    }

    fn draw_shape(&mut self, shape: &impl kurbo::Shape) {
        self.draw_shape_with_fill(shape, None);
    }

    fn draw_shape_with_fill(
        &mut self,
        shape: &impl kurbo::Shape,
        fill: impl Into<Option<peniko::Fill>>,
    ) {
        if let Some(rect) = shape.as_rect() {
            self.inner
                .draw_rect(sk_kurbo::rect_from(rect), &self.cache.paint);
        } else if let Some(rrect) = shape.as_rounded_rect() {
            self.inner
                .draw_rrect(sk_kurbo::rrect_from(rrect), &self.cache.paint);
        } else if let Some(line) = shape.as_line() {
            self.inner.draw_line(
                (line.p0.x as f32, line.p0.y as f32),
                (line.p1.x as f32, line.p1.y as f32),
                &self.cache.paint,
            );
        } else if let Some(circle) = shape.as_circle() {
            self.inner.draw_circle(
                (circle.center.x as f32, circle.center.y as f32),
                circle.radius as f32,
                &self.cache.paint,
            );
        } else {
            let mut path = sk_kurbo::path_from_shape(shape);
            if let Some(fill) = fill.into() {
                path.set_fill_type(sk_peniko::path_fill_type_from_fill(fill));
            }
            self.inner.draw_path(&path, &self.cache.paint);
        }
    }

    fn get_or_cache_font(
        &mut self,
        font: &peniko::FontData,
        normalized_coords: &[anyrender::NormalizedCoord],
        font_size: f32,
        hint: bool,
    ) -> Option<Font> {
        let hinting = self.text_options.resolved_hinting(hint);
        let force_auto_hinting = self.text_options.should_force_auto_hinting(hint, font_size);
        let edging = self.text_options.edging;

        let cache_key_borrowed = FontCacheKeyBorrowed {
            typeface_id: font.data.id(),
            typeface_index: font.index,
            normalized_coords,
            font_size: font_size.to_bits(),
            hinting,
            force_auto_hinting,
            edging,
        };

        if let Some(cached) = self.cache.font.hit(&cache_key_borrowed) {
            return Some(cached.clone());
        }

        let typeface = self.get_or_cache_normalized_typeface(font, normalized_coords)?;

        let cache_key = FontCacheKey {
            typeface_id: font.data.id(),
            typeface_index: font.index,
            normalized_coords: normalized_coords.to_vec(),
            font_size: font_size.to_bits(),
            hinting,
            force_auto_hinting,
            edging,
        };

        let mut font = Font::from_typeface(typeface, font_size);
        font.set_hinting(hinting);
        if force_auto_hinting {
            font.set_force_auto_hinting(true);
        }
        font.set_subpixel(true);
        font.set_edging(edging);

        self.cache.font.insert(cache_key, font.clone());

        Some(font)
    }

    /// Draws transforms that `Font` cannot express: a nonzero y-shear coefficient
    /// (`b`, as in a rotation), or a negative y scale (`d`, as in a vertical flip).
    fn draw_glyphs_with_canvas_transform(
        &self,
        font: &Font,
        transform: kurbo::Affine,
        glyph_transform: kurbo::Affine,
        glyphs: impl Iterator<Item = anyrender::Glyph>,
    ) {
        let mut glyphs = glyphs.peekable();
        if glyphs.peek().is_none() {
            return;
        }

        let paint = &self.cache.paint;
        let shader = paint.shader();
        let mask_paint;
        let glyph_paint = if shader.is_some() {
            // Composite the brush in run space without transforming it with each glyph.
            self.inner.save_layer(&SaveLayerRec::default());
            mask_paint = {
                let mut mask = paint.clone();
                mask.set_shader(None).set_alpha_f(1.0);
                mask
            };
            &mask_paint
        } else {
            paint
        };
        let origin = Point::new(0.0, 0.0);
        for glyph in glyphs {
            let placement = kurbo::Affine::translate((f64::from(glyph.x), f64::from(glyph.y)));
            self.set_matrix(transform * placement * glyph_transform);
            self.inner.draw_glyphs_at(
                &[glyph.id as GlyphId],
                GlyphPositions::Points(&[origin]),
                origin,
                font,
                glyph_paint,
            );
        }
        self.set_matrix(transform);
        if let Some(shader) = shader {
            let mut brush = Paint::default();
            brush
                .set_shader(shader)
                .set_alpha_f(paint.alpha_f())
                .set_blend_mode(SkBlendMode::SrcIn);
            self.inner.draw_paint(&brush);
            self.inner.restore();
        }
    }

    fn get_or_cache_normalized_typeface(
        &mut self,
        font: &peniko::FontData,
        normalized_coords: &[anyrender::NormalizedCoord],
    ) -> Option<Typeface> {
        fn f2dot14_to_f32(raw_value: i16) -> f32 {
            let int = (raw_value >> 14) as f32;
            let fract = (raw_value & !(!0 << 14)) as f32 / (1 << 14) as f32;
            int + fract
        }

        if normalized_coords.is_empty() {
            return self.get_or_cache_typeface(font);
        }

        let cache_key_borrowed = NormalizedTypefaceCacheKeyBorrowed {
            typeface_id: font.data.id(),
            typeface_index: font.index,
            normalized_coords,
        };

        if let Some(cached) = self.cache.normalized_typeface.hit(&cache_key_borrowed) {
            return Some(cached.clone());
        }

        let typeface = self.get_or_cache_typeface(font)?;

        let axes = typeface.variation_design_parameters().unwrap_or_default();

        if axes.is_empty() {
            return Some(typeface);
        }

        let coordinates = design_coordinates(font.data.data(), font.index, normalized_coords)
            .unwrap_or_else(|| {
                axes.iter()
                    .zip(normalized_coords.iter().map(|c| f2dot14_to_f32(*c)))
                    .filter(|(_, value)| *value != 0.0)
                    .map(|(axis, factor)| Coordinate {
                        axis: axis.tag,
                        value: if factor < 0.0 {
                            lerp_f32(axis.def, axis.min, -factor)
                        } else {
                            lerp_f32(axis.def, axis.max, factor)
                        },
                    })
                    .collect()
            });
        let variation_position = VariationPosition {
            coordinates: &coordinates,
        };

        let normalized_typeface = typeface
            .clone_with_arguments(
                &FontArguments::new().set_variation_design_position(variation_position),
            )
            .unwrap();

        self.cache.normalized_typeface.insert(
            NormalizedTypefaceCacheKey {
                typeface_id: font.data.id(),
                typeface_index: font.index,
                normalized_coords: normalized_coords.to_vec(),
            },
            normalized_typeface.clone(),
        );

        Some(normalized_typeface)
    }

    fn get_or_cache_typeface<'a>(
        &'a mut self,
        #[allow(unused_mut)] mut font: &'a peniko::FontData,
    ) -> Option<Typeface> {
        let cache_key = (font.data.id(), font.index);

        if let Some(cached) = self.cache.typeface.hit(&cache_key) {
            return Some(cached.clone());
        }

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        #[allow(clippy::map_entry, reason = "Cannot early-return with entry API")]
        {
            use peniko::Blob;
            use std::sync::Arc;

            if let Some(collection) = oaty::Collection::new(font.data.data()) {
                let blob_id = font.data.id();
                if !self.cache.collection_descriptors.contains_key(&blob_id) {
                    let descriptors = crate::ct_collection::CollectionDescriptors::new(&font.data);
                    self.cache
                        .collection_descriptors
                        .insert(blob_id, descriptors);
                }
                if let Some(typeface) = self
                    .cache
                    .collection_descriptors
                    .hit(&blob_id)
                    .unwrap()
                    .as_ref()
                    .and_then(|descriptors| descriptors.typeface(font))
                {
                    self.cache.typeface.insert(cache_key, typeface.clone());
                    return Some(typeface);
                }

                if !self.cache.extracted_font_data.contains_key(&cache_key) {
                    let Some(data) = collection
                        .get_font(font.index)
                        .and_then(|font| font.copy_data())
                    else {
                        eprintln!(
                            "WARNING: failed to extract font {} {}",
                            cache_key.0, cache_key.1
                        );
                        return None;
                    };

                    let blob = Blob::new(Arc::new(data));
                    let font_data = peniko::FontData::new(blob, 0);
                    self.cache.extracted_font_data.insert(cache_key, font_data);
                }
                font = self.cache.extracted_font_data.hit(&cache_key).unwrap()
            }
        }

        let Some(typeface) = self
            .cache
            .font_mgr
            .new_from_data(Data::new_with_owner(font.data.clone()), font.index)
        else {
            let tf = Typeface::make_deserialize(font.data.data(), None);
            eprintln!(
                "WARNING: failed to load font {} {} {} {}",
                cache_key.0,
                cache_key.1,
                tf.is_some(),
                font.index
            );
            return None;
        };

        self.cache.typeface.insert(cache_key, typeface.clone());

        Some(typeface)
    }
}

impl RenderContext for SkiaScenePainter<'_> {}
impl PaintScene for SkiaScenePainter<'_> {
    fn reset(&mut self) {
        self.inner.clear(self.base_color);
    }

    fn push_layer(
        &mut self,
        fill: peniko::Fill,
        blend: impl Into<peniko::BlendMode>,
        alpha: f32,
        transform: kurbo::Affine,
        clip: &impl kurbo::Shape,
        filter: Option<Arc<Filter>>,
        backdrop_filter: Option<Arc<Filter>>,
    ) {
        let blend: peniko::BlendMode = blend.into();

        self.reset_paint();
        self.set_paint_alpha(alpha);
        self.set_paint_blend_mode(blend);

        if let Some(filter) = filter.as_ref().and_then(|f| convert_filter(f)) {
            self.set_paint_filter(filter);
        }

        self.inner.save();

        self.set_matrix(transform);
        self.clip(fill, clip);

        let backdrop_filter = backdrop_filter.as_ref().and_then(|f| convert_filter(f));
        let mut save_layer_rec = SaveLayerRec::default().paint(&self.cache.paint);
        if let Some(backdrop_filter) = backdrop_filter.as_ref() {
            save_layer_rec = save_layer_rec.backdrop(backdrop_filter);
        }

        self.inner.save_layer(&save_layer_rec);
    }

    fn push_mask_layer(
        &mut self,
        fill: peniko::Fill,
        mode: anyrender::MaskMode,
        transform: kurbo::Affine,
        clip: &impl kurbo::Shape,
    ) {
        self.reset_paint();
        self.cache.paint.set_blend_mode(SkBlendMode::DstIn);
        if mode == anyrender::MaskMode::Luminance {
            self.cache.paint.set_color_filter(ColorFilter::luma());
        }

        self.inner.save();

        self.set_matrix(transform);

        // Everything outside of the clip is masked out
        self.inner.save();
        self.clip_with_op(fill, clip, ClipOp::Difference);
        self.inner
            .draw_color(Color::TRANSPARENT, SkBlendMode::Clear);
        self.inner.restore();

        self.clip(fill, clip);

        self.inner
            .save_layer(&SaveLayerRec::default().paint(&self.cache.paint));
    }

    fn push_clip_layer(
        &mut self,
        fill: peniko::Fill,
        transform: kurbo::Affine,
        clip: &impl kurbo::Shape,
    ) {
        self.inner.save(); // we need to do two saves because of pop_layer

        self.set_matrix(transform);
        self.clip(fill, clip);
        self.inner.save();
    }

    fn pop_layer(&mut self) {
        self.inner.restore();
        self.inner.restore();
    }

    fn stroke<'a>(
        &mut self,
        style: &kurbo::Stroke,
        transform: kurbo::Affine,
        brush: impl Into<anyrender::PaintRef<'a>>,
        brush_transform: Option<kurbo::Affine>,
        shape: &impl kurbo::Shape,
        anti_aliasing: AntiAliasing,
    ) {
        // Skia draws a hairline for a zero-width stroke.
        if style.width <= 0.0 {
            return;
        }

        let brush: anyrender::PaintRef<'a> = brush.into();
        self.record_pattern(&brush);
        self.set_matrix(transform);

        self.reset_paint();
        self.cache.paint.set_anti_alias(anti_aliasing.is_enabled());
        self.set_paint_brush(brush, brush_transform);
        self.set_paint_style(style);
        self.draw_shape(shape);
    }

    fn fill<'a>(
        &mut self,
        style: peniko::Fill,
        transform: kurbo::Affine,
        brush: impl Into<anyrender::PaintRef<'a>>,
        brush_transform: Option<kurbo::Affine>,
        shape: &impl kurbo::Shape,
        anti_aliasing: AntiAliasing,
    ) {
        let brush: anyrender::PaintRef<'a> = brush.into();
        self.record_pattern(&brush);
        self.set_matrix(transform);

        self.reset_paint();
        self.cache.paint.set_anti_alias(anti_aliasing.is_enabled());
        self.set_paint_brush(brush, brush_transform);
        self.set_paint_style(style);
        self.draw_shape_with_fill(shape, style);
    }

    /// Applies `glyph_transform` in y-down glyph space before placing each glyph in the run.
    fn draw_glyphs<'a, 's: 'a>(
        &'s mut self,
        #[allow(unused_mut)] mut font: &'a peniko::FontData,
        font_size: f32,
        pixel_snap: GlyphPixelSnap,
        normalized_coords: &'a [anyrender::NormalizedCoord],
        embolden: kurbo::Vec2,
        style: impl Into<peniko::StyleRef<'a>>,
        brush: impl Into<anyrender::PaintRef<'a>>,
        brush_alpha: f32,
        transform: kurbo::Affine,
        glyph_transform: Option<kurbo::Affine>,
        glyphs: impl Iterator<Item = anyrender::Glyph>,
        anti_aliasing: AntiAliasing,
    ) {
        self.set_matrix(transform);
        if glyph_transform.is_some_and(|g| !g.is_finite() || g.determinant() == 0.0) {
            return;
        }

        let style = style.into();
        // Skia draws a hairline for a zero-width stroke.
        if matches!(style, peniko::StyleRef::Stroke(stroke) if stroke.width <= 0.0) {
            return;
        }

        let brush: anyrender::PaintRef<'a> = brush.into();
        self.record_pattern(&brush);

        self.reset_paint();
        self.cache.paint.set_anti_alias(anti_aliasing.is_enabled());
        self.set_paint_brush(brush, None);
        self.set_paint_style(style);
        self.set_paint_alpha(brush_alpha);

        // CoreText doesn't hint outlines, and Skia only uses the hinting level there to decide
        // whether to request CoreText font smoothing (stem dilation). Request it for emboldened
        // text, which is how callers ask for the native macOS look.
        let hint = pixel_snap.hints()
            || (cfg!(any(target_os = "macos", target_os = "ios")) && embolden != kurbo::Vec2::ZERO);

        let Some(mut font) = self.get_or_cache_font(font, normalized_coords, font_size, hint)
        else {
            return;
        };
        if !anti_aliasing.is_enabled() {
            font.set_edging(skia_safe::font::Edging::Alias);
        }
        font.set_baseline_snap(pixel_snap.snaps_baseline());

        let mut offset = kurbo::Vec2::ZERO;
        if let Some(glyph_transform) = glyph_transform {
            let [a, b, c, d, x, y] = glyph_transform.as_coeffs();
            if b == 0.0 && d > 0.0 {
                // Skia applies size, then horizontal scale and y-down shear.
                let size = (f64::from(font.size()) * d) as f32;
                let scale_x = (a / d) as f32;
                let skew_x = (c / d) as f32;
                font.set_size(size).set_scale_x(scale_x).set_skew_x(skew_x);
                offset = kurbo::Vec2::new(x, y);
            } else {
                self.draw_glyphs_with_canvas_transform(&font, transform, glyph_transform, glyphs);
                return;
            }
        }

        let (min_size, _) = glyphs.size_hint();
        self.cache.glyph_id_buf.reserve(min_size);
        self.cache.glyph_pos_buf.reserve(min_size);

        for glyph in glyphs {
            self.cache.glyph_id_buf.push(GlyphId::from(glyph.id as u16));
            let pos = kurbo::Point::new(f64::from(glyph.x), f64::from(glyph.y)) + offset;
            self.cache.glyph_pos_buf.push(sk_kurbo::pt_from(pos));
        }

        self.inner.draw_glyphs_at(
            &self.cache.glyph_id_buf[..],
            GlyphPositions::Points(&self.cache.glyph_pos_buf[..]),
            Point::new(0.0, 0.0),
            &font,
            &self.cache.paint,
        );

        self.cache.glyph_id_buf.clear();
        self.cache.glyph_pos_buf.clear();
    }

    fn draw_box_shadow(
        &mut self,
        transform: kurbo::Affine,
        box_shape: &anyrender::NonUniformRoundedRect,
        offset: kurbo::Vec2,
        spread: f64,
        std_dev: f64,
        color: peniko::Color,
        kind: anyrender::BoxShadowKind,
    ) {
        let geometry = anyrender::BoxShadowGeometry::new(box_shape, offset, spread, std_dev, kind);
        let box_rrect = sk_kurbo::rrect_from_non_uniform(box_shape);

        self.inner.save();
        self.set_matrix(transform);
        match kind {
            anyrender::BoxShadowKind::Outset => {
                self.inner
                    .clip_rrect(box_rrect, skia_safe::ClipOp::Difference, true);
            }
            anyrender::BoxShadowKind::OutsetUnclipped => {}
            anyrender::BoxShadowKind::Inset => {
                self.inner
                    .clip_rrect(box_rrect, skia_safe::ClipOp::Intersect, true);
            }
        }

        self.reset_paint();
        self.set_paint_brush(color, None);
        self.cache.paint.set_style(PaintStyle::Fill);
        if geometry.std_dev > 0.0 {
            self.cache.paint.set_mask_filter(
                MaskFilter::blur(BlurStyle::Normal, geometry.std_dev as f32, true).unwrap(),
            );
        }

        let shadow = sk_kurbo::rrect_from_non_uniform(&geometry.shadow);
        if geometry.is_inset() {
            // Paint the blurred inverse of the hole as a ring whose outer edge is far enough
            // outside of the box that it isn't affected by the blur.
            let margin = 3.0 * geometry.std_dev + 1.0;
            let outer = box_shape
                .rect
                .union(geometry.shadow.rect)
                .inflate(margin, margin);
            let outer = RRect::new_rect(sk_kurbo::rect_from(outer));
            self.inner.draw_drrect(outer, shadow, &self.cache.paint);
        } else {
            self.inner.draw_rrect(shadow, &self.cache.paint);
        }

        self.inner.restore();
    }
}

/// The design-space position of `normalized_coords`, which carry the font's `avar` mapping
/// (shapers such as parley and harfrust normalize through it). Skia takes design coordinates and
/// applies `avar` itself, so the mapping is inverted per axis by bisection; it is monotonic.
fn design_coordinates(
    data: &[u8],
    index: u32,
    normalized_coords: &[anyrender::NormalizedCoord],
) -> Option<Vec<Coordinate>> {
    use skrifa::{FontRef, MetadataProvider};

    let font = FontRef::from_index(data, index).ok()?;
    let axes = font.axes();
    let coordinates = axes
        .iter()
        .enumerate()
        .zip(normalized_coords)
        .filter(|(_, target)| **target != 0)
        .map(|((index, axis), &target)| {
            let normalize = |value: f32| {
                axes.location([(axis.tag(), value)])
                    .coords()
                    .get(index)
                    .map_or(0, |coord| coord.to_bits())
            };
            let (mut low, mut high) = if target < 0 {
                (axis.min_value(), axis.default_value())
            } else {
                (axis.default_value(), axis.max_value())
            };
            for _ in 0..24 {
                let mid = (low + high) / 2.0;
                if normalize(mid) < target {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            Coordinate {
                axis: u32::from_be_bytes(axis.tag().to_be_bytes()).into(),
                value: (low + high) / 2.0,
            }
        })
        .collect();
    Some(coordinates)
}

fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn convert_filter(filter: &Filter) -> Option<ImageFilter> {
    if filter.nodes().is_empty() {
        return None;
    }

    // Convert each node once, in order, so that inputs are looked up rather than reconverted.
    let mut results: Vec<(Option<ImageFilter>, FilterColorSpace)> =
        Vec::with_capacity(filter.nodes().len());
    for id in 0..=filter.output().0 {
        let result = convert_filter_effect(filter, FilterId(id), &results);
        results.push(result);
    }
    let (output, color_space) = results.pop().unwrap_or((None, FilterColorSpace::Srgb));
    convert_color_space(output, color_space, FilterColorSpace::Srgb)
}

/// Resolves an input of the primitive `id` from the results of the primitives before it, converted
/// into `color_space`. Skia reads a `None` filter as the source graphic, which is sRGB-encoded.
/// The source graphic, and results of primitives with a different filter region, are clipped to
/// the primitive's filter `region`.
fn resolve_input(
    filter: &Filter,
    results: &[(Option<ImageFilter>, FilterColorSpace)],
    id: FilterId,
    input: &Option<FilterInput>,
    color_space: FilterColorSpace,
    region: kurbo::Rect,
) -> Option<ImageFilter> {
    let crop = |input: Option<ImageFilter>| {
        skia_safe::image_filters::crop(sk_kurbo::rect_from(region), None, input)
    };
    let source = (crop(None), FilterColorSpace::Srgb);
    let result = |id: u16| match results.get(id as usize) {
        Some((result, result_color_space)) => {
            let result = match filter.nodes()[id as usize].region == region {
                true => result.clone(),
                false => crop(result.clone()),
            };
            (result, *result_color_space)
        }
        None => source.clone(),
    };
    let (input, input_color_space) = match input {
        None => id.0.checked_sub(1).map_or(source.clone(), result),
        Some(FilterInput::Source(FilterSource::SourceAlpha)) => {
            (source_alpha(source.0), FilterColorSpace::Srgb)
        }
        Some(FilterInput::Source(_)) => source.clone(),
        Some(FilterInput::Result(input_id)) => result(input_id.0),
    };
    convert_color_space(input, input_color_space, color_space)
}

/// Keep only the alpha channel of `source`, as black.
fn source_alpha(source: Option<ImageFilter>) -> Option<ImageFilter> {
    #[rustfmt::skip]
    let alpha_only = [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.0, 0.0,
    ];
    let color_filter = skia_safe::color_filters::matrix_row_major(
        &alpha_only,
        skia_safe::color_filters::Clamp::Yes,
    );
    skia_safe::image_filters::color_filter(color_filter, source, None)
}

/// Wrap `filter` (`None` meaning the source graphic) in a gamma colour filter converting it
/// between colour spaces, the way Chrome implements `color-interpolation-filters`.
fn convert_color_space(
    filter: Option<ImageFilter>,
    from: FilterColorSpace,
    to: FilterColorSpace,
) -> Option<ImageFilter> {
    let color_filter = match (from, to) {
        (FilterColorSpace::Srgb, FilterColorSpace::LinearRgb) => {
            skia_safe::color_filters::srgb_to_linear_gamma()
        }
        (FilterColorSpace::LinearRgb, FilterColorSpace::Srgb) => {
            skia_safe::color_filters::linear_to_srgb_gamma()
        }
        _ => return filter,
    };
    skia_safe::image_filters::color_filter(color_filter, filter, None)
}

/// Express an sRGB colour in the colour space a primitive operates in.
fn color_in_space(color: AlphaColor<Srgb>, color_space: FilterColorSpace) -> AlphaColor<Srgb> {
    match color_space {
        FilterColorSpace::Srgb => color,
        FilterColorSpace::LinearRgb => AlphaColor::new(color.convert::<LinearSrgb>().components),
    }
}

/// Convert a filter node, returning the result and the colour space it is encoded in.
fn convert_filter_effect(
    filter: &Filter,
    id: FilterId,
    results: &[(Option<ImageFilter>, FilterColorSpace)],
) -> (Option<ImageFilter>, FilterColorSpace) {
    let node = &filter.nodes()[id.0 as usize];
    let color_space = node.color_space;
    let region = node.region;
    let input = resolve_input(
        filter,
        results,
        id,
        &node.inputs.primary,
        color_space,
        region,
    );
    // Secondary input ("in2" in SVG), used by filters that combine two inputs such as
    // composite, blend and displacement map.
    let secondary = resolve_input(
        filter,
        results,
        id,
        &node.inputs.secondary,
        color_space,
        region,
    );
    // The result is clipped to the primitive subregion, which is within the filter region.
    let crop = node.subregion;

    // Clone to avoid borrow checking issues. Cloning is cheap as filters are refcounted.
    let input_clone = input.clone();

    use skia_safe::{color_filters, image_filters, shaders};

    let filter: Option<ImageFilter> = match &node.effect {
        FilterEffect::Flood(color) => {
            let rgba8 = color_in_space(*color, color_space).to_rgba8();
            let sk_color = Color::from_argb(rgba8.a, rgba8.r, rgba8.g, rgba8.b);
            let shader = skia_safe::shaders::color(sk_color);
            image_filters::shader(shader, None)
        }
        FilterEffect::GaussianBlur(blur) => image_filters::blur(
            (blur.std_deviation_x, blur.std_deviation_y),
            None,
            input,
            None,
        ),
        FilterEffect::DropShadow(drop_shadow) => image_filters::drop_shadow(
            (drop_shadow.dx, drop_shadow.dy),
            (drop_shadow.std_deviation_x, drop_shadow.std_deviation_y),
            color4f_from_alpha_color(color_in_space(drop_shadow.color, color_space)),
            None,
            input,
            None,
        ),
        FilterEffect::ComponentTransfer(ct) => {
            fn map_transfer_function(func: &TransferFunction) -> Option<[u8; 256]> {
                match func {
                    TransferFunction::Identity => None,
                    TransferFunction::Table(table) => {
                        if table.is_empty() {
                            None
                        } else {
                            let table = table.as_slice();
                            let n = table.len();

                            let mut values = [0; 256];
                            for (i, out) in values.iter_mut().enumerate() {
                                let c = i as f64 / 255.0;
                                let k = (c * (n - 1) as f64) as usize;
                                let v1 = table[k] as f64;
                                let v2 = table[(k + 1).min(n - 1)] as f64;
                                let val =
                                    255.0 * (v1 + (c * (n - 1) as f64 - k as f64) * (v2 - v1));
                                *out = val.clamp(0.0, 255.0) as u8;
                            }
                            Some(values)
                        }
                    }
                    TransferFunction::Discrete(items) => {
                        if items.is_empty() {
                            None
                        } else {
                            let items = items.as_slice();
                            let n = items.len();

                            let mut values = [0; 256];
                            for (i, out) in values.iter_mut().enumerate() {
                                let k = (((i * n) as f64 / 255.0) as usize).min(n - 1);
                                let val = 255.0 * items[k] as f64;
                                *out = val.clamp(0.0, 255.0) as u8;
                            }
                            Some(values)
                        }
                    }
                    TransferFunction::Linear(tf) => {
                        let mut values = [0; 256];
                        for (i, out) in values.iter_mut().enumerate() {
                            let val: f64 =
                                (tf.slope as f64 * i as f64) + (255.0 * tf.intercept as f64);
                            *out = val.clamp(0.0, 255.0) as u8;
                        }
                        Some(values)
                    }
                    TransferFunction::Gamma(tf) => {
                        let mut values = [0; 256];
                        for (i, out) in values.iter_mut().enumerate() {
                            let val: f64 = 255.0
                                * (tf.amplitude as f64
                                    * (i as f64 / 255.0).powf(tf.exponent as f64))
                                + tf.offset as f64;
                            *out = val.clamp(0.0, 255.0) as u8;
                        }
                        Some(values)
                    }
                }
            }

            let color_filter = color_filters::table_argb(
                map_transfer_function(&ct.alpha_function).as_ref(),
                map_transfer_function(&ct.red_function).as_ref(),
                map_transfer_function(&ct.green_function).as_ref(),
                map_transfer_function(&ct.blue_function).as_ref(),
            );

            color_filter.and_then(|cf| image_filters::color_filter(cf, input, None))
        }
        FilterEffect::ColorMatrix(color_matrix) => {
            let color_filter =
                color_filters::matrix_row_major(&color_matrix.0, color_filters::Clamp::Yes);
            image_filters::color_filter(color_filter, input, None)
        }
        FilterEffect::Offset(offset) => {
            image_filters::offset((offset.x as f32, offset.y as f32), input, None)
        }

        FilterEffect::Composite(composite_operator) => match composite_operator {
            // Arithmetic combination: result = k1*i1*i2 + k2*i1 + k3*i2 + k4, where i1 is the
            // primary input and i2 is the secondary input. Skia's `arithmetic` computes
            // k1*fg*bg + k2*fg + k3*bg + k4, so foreground = primary, background = secondary.
            CompositeOperator::Arithmetic(a) => {
                image_filters::arithmetic(a.k1, a.k2, a.k3, a.k4, false, secondary, input, None)
            }
            // Porter-Duff operators. The primary input is the source (foreground) and the
            // secondary input is the destination (background).
            _ => {
                let mode = match composite_operator {
                    CompositeOperator::Over => SkBlendMode::SrcOver,
                    CompositeOperator::In => SkBlendMode::SrcIn,
                    CompositeOperator::Out => SkBlendMode::SrcOut,
                    CompositeOperator::Atop => SkBlendMode::SrcATop,
                    CompositeOperator::Xor => SkBlendMode::Xor,
                    CompositeOperator::Lighter => SkBlendMode::Plus,
                    CompositeOperator::Arithmetic(_) => unreachable!(),
                };
                image_filters::blend(mode, secondary, input, None)
            }
        },
        FilterEffect::Blend(mix) => {
            // The primary input is the top layer (foreground) and the secondary input is the
            // bottom layer (background).
            let blend_mode = peniko::BlendMode {
                mix: *mix,
                compose: peniko::Compose::SrcOver,
            };
            let mode = sk_peniko::blend_mode_from(blend_mode);
            image_filters::blend(mode, secondary, input, None)
        }
        FilterEffect::Morphology(morphology_filter) => {
            let radius = (morphology_filter.radius_x, morphology_filter.radius_y);
            match morphology_filter.operator {
                MorphologyOperator::Dilate => image_filters::dilate(radius, input, None),
                MorphologyOperator::Erode => image_filters::erode(radius, input, None),
            }
        }
        FilterEffect::ConvolveMatrix(kernel) => {
            // Skia applies `gain` as a multiplier, so invert the divisor. As in SVG, a zero
            // divisor falls back to the sum of the kernel, or 1 if that is zero too.
            let divisor = match kernel.divisor {
                0.0 => match kernel.values.iter().sum::<f32>() {
                    0.0 => 1.0,
                    sum => sum,
                },
                divisor => divisor,
            };
            let tile_mode = match kernel.edge_mode {
                EdgeMode::Duplicate => skia_safe::TileMode::Clamp,
                EdgeMode::Wrap => skia_safe::TileMode::Repeat,
                EdgeMode::Mirror => skia_safe::TileMode::Mirror,
                EdgeMode::None => skia_safe::TileMode::Decal,
            };
            // Skia computes correlation (`kernel[y * cols + x]`), while SVG `feConvolveMatrix`
            // computes convolution (`kernel[(rows - 1 - y) * cols + (cols - 1 - x)]`).
            let values: smallvec::SmallVec<[f32; 25]> =
                kernel.values.iter().rev().copied().collect();
            image_filters::matrix_convolution(
                skia_safe::ISize::new(kernel.columns as i32, kernel.rows as i32),
                &values,
                1.0 / divisor,
                // Skia adds `bias` in 0..255 channel units; `ConvolutionKernel::bias` is normalized.
                kernel.bias * 255.0,
                skia_safe::IPoint::new(kernel.target_x as i32, kernel.target_y as i32),
                tile_mode,
                !kernel.preserve_alpha,
                input,
                sk_kurbo::rect_from(crop),
            )
        }
        FilterEffect::Turbulence(turbulence_filter) => {
            let base_frequency = (
                turbulence_filter.base_frequency_x,
                turbulence_filter.base_frequency_y,
            );
            // Skia stitches over a tile the size of the primitive subregion.
            let tile_size = turbulence_filter.stitch_tiles.then(|| {
                let r = node.subregion;
                skia_safe::ISize::new(r.width().round() as i32, r.height().round() as i32)
            });
            let num_octaves = turbulence_filter.num_octaves as usize;
            let seed = turbulence_filter.seed.trunc();
            let shader = match turbulence_filter.turbulence_type {
                TurbulenceType::FractalNoise => {
                    shaders::fractal_noise(base_frequency, num_octaves, seed, tile_size)
                }
                TurbulenceType::Turbulence => {
                    shaders::turbulence(base_frequency, num_octaves, seed, tile_size)
                }
            };
            shader.and_then(|shader| image_filters::shader(shader, None))
        }
        FilterEffect::DisplacementMap(displacement_map_filter) => {
            // The primary input provides the pixels to displace ("in"), the secondary input
            // provides the displacement vectors ("in2").
            image_filters::displacement_map(
                (
                    to_sk_color_channel(displacement_map_filter.x_channel),
                    to_sk_color_channel(displacement_map_filter.y_channel),
                ),
                displacement_map_filter.scale,
                secondary,
                input,
                None,
            )
        }
        FilterEffect::DiffuseLighting(diffuse_lighting_filter) => {
            let light_color = {
                let c =
                    color_in_space(diffuse_lighting_filter.lighting_color, color_space).to_rgba8();
                Color::from_argb(c.a, c.r, c.g, c.b)
            };
            let surface_scale = diffuse_lighting_filter.surface_scale;
            // Skia rejects a negative constant; like resvg, light nothing (black) instead.
            let kd = diffuse_lighting_filter.diffuse_constant.max(0.0);
            match &diffuse_lighting_filter.light_source {
                LightSource::Distant(distant) => image_filters::distant_lit_diffuse(
                    distant_light_direction(distant),
                    light_color,
                    surface_scale,
                    kd,
                    input,
                    None,
                ),
                LightSource::Point(point) => image_filters::point_lit_diffuse(
                    Point3::new(point.x, point.y, point.z),
                    light_color,
                    surface_scale,
                    kd,
                    input,
                    None,
                ),
                LightSource::Spot(spot) => image_filters::spot_lit_diffuse(
                    Point3::new(spot.x, spot.y, spot.z),
                    Point3::new(spot.points_at_x, spot.points_at_y, spot.points_at_z),
                    spot.specular_exponent,
                    spot.limiting_cone_angle.unwrap_or(90.0),
                    light_color,
                    surface_scale,
                    kd,
                    input,
                    None,
                ),
            }
        }
        FilterEffect::SpecularLighting(specular_lighting_filter) => {
            let light_color = {
                let c =
                    color_in_space(specular_lighting_filter.lighting_color, color_space).to_rgba8();
                Color::from_argb(c.a, c.r, c.g, c.b)
            };
            let surface_scale = specular_lighting_filter.surface_scale;
            let ks = specular_lighting_filter.specular_constant;
            let shininess = specular_lighting_filter.specular_exponent;
            match &specular_lighting_filter.light_source {
                LightSource::Distant(distant) => image_filters::distant_lit_specular(
                    distant_light_direction(distant),
                    light_color,
                    surface_scale,
                    ks,
                    shininess,
                    input,
                    None,
                ),
                LightSource::Point(point) => image_filters::point_lit_specular(
                    Point3::new(point.x, point.y, point.z),
                    light_color,
                    surface_scale,
                    ks,
                    shininess,
                    input,
                    None,
                ),
                LightSource::Spot(spot) => image_filters::spot_lit_specular(
                    Point3::new(spot.x, spot.y, spot.z),
                    Point3::new(spot.points_at_x, spot.points_at_y, spot.points_at_z),
                    spot.specular_exponent,
                    spot.limiting_cone_angle.unwrap_or(90.0),
                    light_color,
                    surface_scale,
                    ks,
                    shininess,
                    input,
                    None,
                ),
            }
        }

        // These require resources or bounds that aren't available at this layer, so they are
        // not yet implemented.
        // - `Image` needs to resolve an external image by id from a resource registry.
        FilterEffect::Image(image) => {
            let bounds = sk_kurbo::rect_from(node.subregion);
            let mut recorder = skia_safe::PictureRecorder::new();
            let mut cache = SkiaSceneCache::new();
            SkiaScenePainter::new(recorder.begin_recording(bounds, false), &mut cache)
                .append_scene(image.scene.clone(), kurbo::Affine::IDENTITY);
            let picture = recorder.finish_recording_as_picture(None);
            let image = picture.and_then(|picture| image_filters::picture(picture, None));
            // The content is drawn in sRGB.
            match color_space {
                FilterColorSpace::Srgb => image,
                FilterColorSpace::LinearRgb => {
                    image_filters::color_filter(color_filters::srgb_to_linear_gamma(), image, None)
                }
            }
        }
        FilterEffect::Tile => {
            let input_node = match node.inputs.primary {
                Some(FilterInput::Result(input_id)) => Some(input_id.0),
                None => id.0.checked_sub(1),
                Some(FilterInput::Source(_)) => None,
            };
            // The source graphic fills the filter region.
            let src = match input_node.map(|id| &filter.nodes()[id as usize]) {
                Some(input) if input.region == region => input.subregion,
                _ => region,
            };
            image_filters::tile(
                sk_kurbo::rect_from(src),
                sk_kurbo::rect_from(node.subregion),
                input,
            )
        }
    };

    // If we do not implement given type of filter then the match statement above returns None
    // In that case, if we have an input then we pass that along instead. In the case of filter chains
    // with some unimplemented filters that allows the remaining filters to work
    let filter = filter.or(input_clone);
    let filter = image_filters::crop(sk_kurbo::rect_from(crop), None, filter);
    (filter, color_space)
}

/// Convert an anyrender displacement-map [`ColorChannel`] to the corresponding Skia channel.
fn to_sk_color_channel(channel: ColorChannel) -> skia_safe::ColorChannel {
    match channel {
        ColorChannel::Red => skia_safe::ColorChannel::R,
        ColorChannel::Green => skia_safe::ColorChannel::G,
        ColorChannel::Blue => skia_safe::ColorChannel::B,
        ColorChannel::Alpha => skia_safe::ColorChannel::A,
    }
}

/// Compute the direction vector towards a distant light source from its azimuth and elevation.
///
/// Angles are interpreted as degrees, following the SVG `feDistantLight` convention.
fn distant_light_direction(light: &DistantLightSource) -> Point3 {
    let azimuth = light.azimuth.to_radians();
    let elevation = light.elevation.to_radians();
    Point3::new(
        azimuth.cos() * elevation.cos(),
        azimuth.sin() * elevation.cos(),
        elevation.sin(),
    )
}

mod sk_peniko {
    use peniko::color::{AlphaColor, ColorSpaceTag, HueDirection, Srgb};
    use peniko::{
        BlendMode, Compose, Extend, Gradient, GradientKind, ImageAlphaType, ImageData, ImageFormat,
        ImageSampler, InterpolationAlphaSpace, Mix,
    };
    use peniko::{Fill, color::DynamicColor};
    use skia_safe::AlphaType as SkAlphaType;
    use skia_safe::BlendMode as SkBlendMode;
    use skia_safe::Color4f as SkColor4f;
    use skia_safe::ColorType as SkColorType;
    use skia_safe::Data as SkData;
    use skia_safe::Image as SkImage;
    use skia_safe::ImageInfo as SkImageInfo;
    use skia_safe::PathFillType as SkPathFillType;
    use skia_safe::SamplingOptions as SkSamplingOptions;
    use skia_safe::Shader as SkShader;
    use skia_safe::TileMode as SkTileMode;
    use skia_safe::gradient::Colors;
    use skia_safe::gradient_shader::interpolation::ColorSpace as SkGradientShaderColorSpace;
    use skia_safe::gradient_shader::interpolation::HueMethod as SkGradientShaderHueMethod;
    use skia_safe::shaders::{
        linear_gradient, radial_gradient, sweep_gradient, two_point_conical_gradient,
    };

    pub(super) fn image_from_image_data(image_data: &ImageData) -> SkImage {
        let image_info = SkImageInfo::new(
            (image_data.width as i32, image_data.height as i32),
            match image_data.format {
                ImageFormat::Rgba8 => SkColorType::RGBA8888,
                ImageFormat::Bgra8 => SkColorType::BGRA8888,
                _ => unreachable!(),
            },
            match image_data.alpha_type {
                ImageAlphaType::Alpha => SkAlphaType::Unpremul,
                ImageAlphaType::AlphaPremultiplied => SkAlphaType::Premul,
            },
            None,
        );
        let pixels = SkData::new_with_owner(image_data.data.clone());
        skia_safe::images::raster_from_data(&image_info, pixels, image_info.min_row_bytes())
            .unwrap()
    }

    pub(super) fn shader_from_image(
        image: SkImage,
        sampler: ImageSampler,
        brush_transform: Option<kurbo::Affine>,
    ) -> Option<SkShader> {
        let sampling = match sampler.quality {
            peniko::ImageQuality::Low => {
                SkSamplingOptions::new(skia_safe::FilterMode::Nearest, skia_safe::MipmapMode::None)
            }
            peniko::ImageQuality::Medium => SkSamplingOptions::new(
                skia_safe::FilterMode::Linear,
                skia_safe::MipmapMode::Nearest,
            ),
            peniko::ImageQuality::High => {
                SkSamplingOptions::new(skia_safe::FilterMode::Linear, skia_safe::MipmapMode::Linear)
            }
        };

        skia_safe::shaders::image(
            image,
            (
                tile_mode_from_extend(sampler.x_extend),
                tile_mode_from_extend(sampler.y_extend),
            ),
            &sampling,
            &brush_transform.map(super::sk_kurbo::matrix_from_affine),
        )
    }

    fn in_premul_from_alpha_space(
        alpha_space: InterpolationAlphaSpace,
    ) -> skia_safe::gradient_shader::interpolation::InPremul {
        use skia_safe::gradient_shader::interpolation::InPremul;
        match alpha_space {
            InterpolationAlphaSpace::Premultiplied => InPremul::Yes,
            InterpolationAlphaSpace::Unpremultiplied => InPremul::No,
        }
    }

    pub(super) fn shader_from_gradient(
        gradient: &Gradient,
        brush_transform: Option<kurbo::Affine>,
    ) -> SkShader {
        fn rad_to_deg(rad: f32) -> f32 {
            if rad == 0.0 {
                return 0.0;
            }

            rad * 180.0 / std::f32::consts::PI
        }

        match gradient.kind {
            GradientKind::Linear(linear_gradient_position) => {
                let mut colors: Vec<SkColor4f> = vec![];
                let mut positions: Vec<f32> = vec![];

                for color_stop in gradient.stops.iter() {
                    colors.push(color4f_from_dynamic_color(color_stop.color));
                    positions.push(color_stop.offset);
                }
                let start = super::sk_kurbo::pt_from(linear_gradient_position.start);
                let end = super::sk_kurbo::pt_from(linear_gradient_position.end);

                let interpolation = skia_safe::gradient_shader::Interpolation {
                    color_space: gradient_shader_cs_from_cs_tag(gradient.interpolation_cs),
                    in_premul: in_premul_from_alpha_space(gradient.interpolation_alpha_space),
                    hue_method: gradient_shader_hue_method_from_hue_direction(
                        gradient.hue_direction,
                    ),
                };

                linear_gradient(
                    (start, end),
                    &skia_safe::gradient::Gradient::new(
                        Colors::new(
                            &colors[..],
                            Some(&positions[..]),
                            tile_mode_from_extend(gradient.extend),
                            None,
                        ),
                        interpolation,
                    ),
                    &brush_transform.map(super::sk_kurbo::matrix_from_affine),
                )
                .unwrap()
            }
            GradientKind::Radial(radial_gradient_position) => {
                let mut colors: Vec<SkColor4f> = vec![];
                let mut positions: Vec<f32> = vec![];

                for color_stop in gradient.stops.iter() {
                    colors.push(color4f_from_dynamic_color(color_stop.color));
                    positions.push(color_stop.offset);
                }

                let start_center = super::sk_kurbo::pt_from(radial_gradient_position.start_center);
                let start_radius = radial_gradient_position.start_radius;
                let end_center = super::sk_kurbo::pt_from(radial_gradient_position.end_center);
                let end_radius = radial_gradient_position.end_radius;

                let interpolation = skia_safe::gradient_shader::Interpolation {
                    color_space: gradient_shader_cs_from_cs_tag(gradient.interpolation_cs),
                    in_premul: in_premul_from_alpha_space(gradient.interpolation_alpha_space),
                    hue_method: gradient_shader_hue_method_from_hue_direction(
                        gradient.hue_direction,
                    ),
                };

                let skia_gradient = skia_safe::gradient::Gradient::new(
                    Colors::new(
                        &colors[..],
                        Some(&positions[..]),
                        tile_mode_from_extend(gradient.extend),
                        None,
                    ),
                    interpolation,
                );
                let local_matrix = brush_transform.map(super::sk_kurbo::matrix_from_affine);

                // Identical circles are only a hard edge with pad extend. With repeat or
                // reflect, Skia's two-point conical gradient averages the colours into a flat
                // fill, so these stay radial bands.
                let identical_circles = start_center == end_center && start_radius == end_radius;
                if identical_circles && gradient.extend != Extend::Pad {
                    radial_gradient((start_center, start_radius), &skia_gradient, &local_matrix)
                        .unwrap()
                } else {
                    two_point_conical_gradient(
                        (start_center, start_radius),
                        (end_center, end_radius),
                        &skia_gradient,
                        &local_matrix,
                    )
                    .unwrap()
                }
            }
            GradientKind::Sweep(sweep_gradient_position) => {
                let mut colors: Vec<SkColor4f> = vec![];
                let mut positions: Vec<f32> = vec![];

                for color_stop in gradient.stops.iter() {
                    colors.push(color4f_from_dynamic_color(color_stop.color));
                    positions.push(color_stop.offset);
                }
                let center = super::sk_kurbo::pt_from(sweep_gradient_position.center);

                let interpolation = skia_safe::gradient_shader::Interpolation {
                    color_space: gradient_shader_cs_from_cs_tag(gradient.interpolation_cs),
                    in_premul: in_premul_from_alpha_space(gradient.interpolation_alpha_space),
                    hue_method: gradient_shader_hue_method_from_hue_direction(
                        gradient.hue_direction,
                    ),
                };

                sweep_gradient(
                    center,
                    (
                        rad_to_deg(sweep_gradient_position.start_angle),
                        rad_to_deg(sweep_gradient_position.end_angle),
                    ),
                    &skia_safe::gradient::Gradient::new(
                        Colors::new(
                            &colors[..],
                            Some(&positions[..]),
                            tile_mode_from_extend(gradient.extend),
                            None,
                        ),
                        interpolation,
                    ),
                    &brush_transform.map(super::sk_kurbo::matrix_from_affine),
                )
                .unwrap()
            }
        }
    }

    pub(super) fn path_fill_type_from_fill(fill: Fill) -> SkPathFillType {
        match fill {
            Fill::NonZero => SkPathFillType::Winding,
            Fill::EvenOdd => SkPathFillType::EvenOdd,
        }
    }

    pub(super) fn color4f_from_alpha_color(color: AlphaColor<Srgb>) -> SkColor4f {
        SkColor4f::new(
            color.components[0],
            color.components[1],
            color.components[2],
            color.components[3],
        )
    }

    pub(super) fn color4f_from_dynamic_color(color: DynamicColor) -> SkColor4f {
        let color = color.to_alpha_color::<Srgb>();
        SkColor4f::new(
            color.components[0],
            color.components[1],
            color.components[2],
            color.components[3],
        )
    }

    pub(super) fn gradient_shader_cs_from_cs_tag(
        color_space: ColorSpaceTag,
    ) -> SkGradientShaderColorSpace {
        match color_space {
            ColorSpaceTag::Srgb => SkGradientShaderColorSpace::SRGB,
            ColorSpaceTag::LinearSrgb => SkGradientShaderColorSpace::SRGBLinear,
            ColorSpaceTag::Lab => SkGradientShaderColorSpace::Lab,
            ColorSpaceTag::Lch => SkGradientShaderColorSpace::LCH,
            ColorSpaceTag::Hsl => SkGradientShaderColorSpace::HSL,
            ColorSpaceTag::Hwb => SkGradientShaderColorSpace::HWB,
            ColorSpaceTag::Oklab => SkGradientShaderColorSpace::OKLab,
            ColorSpaceTag::Oklch => SkGradientShaderColorSpace::OKLCH,
            ColorSpaceTag::DisplayP3 => SkGradientShaderColorSpace::DisplayP3,
            ColorSpaceTag::A98Rgb => SkGradientShaderColorSpace::A98RGB,
            ColorSpaceTag::ProphotoRgb => SkGradientShaderColorSpace::ProphotoRGB,
            ColorSpaceTag::Rec2020 => SkGradientShaderColorSpace::Rec2020,
            _ => SkGradientShaderColorSpace::SRGB, // ToDo: overview unsupported color space tags and possibly document it, for now just fallback
        }
    }

    pub(super) fn gradient_shader_hue_method_from_hue_direction(
        direction: HueDirection,
    ) -> SkGradientShaderHueMethod {
        match direction {
            HueDirection::Shorter => SkGradientShaderHueMethod::Shorter,
            HueDirection::Longer => SkGradientShaderHueMethod::Longer,
            HueDirection::Increasing => SkGradientShaderHueMethod::Increasing,
            HueDirection::Decreasing => SkGradientShaderHueMethod::Decreasing,
            _ => unreachable!(),
        }
    }

    pub(super) fn tile_mode_from_extend(extend: Extend) -> SkTileMode {
        match extend {
            Extend::Pad => SkTileMode::Clamp,
            Extend::Repeat => SkTileMode::Repeat,
            Extend::Reflect => SkTileMode::Mirror,
        }
    }

    pub(super) fn blend_mode_from(blend_mode: BlendMode) -> SkBlendMode {
        if blend_mode.mix == Mix::Normal {
            match blend_mode.compose {
                Compose::Clear => SkBlendMode::Clear,
                Compose::Copy => SkBlendMode::Src,
                Compose::Dest => SkBlendMode::Dst,
                Compose::SrcOver => SkBlendMode::SrcOver,
                Compose::DestOver => SkBlendMode::DstOver,
                Compose::SrcIn => SkBlendMode::SrcIn,
                Compose::DestIn => SkBlendMode::DstIn,
                Compose::SrcOut => SkBlendMode::SrcOut,
                Compose::DestOut => SkBlendMode::DstOut,
                Compose::SrcAtop => SkBlendMode::SrcATop,
                Compose::DestAtop => SkBlendMode::DstATop,
                Compose::Xor => SkBlendMode::Xor,
                Compose::Plus => SkBlendMode::Plus,
                Compose::PlusLighter => SkBlendMode::Plus,
            }
        } else {
            match blend_mode.mix {
                Mix::Normal => unreachable!(), // Handled above
                Mix::Multiply => SkBlendMode::Multiply,
                Mix::Screen => SkBlendMode::Screen,
                Mix::Overlay => SkBlendMode::Overlay,
                Mix::Darken => SkBlendMode::Darken,
                Mix::Lighten => SkBlendMode::Lighten,
                Mix::ColorDodge => SkBlendMode::ColorDodge,
                Mix::ColorBurn => SkBlendMode::ColorBurn,
                Mix::HardLight => SkBlendMode::HardLight,
                Mix::SoftLight => SkBlendMode::SoftLight,
                Mix::Difference => SkBlendMode::Difference,
                Mix::Exclusion => SkBlendMode::Exclusion,
                Mix::Hue => SkBlendMode::Hue,
                Mix::Saturation => SkBlendMode::Saturation,
                Mix::Color => SkBlendMode::Color,
                Mix::Luminosity => SkBlendMode::Luminosity,
            }
        }
    }
}

mod sk_kurbo {
    use kurbo::{Affine, PathEl, Point};
    use kurbo::{Rect, RoundedRect, Shape};
    use skia_safe::M44 as SkM44;
    use skia_safe::Matrix as SkMatrix;
    use skia_safe::Path as SkPath;
    use skia_safe::PathBuilder as SkPathBuilder;
    use skia_safe::Point as SkPoint;
    use skia_safe::RRect as SkRRect;
    use skia_safe::Rect as SkRect;

    pub(super) fn rect_from(rect: Rect) -> SkRect {
        SkRect::new(
            rect.x0 as f32,
            rect.y0 as f32,
            rect.x1 as f32,
            rect.y1 as f32,
        )
    }

    pub(super) fn rrect_from_non_uniform(shape: &anyrender::NonUniformRoundedRect) -> SkRRect {
        let radius = |r: kurbo::Vec2| {
            if r.x <= 0.0 || r.y <= 0.0 {
                SkPoint::new(0.0, 0.0)
            } else {
                SkPoint::new(r.x as f32, r.y as f32)
            }
        };
        let radii = &shape.radii;
        // Corner order: upper-left, upper-right, lower-right, lower-left
        SkRRect::new_rect_radii(
            rect_from(shape.rect),
            &[
                radius(radii.top_left),
                radius(radii.top_right),
                radius(radii.bottom_right),
                radius(radii.bottom_left),
            ],
        )
    }

    pub(super) fn rrect_from(rrect: RoundedRect) -> SkRRect {
        let rect = rect_from(rrect.rect());
        let radii = rrect.radii();
        // Corner order: upper-left, upper-right, lower-right, lower-left
        SkRRect::new_rect_radii(
            rect,
            &[
                SkPoint::new(radii.top_left as f32, radii.top_left as f32),
                SkPoint::new(radii.top_right as f32, radii.top_right as f32),
                SkPoint::new(radii.bottom_right as f32, radii.bottom_right as f32),
                SkPoint::new(radii.bottom_left as f32, radii.bottom_left as f32),
            ],
        )
    }

    pub(super) fn m44_from_affine(affine: Affine) -> SkM44 {
        let m = affine.as_coeffs();
        let scale_x = m[0] as f32;
        let shear_y = m[1] as f32;
        let shear_x = m[2] as f32;
        let scale_y = m[3] as f32;
        let translate_x = m[4] as f32;
        let translate_y = m[5] as f32;

        SkM44::col_major(&[
            scale_x,
            shear_y,
            0.0,
            0.0,
            shear_x,
            scale_y,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            translate_x,
            translate_y,
            0.0,
            1.0,
        ])
    }

    pub(super) fn matrix_from_affine(affine: Affine) -> SkMatrix {
        let m = affine.as_coeffs();
        let scale_x = m[0] as f32;
        let shear_y = m[1] as f32;
        let shear_x = m[2] as f32;
        let scale_y = m[3] as f32;
        let translate_x = m[4] as f32;
        let translate_y = m[5] as f32;

        SkMatrix::new_all(
            scale_x,
            shear_x,
            translate_x,
            shear_y,
            scale_y,
            translate_y,
            0.0,
            0.0,
            1.0,
        )
    }

    pub(super) fn pt_from(p: Point) -> SkPoint {
        SkPoint::new(p.x as f32, p.y as f32)
    }

    pub(super) fn path_from_shape(shape: &impl Shape) -> SkPath {
        let mut sk_path = SkPathBuilder::new();

        if let Some(path_els) = shape.as_path_slice() {
            for path_el in path_els {
                append_path_el_to_sk_path(path_el, &mut sk_path);
            }
        } else {
            for path_el in shape.path_elements(0.1) {
                append_path_el_to_sk_path(&path_el, &mut sk_path);
            }
        }

        sk_path.detach()
    }

    fn append_path_el_to_sk_path(path_el: &PathEl, sk_path: &mut SkPathBuilder) {
        match path_el {
            PathEl::MoveTo(p) => _ = sk_path.move_to(pt_from(*p)),
            PathEl::LineTo(p) => _ = sk_path.line_to(pt_from(*p)),
            PathEl::QuadTo(p1, p2) => _ = sk_path.quad_to(pt_from(*p1), pt_from(*p2)),
            PathEl::CurveTo(p1, p2, p3) => {
                _ = sk_path.cubic_to(pt_from(*p1), pt_from(*p2), pt_from(*p3))
            }
            PathEl::ClosePath => _ = sk_path.close(),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::design_coordinates;
    use skrifa::{FontRef, MetadataProvider};

    /// One `wght` axis from 100 to 900 whose default is 900 (as in Fraunces), with a non-linear
    /// `avar` map (-0.5 -> -0.8). Generated with fontTools; no glyph variations.
    const AVAR_TEST: &[u8] = include_bytes!("../tests/fonts/avar-test.ttf");

    fn normalized(weight: f32) -> Vec<i16> {
        let font = FontRef::new(AVAR_TEST).unwrap();
        let location = font.axes().location([("wght", weight)]);
        location
            .coords()
            .iter()
            .map(|coord| coord.to_bits())
            .collect()
    }

    #[test]
    fn design_coordinates_invert_avar_below_the_default() {
        for weight in [100.0, 300.0, 500.0, 700.0, 850.0] {
            let coords = design_coordinates(AVAR_TEST, 0, &normalized(weight)).unwrap();
            assert_eq!(coords.len(), 1);
            assert!(
                (coords[0].value - weight).abs() < 0.5,
                "wght {weight} came back as {}",
                coords[0].value
            );
        }
    }

    #[test]
    fn design_coordinates_skip_axes_at_their_default() {
        assert!(
            design_coordinates(AVAR_TEST, 0, &normalized(900.0))
                .unwrap()
                .is_empty()
        );
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "ios")))]
mod ct_collection_cache_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn releases_collection_once_its_faces_leave_the_cache() {
        // Keep Skia's global typeface cache from holding on to the typeface (and so the blob).
        skia_safe::graphics::set_typeface_cache_count_limit(0);
        let bytes = Arc::new(std::fs::read("/System/Library/Fonts/Helvetica.ttc").unwrap());
        let weak = Arc::downgrade(&bytes);
        let font = peniko::FontData::new(peniko::Blob::new(bytes), 1);
        let mut surface = skia_safe::surfaces::raster_n32_premul((8, 8)).unwrap();
        let mut cache = SkiaSceneCache::default();
        let typeface =
            SkiaScenePainter::new(surface.canvas(), &mut cache).get_or_cache_typeface(&font);
        assert_eq!(
            typeface.unwrap().post_script_name().as_deref(),
            Some("Helvetica-Bold")
        );
        drop(font);
        for _ in 0..10 {
            cache.next_gen();
        }
        assert!(weak.upgrade().is_some());
        cache.next_gen();
        assert!(weak.upgrade().is_none(), "blob outlived the cache");
    }
}
