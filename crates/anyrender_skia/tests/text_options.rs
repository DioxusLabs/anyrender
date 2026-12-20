use std::sync::Arc;

use anyrender::{AntiAliasing, Glyph, GlyphPixelSnap, ImageRenderer, PaintScene};
use anyrender_skia::{
    SkiaImageRenderer, SkiaRendererOptions, SkiaSceneCache, SkiaScenePainter, SkiaTextOptions,
};
use kurbo::Affine;
use peniko::{Blob, Color, Fill, FontData};
use skia_safe::{
    AlphaType, ColorType, FontHinting, ImageInfo, PixelGeometry, font::Edging, surfaces,
};

const W: u32 = 160;
const H: u32 = 48;

fn roboto_font() -> FontData {
    static ROBOTO: &[u8] = include_bytes!("../../../assets/fonts/roboto/Roboto.ttf");
    FontData::new(Blob::new(Arc::new(ROBOTO)), 0)
}

fn draw_sample_run(scene: &mut SkiaScenePainter<'_>, font: &FontData, font_size: f32) {
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::BLACK,
        None,
        &kurbo::Rect::new(0.0, 0.0, f64::from(W), f64::from(H)),
        AntiAliasing::Disabled,
    );
    scene.draw_glyphs(
        font,
        font_size,
        GlyphPixelSnap::Hinted,
        &[],
        Default::default(),
        Fill::NonZero,
        Color::WHITE,
        1.0,
        Affine::translate((8.0, 32.0)),
        None,
        (0..6).map(|i| Glyph {
            id: 40 + i,
            x: i as f32 * font_size * 0.7,
            y: 0.0,
        }),
        AntiAliasing::Enabled,
    );
}

#[test]
fn text_options_builders_and_surface_props() {
    let defaults = SkiaTextOptions::default();
    assert_eq!(defaults, SkiaTextOptions::new());
    assert_eq!(defaults.edging, Edging::SubpixelAntiAlias);
    assert_eq!(defaults.pixel_geometry, None);
    assert_eq!(defaults.hinting, None);
    assert_eq!(defaults.force_auto_hinting_max_size, None);

    let grayscale = SkiaTextOptions::grayscale()
        .hinting(Some(FontHinting::Slight))
        .force_auto_hinting_max_size(Some(16.0))
        .contrast_and_gamma(Some((0.25, 1.2)));
    assert_eq!(grayscale.edging, Edging::AntiAlias);
    assert_eq!(grayscale.pixel_geometry, Some(PixelGeometry::Unknown));
    assert_eq!(grayscale.hinting, Some(FontHinting::Slight));
    assert_eq!(grayscale.force_auto_hinting_max_size, Some(16.0));
    assert_eq!(grayscale.contrast_and_gamma, Some((0.25, 1.2)));

    let props = grayscale.surface_props();
    assert_eq!(props.pixel_geometry(), PixelGeometry::Unknown);

    let renderer_opts = SkiaRendererOptions::new().text(grayscale);
    assert_eq!(renderer_opts.text, grayscale);
}

#[test]
fn grayscale_options_produce_no_subpixel_color_fringes() {
    let font = roboto_font();
    let text = SkiaTextOptions::grayscale()
        .hinting(Some(FontHinting::Slight))
        .force_auto_hinting_max_size(Some(16.0))
        .contrast_and_gamma(Some((0.25, 1.2)));

    let mut renderer = SkiaImageRenderer::with_text_options(W, H, text);
    let mut buf = Vec::new();
    renderer.render_to_vec(|scene| draw_sample_run(scene, &font, 14.0), &mut buf);

    let mut non_black = 0usize;
    let mut antialiased_gray = 0usize;
    for px in buf.chunks_exact(4) {
        assert_eq!(
            px[0], px[1],
            "expected grayscale pixels with no RGB fringing, got {px:?}"
        );
        assert_eq!(
            px[1], px[2],
            "expected grayscale pixels with no RGB fringing, got {px:?}"
        );
        if px[0] > 0 {
            non_black += 1;
            if px[0] < 255 {
                antialiased_gray += 1;
            }
        }
    }
    assert!(non_black > 0, "expected rendered glyph ink");
    assert!(antialiased_gray > 0, "expected anti-aliased edge pixels");
}

#[test]
fn shared_scene_cache_respects_text_options() {
    let font = roboto_font();
    let info = ImageInfo::new(
        (W as i32, H as i32),
        ColorType::RGBA8888,
        AlphaType::Opaque,
        None,
    );
    let mut cache = SkiaSceneCache::new();

    let render_with = |cache: &mut SkiaSceneCache, opts: SkiaTextOptions| -> Vec<u8> {
        let mut buf = vec![0u8; info.compute_min_byte_size()];
        let props = opts.surface_props();
        let mut surface = surfaces::wrap_pixels(&info, &mut buf[..], None, Some(&props)).unwrap();
        let mut painter = SkiaScenePainter::new(surface.canvas(), cache).with_text_options(opts);
        draw_sample_run(&mut painter, &font, 14.0);
        buf
    };

    let aliased_buf = render_with(&mut cache, SkiaTextOptions::new().edging(Edging::Alias));
    let grayscale_buf = render_with(&mut cache, SkiaTextOptions::grayscale());

    assert!(
        aliased_buf
            .chunks_exact(4)
            .all(|px| px[0] == 0 || px[0] == 255),
        "aliased text should produce strictly binary coverage"
    );
    assert!(
        grayscale_buf
            .chunks_exact(4)
            .any(|px| px[0] > 0 && px[0] < 255),
        "grayscale text using the same SkiaSceneCache must not reuse the aliased cached font"
    );
}
