use std::sync::Arc;

use anyrender::{AntiAliasing, Glyph, GlyphPixelSnap, ImageRenderer, PaintRef, PaintScene};
use anyrender_vello_cpu::VelloCpuImageRenderer;
use kurbo::{Affine, Stroke};
use peniko::{
    Blob, Color, ColorStop, Fill, FontData, Gradient, ImageAlphaType, ImageBrush, ImageData,
    ImageFormat, StyleRef,
};

const W: u32 = 120;
const H: u32 = 60;

fn roboto() -> FontData {
    static ROBOTO: &[u8] = include_bytes!("../../../assets/fonts/roboto/Roboto.ttf");
    FontData::new(Blob::new(Arc::new(ROBOTO)), 0)
}

fn glyphs() -> impl Iterator<Item = Glyph> + Clone {
    (0..4).map(|i| Glyph {
        id: 40 + i,
        x: i as f32 * 24.0,
        y: 0.0,
    })
}

fn render_glyphs<'a>(
    font: &'a FontData,
    style: impl Into<StyleRef<'a>>,
    paint: impl Into<PaintRef<'a>>,
    brush_alpha: f32,
    glyph_caching: bool,
) -> Vec<u8> {
    let style = style.into();
    let paint = paint.into();
    let mut renderer = VelloCpuImageRenderer::new(W, H);
    renderer.set_glyph_caching(glyph_caching);
    let mut buf = vec![0; (W * H * 4) as usize];
    renderer.render(
        |scene| {
            scene.draw_glyphs(
                font,
                32.0,
                GlyphPixelSnap::Hinted,
                &[],
                Default::default(),
                style,
                paint,
                brush_alpha,
                Affine::translate((10.0, 44.0)),
                None,
                glyphs(),
                AntiAliasing::Enabled,
            );
        },
        &mut buf,
    );
    buf
}

fn max_alpha(buf: &[u8]) -> u8 {
    buf.chunks_exact(4).map(|px| px[3]).max().unwrap_or(0)
}

#[test]
fn draw_glyphs_applies_brush_alpha_for_solid_gradient_and_image() {
    let font = roboto();
    let red = Color::from_rgb8(220, 40, 40);
    let stroke = Stroke::new(1.5);

    for glyph_caching in [false, true] {
        // Solid fill and stroke
        for style in [StyleRef::Fill(Fill::NonZero), StyleRef::Stroke(&stroke)] {
            let via_param = render_glyphs(&font, style, red, 0.5, glyph_caching);
            let via_color =
                render_glyphs(&font, style, red.multiply_alpha(0.5), 1.0, glyph_caching);
            assert!(max_alpha(&via_param) > 0, "glyphs should be visible");
            assert_eq!(
                via_param, via_color,
                "solid brush_alpha mismatch (glyph_caching={glyph_caching})"
            );
        }

        // Gradient
        let grad = Gradient::new_linear((0.0, 0.0), (100.0, 0.0)).with_stops([
            ColorStop::from((0.0, Color::from_rgb8(20, 90, 220))),
            ColorStop::from((1.0, Color::from_rgb8(20, 180, 140))),
        ]);
        let grad_half = grad.clone().multiply_alpha(0.5);
        let via_param = render_glyphs(&font, Fill::NonZero, &grad, 0.5, glyph_caching);
        let via_grad = render_glyphs(&font, Fill::NonZero, &grad_half, 1.0, glyph_caching);
        assert!(max_alpha(&via_param) > 0);
        assert_eq!(
            via_param, via_grad,
            "gradient brush_alpha mismatch (glyph_caching={glyph_caching})"
        );

        // Image (also verifying composition with sampler.alpha)
        let img = ImageData {
            data: Blob::from(vec![
                220, 80, 20, 255, 80, 40, 200, 255, 80, 40, 200, 255, 220, 80, 20, 255,
            ]),
            format: ImageFormat::Rgba8,
            alpha_type: ImageAlphaType::Alpha,
            width: 2,
            height: 2,
        };
        let brush = ImageBrush::new(img.clone()).with_alpha(0.8);
        let brush_half = ImageBrush::new(img).with_alpha(0.4);
        let via_param = render_glyphs(&font, Fill::NonZero, brush.as_ref(), 0.5, glyph_caching);
        let via_image = render_glyphs(
            &font,
            Fill::NonZero,
            brush_half.as_ref(),
            1.0,
            glyph_caching,
        );
        assert!(max_alpha(&via_param) > 0);
        assert_eq!(
            via_param, via_image,
            "image brush_alpha mismatch (glyph_caching={glyph_caching})"
        );
    }
}

#[test]
fn draw_glyphs_clamps_and_skips_non_positive_brush_alpha() {
    let font = roboto();
    let red = Color::from_rgb8(220, 40, 40);

    for alpha in [0.0, -0.5, f32::NAN] {
        let buf = render_glyphs(&font, Fill::NonZero, red, alpha, false);
        assert_eq!(max_alpha(&buf), 0, "alpha={alpha} should draw nothing");
    }

    let opaque = render_glyphs(&font, Fill::NonZero, red, 1.0, false);
    let clamped = render_glyphs(&font, Fill::NonZero, red, 2.5, false);
    assert_eq!(opaque, clamped, "brush_alpha > 1.0 should clamp to 1.0");
}
