use std::sync::Arc;

use anyrender::{AntiAliasing, Glyph, GlyphBaselineSnap, PaintScene, render_to_buffer};
use anyrender_skia::SkiaImageRenderer;
use kurbo::Affine;
use peniko::{Blob, Color, Fill, FontData};

const W: u32 = 120;
const H: u32 = 60;

/// The alpha-weighted mean y of a glyph run drawn `dy` px below a whole-pixel baseline.
fn ink_center_y(font: &FontData, dy: f64, baseline_snap: GlyphBaselineSnap) -> f64 {
    let buf = render_to_buffer::<SkiaImageRenderer, _>(
        |scene| {
            scene.draw_glyphs(
                font,
                24.0,
                true,
                &[],
                Default::default(),
                Fill::NonZero,
                Color::WHITE,
                1.0,
                Affine::translate((10.0, 40.0 + dy)),
                None,
                (0..4).map(|i| Glyph {
                    id: 40 + i,
                    x: i as f32 * 24.0,
                    y: 0.0,
                }),
                AntiAliasing::Enabled,
                baseline_snap,
            );
        },
        W,
        H,
    );
    let (mut ink, mut moment) = (0.0, 0.0);
    for (i, px) in buf.as_chunks::<4>().0.iter().enumerate() {
        let alpha = f64::from(px[3]);
        ink += alpha;
        moment += alpha * (i as u32 / W) as f64;
    }
    assert!(ink > 0.0);
    moment / ink
}

#[test]
fn baselines_move_continuously_without_baseline_snap() {
    static ROBOTO: &[u8] = include_bytes!("../../../assets/fonts/roboto/Roboto.ttf");
    let font = FontData::new(Blob::new(Arc::new(ROBOTO)), 0);
    let center = |dy, baseline_snap| ink_center_y(&font, dy, baseline_snap);

    let snapped = center(0.0, GlyphBaselineSnap::Enabled);
    assert_eq!(center(0.25, GlyphBaselineSnap::Enabled), snapped);

    // Skia places unsnapped glyphs on a quarter pixel grid, and CoreText's rasterization changes
    // with the subpixel offset, so only check that each quarter step moves the run part of a pixel.
    let unsnapped = center(0.0, GlyphBaselineSnap::Disabled);
    let mut previous = 0.0;
    for dy in [0.25, 0.5, 0.75] {
        let moved = center(dy, GlyphBaselineSnap::Disabled) - unsnapped;
        assert!(previous < moved && moved < 1.0, "moved {moved} for {dy}");
        previous = moved;
    }
}
