#![cfg(not(target_arch = "wasm32"))]

use anyrender::{AntiAliasing, Glyph, GlyphPixelSnap, PaintRef, PaintScene};
use anyrender_vello_gpu::{ExternalTextures, ImageCache, ImageManager, VelloGpuScenePainter};
use kurbo::{Affine, Stroke};
use peniko::{
    Blob, Color, ColorStop, Fill, FontData, Gradient, ImageAlphaType, ImageBrush, ImageData,
    ImageFormat, StyleRef,
};
use vello_gpu::{RenderOptions, RenderSize, RenderTarget, RenderTargetConfig, Renderer, Scene};
use wgpu_context::{BufferRenderer, BufferRendererConfig, DeviceHandle};

const W: u32 = 120;
const H: u32 = 60;

fn roboto() -> FontData {
    static ROBOTO: &[u8] = include_bytes!("../../../assets/fonts/roboto/Roboto.ttf");
    FontData::new(Blob::new(std::sync::Arc::new(ROBOTO)), 0)
}

fn glyphs() -> impl Iterator<Item = Glyph> + Clone {
    (0..4).map(|i| Glyph {
        id: 40 + i,
        x: i as f32 * 24.0,
        y: 0.0,
    })
}

fn max_alpha(buf: &[u8]) -> u8 {
    buf.chunks_exact(4).map(|px| px[3]).max().unwrap_or(0)
}

#[test]
fn draw_glyphs_applies_brush_alpha() {
    let instance = wgpu::Instance::default();
    let Ok(handle) = pollster::block_on(DeviceHandle::new_from_compatible_surface(
        instance, None, None, None,
    )) else {
        eprintln!("Skipping GPU glyph brush_alpha test: no adapter/device available");
        return;
    };

    let target = BufferRenderer::new(
        BufferRendererConfig {
            width: W,
            height: H,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        },
        handle.clone(),
        0,
    );
    let (mut renderer, mut resources) = Renderer::new(
        &handle.device,
        &handle.queue,
        &RenderTargetConfig {
            format: wgpu::TextureFormat::Rgba8Unorm,
            width: W as u16,
            height: H as u16,
        },
    );
    let depth = renderer.create_depth_texture_view(&RenderSize {
        width: W as u16,
        height: H as u16,
    });
    let mut cache = ImageCache::default();
    let mut textures = ExternalTextures::default();
    let font = roboto();

    let mut render = |style: StyleRef<'_>, paint: PaintRef<'_>, brush_alpha: f32, caching: bool| {
        let mut scene = Scene::new(W as u16, H as u16);
        let mut painter = VelloGpuScenePainter::new(
            &mut scene,
            ImageManager::new(
                &mut resources,
                &handle.device,
                &handle.queue,
                &mut cache,
                &mut textures,
            ),
            &handle,
        )
        .with_glyph_caching(caching);
        painter.draw_glyphs(
            &font,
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
        drop(painter);
        let mut encoder = handle.device.create_command_encoder(&Default::default());
        renderer
            .render(
                &scene,
                &mut resources,
                &mut encoder,
                RenderTarget {
                    view: &target.target_texture_view(),
                    depth_view: Some(&depth),
                },
                textures.bindings(),
                RenderOptions::default(),
            )
            .unwrap();
        handle.queue.submit([encoder.finish()]);
        let mut buf = vec![0u8; (W * H * 4) as usize];
        target.copy_texture_to_buffer(&mut buf);
        buf
    };

    let red = Color::from_rgb8(220, 40, 40);
    let stroke = Stroke::new(1.5);

    for caching in [false, true] {
        for style in [StyleRef::Fill(Fill::NonZero), StyleRef::Stroke(&stroke)] {
            let via_param = render(style, red.into(), 0.5, caching);
            let via_color = render(style, red.multiply_alpha(0.5).into(), 1.0, caching);
            assert!(max_alpha(&via_param) > 0, "glyphs should be visible");
            assert_eq!(
                via_param, via_color,
                "solid brush_alpha mismatch (caching={caching})"
            );
        }

        let grad = Gradient::new_linear((0.0, 0.0), (100.0, 0.0)).with_stops([
            ColorStop::from((0.0, Color::from_rgb8(20, 90, 220))),
            ColorStop::from((1.0, Color::from_rgb8(20, 180, 140))),
        ]);
        let grad_half = grad.clone().multiply_alpha(0.5);
        let via_param = render(Fill::NonZero.into(), (&grad).into(), 0.5, caching);
        let via_grad = render(Fill::NonZero.into(), (&grad_half).into(), 1.0, caching);
        assert!(max_alpha(&via_param) > 0);
        assert_eq!(
            via_param, via_grad,
            "gradient brush_alpha mismatch (caching={caching})"
        );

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
        let via_param = render(Fill::NonZero.into(), brush.as_ref().into(), 0.5, caching);
        let via_image = render(
            Fill::NonZero.into(),
            brush_half.as_ref().into(),
            1.0,
            caching,
        );
        assert!(max_alpha(&via_param) > 0);
        assert_eq!(
            via_param, via_image,
            "image brush_alpha mismatch (caching={caching})"
        );
    }

    for alpha in [0.0, -0.5, f32::NAN] {
        let buf = render(Fill::NonZero.into(), red.into(), alpha, false);
        assert_eq!(max_alpha(&buf), 0, "alpha={alpha} should draw nothing");
    }

    let opaque = render(Fill::NonZero.into(), red.into(), 1.0, false);
    let clamped = render(Fill::NonZero.into(), red.into(), 2.5, false);
    assert_eq!(opaque, clamped, "brush_alpha > 1.0 should clamp to 1.0");
}
