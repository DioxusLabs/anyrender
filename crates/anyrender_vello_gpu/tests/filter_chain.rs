#![cfg(not(target_arch = "wasm32"))]

use std::sync::Arc;

use anyrender::filters::{Filter, FilterEffect};
use anyrender::{AntiAliasing, PaintScene};
use anyrender_vello_gpu::{ExternalTextures, ImageCache, ImageManager, VelloGpuScenePainter};
use kurbo::{Affine, Rect};
use peniko::{Color, Fill, Mix};
use vello_gpu::{RenderOptions, RenderSize, RenderTarget, RenderTargetConfig, Renderer, Scene};
use wgpu_context::{BufferRenderer, BufferRendererConfig, DeviceHandle};

const SIZE: u32 = 16;

/// Renders an opaque red square under the given stack of filter layers (the first innermost) and reads it back,
/// or `None` without a GPU.
fn render_square_under(filters: &[Filter]) -> Option<Vec<u8>> {
    let instance = wgpu::Instance::default();
    let handle = pollster::block_on(DeviceHandle::new_from_compatible_surface(
        instance, None, None, None,
    ))
    .ok()?;
    let target = BufferRenderer::new(
        BufferRendererConfig {
            width: SIZE,
            height: SIZE,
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
            width: SIZE as u16,
            height: SIZE as u16,
        },
    );
    let depth = renderer.create_depth_texture_view(&RenderSize {
        width: SIZE as u16,
        height: SIZE as u16,
    });
    let mut cache = ImageCache::default();
    let mut textures = ExternalTextures::default();
    let mut scene = Scene::new(SIZE as u16, SIZE as u16);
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
    );
    let full = Rect::new(0.0, 0.0, SIZE as f64, SIZE as f64);
    for filter in filters.iter().rev() {
        painter.push_layer(
            Fill::NonZero,
            Mix::Normal,
            1.0,
            Affine::IDENTITY,
            &full,
            Some(Arc::new(filter.clone())),
            None,
        );
    }
    painter.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgb8(255, 0, 0),
        None,
        &Rect::new(4.0, 4.0, 10.0, 10.0),
        AntiAliasing::Enabled,
    );
    for _ in filters {
        painter.pop_layer();
    }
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
    let mut pixels = vec![0; (SIZE * SIZE * 4) as usize];
    target.copy_texture_to_buffer(&mut pixels);
    Some(pixels)
}

#[test]
fn a_linear_chain_applies_every_effect_in_order() {
    let region = Rect::new(0.0, 0.0, SIZE as f64, SIZE as f64);
    let right = FilterEffect::drop_shadow(2.0, 0.0, 0.0, Color::from_rgb8(0, 0, 255));
    let down = FilterEffect::drop_shadow(0.0, 2.0, 0.0, Color::from_rgb8(0, 255, 0));
    // As a list of CSS filter functions: `drop-shadow(2px 0 blue) drop-shadow(0 2px green)`.
    let Some(chain) =
        render_square_under(&[Filter::linear_list([right.clone(), down.clone()], region)])
    else {
        eprintln!("Skipping GPU filter chain test: no adapter/device available");
        return;
    };
    // The same, one filter per layer.
    let nested =
        render_square_under(&[Filter::single(right, region), Filter::single(down, region)])
            .unwrap();
    assert_eq!(chain, nested);
    // The second shadow is of the first one's result: the blue shadow's own green shadow is there.
    let i = ((11 * SIZE + 11) * 4) as usize;
    assert_eq!(&chain[i..i + 4], &[0, 255, 0, 255]);
}
