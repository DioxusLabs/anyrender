#![cfg(all(feature = "filters", not(feature = "multithreading")))]

use std::sync::Arc;

use anyrender::filters::{Filter, FilterEffect, FilterInputs};
use anyrender::{AntiAliasing, PaintScene, render_to_buffer};
use anyrender_vello_cpu::VelloCpuImageRenderer;
use kurbo::{Affine, Rect, Vec2};
use peniko::{Color, Fill, Mix};

const SIZE: u32 = 16;

/// Renders `filter` over a full-size layer containing an opaque red square.
fn render_filter(filter: Filter) -> Vec<u8> {
    let filter = Arc::new(filter);
    let rect = Rect::new(0.0, 0.0, SIZE as f64, SIZE as f64);
    render_to_buffer::<VelloCpuImageRenderer, _>(
        |scene| {
            scene.push_layer(
                Fill::NonZero,
                Mix::Normal,
                1.0,
                Affine::IDENTITY,
                &rect,
                Some(filter.clone()),
                None,
            );
            scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::from_rgb8(255, 0, 0),
                None,
                &rect,
                AntiAliasing::Enabled,
            );
            scene.pop_layer();
        },
        SIZE,
        SIZE,
    )
}

fn pixel(buffer: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * SIZE + x) * 4) as usize;
    buffer[i..i + 4].try_into().unwrap()
}

#[test]
fn results_are_clipped_to_the_filter_region() {
    let mut filter = Filter::new(Rect::new(0.0, 0.0, 4.0, 4.0));
    filter.add(
        FilterEffect::Flood(Color::from_rgb8(0, 255, 0)),
        FilterInputs::NONE,
    );
    let buffer = render_filter(filter);
    assert_eq!(pixel(&buffer, 1, 1), [0, 255, 0, 255]);
    assert_eq!(pixel(&buffer, 9, 9), [0, 0, 0, 0]);
}

#[test]
fn source_graphic_is_clipped_to_the_filter_region() {
    let region = Rect::new(8.0, 0.0, SIZE as f64, SIZE as f64);
    let mut filter = Filter::new(region);
    filter.add(
        FilterEffect::Offset(Vec2::new(4.0, 0.0)),
        FilterInputs::NONE,
    );
    let buffer = render_filter(filter);
    assert_eq!(pixel(&buffer, 4, 8), [0, 0, 0, 0]);
    assert_eq!(pixel(&buffer, 10, 8), [0, 0, 0, 0]);
    assert_eq!(pixel(&buffer, 13, 8), [255, 0, 0, 255]);
}

/// Renders an opaque red square in the middle of the canvas under the given stack of filters, the first innermost.
fn render_square_under(filters: &[Filter]) -> Vec<u8> {
    let full = Rect::new(0.0, 0.0, SIZE as f64, SIZE as f64);
    render_to_buffer::<VelloCpuImageRenderer, _>(
        |scene| {
            for filter in filters.iter().rev() {
                scene.push_layer(
                    Fill::NonZero,
                    Mix::Normal,
                    1.0,
                    Affine::IDENTITY,
                    &full,
                    Some(Arc::new(filter.clone())),
                    None,
                );
            }
            scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::from_rgb8(255, 0, 0),
                None,
                &Rect::new(4.0, 4.0, 10.0, 10.0),
                AntiAliasing::Enabled,
            );
            for _ in filters {
                scene.pop_layer();
            }
        },
        SIZE,
        SIZE,
    )
}

#[test]
fn a_linear_chain_applies_every_effect_in_order() {
    let region = Rect::new(0.0, 0.0, SIZE as f64, SIZE as f64);
    let right = FilterEffect::drop_shadow(2.0, 0.0, 0.0, Color::from_rgb8(0, 0, 255));
    let down = FilterEffect::drop_shadow(0.0, 2.0, 0.0, Color::from_rgb8(0, 255, 0));
    // As a list of CSS filter functions: `drop-shadow(2px 0 blue) drop-shadow(0 2px green)`.
    let chain = render_square_under(&[Filter::linear_list([right.clone(), down.clone()], region)]);
    // The same, one filter per layer.
    let nested =
        render_square_under(&[Filter::single(right, region), Filter::single(down, region)]);
    assert_eq!(chain, nested);
    // The second shadow is of the first one's result: the blue shadow's own green shadow is there.
    assert_eq!(pixel(&chain, 11, 11), [0, 255, 0, 255]);
}
