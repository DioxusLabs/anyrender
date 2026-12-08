//! Translate AnyRender's filter graph to filtra and evaluate it on tiny-skia pixmaps.

use anyrender::Filter;
use anyrender::filters::{
    BlendMode, EdgeMode, FilterColorSpace, FilterEffect, FilterImage, FilterInput, FilterSource,
    component_transfer::TransferFunction, composite::CompositeOperator, displacement::ColorChannel,
    lighting::LightSource, morphology::MorphologyOperator, turbulence::TurbulenceType,
};
use filtra::cpu::{BufferPool, PixmapMut};
use filtra::types::{self as ft, Input, Node, Primitive};
use kurbo::{Affine, Rect};
use peniko::Color;
use tiny_skia::Pixmap;

/// Applies `filter` to a pixmap in the layer's scale-only filter space.
pub(crate) fn apply(filter: &Filter, transform: Affine, pixmap: &mut Pixmap) {
    let nodes = filter.nodes();
    if nodes.is_empty() {
        return;
    }
    let output = usize::from(filter.output().0).min(nodes.len() - 1);
    let nodes = &nodes[..=output];
    let region = nodes
        .iter()
        .map(|node| node.region)
        .filter(|rect| rect.width() > 0.0 && rect.height() > 0.0)
        .reduce(|a, b| a.union(b))
        .unwrap_or(Rect::ZERO);
    let mut graph = ft::Filter::new(to_rect(region));
    let mut results = Vec::with_capacity(nodes.len());
    for (index, node) in nodes.iter().enumerate() {
        let (primitive, arity) = convert_effect(&node.effect);
        let inputs = [&node.inputs.primary, &node.inputs.secondary];
        let inputs = inputs[..arity].iter().map(|input| {
            let source = |alpha| {
                let input = if alpha {
                    Input::SourceAlpha
                } else {
                    Input::SourceGraphic
                };
                (input, region)
            };
            let resolved = match input {
                None => Some(
                    index
                        .checked_sub(1)
                        .map_or_else(|| source(false), |i| results[i]),
                ),
                Some(FilterInput::Result(id)) => results.get(usize::from(id.0)).copied(),
                Some(FilterInput::Source(FilterSource::SourceGraphic)) => Some(source(false)),
                Some(FilterInput::Source(FilterSource::SourceAlpha)) => Some(source(true)),
                Some(FilterInput::Source(_)) => None,
            };
            let Some((input, bounds)) = resolved else {
                let mut transparent = Node::new(
                    Primitive::Flood(ft::Flood {
                        opacity: 0.0,
                        ..Default::default()
                    }),
                    [],
                );
                transparent.subregion = to_rect(node.region).into();
                return graph.push(transparent);
            };

            // filtra has one filter region. Clip inputs crossing into a narrower region before
            // effects such as offsets and blurs can sample pixels outside that filter's region.
            let clipped = bounds.intersect(node.region);
            if clipped != bounds {
                let mut clip =
                    Node::new(Primitive::Offset(ft::Offset { dx: 0.0, dy: 0.0 }), [input]);
                clip.subregion = to_rect(clipped).into();
                graph.push(clip)
            } else {
                input
            }
        });
        let mut lowered = Node::new(primitive, inputs);
        let subregion = node.subregion.intersect(node.region);
        lowered.subregion = to_rect(subregion).into();
        lowered.color_interpolation = match node.color_space {
            FilterColorSpace::Srgb => ft::ColorInterpolation::Srgb,
            FilterColorSpace::LinearRgb => ft::ColorInterpolation::LinearRgb,
        };
        results.push((graph.push(lowered), subregion));
    }

    let [sx, _, _, sy, tx, ty] = transform.as_coeffs();
    let (width, height) = (pixmap.width(), pixmap.height());
    filtra::apply(
        &graph,
        PixmapMut::from_data(pixmap.data_mut(), width, height),
        &mut BufferPool::new(0),
        filtra::Transform::new(sx as f32, sy as f32, tx as f32, ty as f32),
        |image, _, rect, data| {
            // AnyRender's image scene is already positioned in user space.
            let local = Affine::translate((-f64::from(rect.x0), -f64::from(rect.y0))) * transform;
            let mut painter = crate::TinySkiaScenePainter::new(rect.width(), rect.height());
            image.scene.replay(&mut painter, local);
            data.copy_from_slice(painter.pixmap().data());
        },
    );
}

pub(crate) fn blur(pixmap: &mut Pixmap, std_dx: f64, std_dy: f64) {
    let (width, height) = (pixmap.width(), pixmap.height());
    let mut filter = ft::Filter::<()>::new(ft::Rect::new(0.0, 0.0, width as f32, height as f32));
    filter.push(Node::new(
        Primitive::GaussianBlur(ft::GaussianBlur {
            std_dev_x: std_dx as f32,
            std_dev_y: std_dy as f32,
            ..Default::default()
        }),
        [Input::SourceGraphic],
    ));
    filtra::apply(
        &filter,
        PixmapMut::from_data(pixmap.data_mut(), width, height),
        &mut BufferPool::new(0),
        filtra::Transform::new(1.0, 1.0, 0.0, 0.0),
        |_, _, _, _| {},
    );
}

fn to_rect(rect: Rect) -> ft::Rect {
    ft::Rect::new(
        rect.x0 as f32,
        rect.y0 as f32,
        rect.width() as f32,
        rect.height() as f32,
    )
}

fn convert_effect(effect: &FilterEffect) -> (Primitive<&FilterImage>, usize) {
    match effect {
        FilterEffect::Flood(color) => (
            Primitive::Flood(ft::Flood {
                color: to_color(*color),
                opacity: 1.0,
            }),
            0,
        ),
        FilterEffect::GaussianBlur(blur) => (
            Primitive::GaussianBlur(ft::GaussianBlur {
                std_dev_x: blur.std_deviation_x,
                std_dev_y: blur.std_deviation_y,
                edge_mode: edge_mode(blur.edge_mode),
            }),
            1,
        ),
        FilterEffect::DropShadow(shadow) => (
            Primitive::DropShadow(ft::DropShadow {
                dx: shadow.dx,
                dy: shadow.dy,
                std_dev_x: shadow.std_deviation_x,
                std_dev_y: shadow.std_deviation_y,
                color: to_color(shadow.color),
                opacity: 1.0,
            }),
            1,
        ),
        FilterEffect::ColorMatrix(matrix) => {
            (Primitive::ColorMatrix(ft::ColorMatrix::Matrix(matrix.0)), 1)
        }
        FilterEffect::Offset(offset) => (
            Primitive::Offset(ft::Offset {
                dx: offset.x as f32,
                dy: offset.y as f32,
            }),
            1,
        ),
        FilterEffect::Composite(operator) => (
            Primitive::Composite(ft::Composite {
                operator: match operator {
                    CompositeOperator::Over => ft::CompositeOperator::Over,
                    CompositeOperator::In => ft::CompositeOperator::In,
                    CompositeOperator::Out => ft::CompositeOperator::Out,
                    CompositeOperator::Atop => ft::CompositeOperator::Atop,
                    CompositeOperator::Xor => ft::CompositeOperator::Xor,
                    CompositeOperator::Lighter => ft::CompositeOperator::Lighter,
                    CompositeOperator::Arithmetic(k) => ft::CompositeOperator::Arithmetic {
                        k1: k.k1,
                        k2: k.k2,
                        k3: k.k3,
                        k4: k.k4,
                    },
                },
            }),
            2,
        ),
        FilterEffect::Blend(mode) => (
            Primitive::Blend(ft::Blend {
                mode: blend_mode(*mode),
                no_composite: false,
            }),
            2,
        ),
        FilterEffect::Morphology(morphology) => (
            Primitive::Morphology(ft::Morphology {
                operator: match morphology.operator {
                    MorphologyOperator::Erode => ft::MorphologyOperator::Erode,
                    MorphologyOperator::Dilate => ft::MorphologyOperator::Dilate,
                },
                radius_x: morphology.radius_x,
                radius_y: morphology.radius_y,
            }),
            1,
        ),
        FilterEffect::ConvolveMatrix(kernel) => (
            Primitive::ConvolveMatrix(ft::ConvolveMatrix {
                order_x: kernel.columns,
                order_y: kernel.rows,
                kernel: kernel.values.clone(),
                divisor: Some(kernel.divisor),
                bias: kernel.bias,
                target_x: i32::try_from(kernel.target_x).ok(),
                target_y: i32::try_from(kernel.target_y).ok(),
                edge_mode: edge_mode(kernel.edge_mode),
                kernel_unit_length: None,
                preserve_alpha: kernel.preserve_alpha,
            }),
            1,
        ),
        FilterEffect::Turbulence(turbulence) => (
            Primitive::Turbulence(ft::Turbulence {
                base_frequency_x: turbulence.base_frequency_x,
                base_frequency_y: turbulence.base_frequency_y,
                num_octaves: turbulence.num_octaves.min(i32::MAX as u32) as i32,
                seed: turbulence.seed,
                kind: match turbulence.turbulence_type {
                    TurbulenceType::FractalNoise => ft::TurbulenceType::FractalNoise,
                    TurbulenceType::Turbulence => ft::TurbulenceType::Turbulence,
                },
                stitch_tiles: turbulence.stitch_tiles,
            }),
            0,
        ),
        FilterEffect::DisplacementMap(displacement) => (
            Primitive::DisplacementMap(ft::DisplacementMap {
                scale: displacement.scale,
                x_channel: channel(displacement.x_channel),
                y_channel: channel(displacement.y_channel),
            }),
            2,
        ),
        FilterEffect::ComponentTransfer(transfer) => (
            Primitive::ComponentTransfer(ft::ComponentTransfer {
                red: transfer_function(&transfer.red_function),
                green: transfer_function(&transfer.green_function),
                blue: transfer_function(&transfer.blue_function),
                alpha: transfer_function(&transfer.alpha_function),
            }),
            1,
        ),
        FilterEffect::Image(image) => (Primitive::Image(image), 0),
        FilterEffect::Tile => (Primitive::Tile(ft::Tile), 1),
        FilterEffect::DiffuseLighting(lighting) => (
            Primitive::DiffuseLighting(ft::DiffuseLighting {
                surface_scale: lighting.surface_scale,
                diffuse_constant: lighting.diffuse_constant,
                kernel_unit_length: Some((
                    lighting.kernel_unit_length,
                    lighting.kernel_unit_length,
                )),
                light_source: light_source(&lighting.light_source),
                lighting_color: to_color(lighting.lighting_color),
            }),
            1,
        ),
        FilterEffect::SpecularLighting(lighting) => (
            Primitive::SpecularLighting(ft::SpecularLighting {
                surface_scale: lighting.surface_scale,
                specular_constant: lighting.specular_constant,
                specular_exponent: lighting.specular_exponent,
                kernel_unit_length: Some((
                    lighting.kernel_unit_length,
                    lighting.kernel_unit_length,
                )),
                light_source: light_source(&lighting.light_source),
                lighting_color: to_color(lighting.lighting_color),
            }),
            1,
        ),
    }
}

fn to_color(color: Color) -> ft::Color {
    let [r, g, b, a] = color.components;
    ft::Color::new(r, g, b, a)
}

fn edge_mode(mode: EdgeMode) -> ft::EdgeMode {
    match mode {
        EdgeMode::Duplicate => ft::EdgeMode::Duplicate,
        EdgeMode::Wrap => ft::EdgeMode::Wrap,
        EdgeMode::Mirror => ft::EdgeMode::Mirror,
        EdgeMode::None => ft::EdgeMode::None,
    }
}

fn blend_mode(mode: BlendMode) -> ft::BlendMode {
    #[allow(deprecated)]
    match mode {
        BlendMode::Normal => ft::BlendMode::Normal,
        BlendMode::Multiply => ft::BlendMode::Multiply,
        BlendMode::Screen => ft::BlendMode::Screen,
        BlendMode::Overlay => ft::BlendMode::Overlay,
        BlendMode::Darken => ft::BlendMode::Darken,
        BlendMode::Lighten => ft::BlendMode::Lighten,
        BlendMode::ColorDodge => ft::BlendMode::ColorDodge,
        BlendMode::ColorBurn => ft::BlendMode::ColorBurn,
        BlendMode::HardLight => ft::BlendMode::HardLight,
        BlendMode::SoftLight => ft::BlendMode::SoftLight,
        BlendMode::Difference => ft::BlendMode::Difference,
        BlendMode::Exclusion => ft::BlendMode::Exclusion,
        BlendMode::Hue => ft::BlendMode::Hue,
        BlendMode::Saturation => ft::BlendMode::Saturation,
        BlendMode::Color => ft::BlendMode::Color,
        BlendMode::Luminosity => ft::BlendMode::Luminosity,
    }
}

fn channel(channel: ColorChannel) -> ft::ColorChannel {
    match channel {
        ColorChannel::Red => ft::ColorChannel::R,
        ColorChannel::Green => ft::ColorChannel::G,
        ColorChannel::Blue => ft::ColorChannel::B,
        ColorChannel::Alpha => ft::ColorChannel::A,
    }
}

fn transfer_function(function: &TransferFunction) -> ft::TransferFunction {
    match function {
        TransferFunction::Identity => ft::TransferFunction::Identity,
        TransferFunction::Table(table) => ft::TransferFunction::Table(table.to_vec()),
        TransferFunction::Discrete(table) => ft::TransferFunction::Discrete(table.to_vec()),
        TransferFunction::Linear(p) => ft::TransferFunction::Linear {
            slope: p.slope,
            intercept: p.intercept,
        },
        TransferFunction::Gamma(p) => ft::TransferFunction::Gamma {
            amplitude: p.amplitude,
            exponent: p.exponent,
            offset: p.offset,
        },
    }
}

fn light_source(light: &LightSource) -> ft::LightSource {
    match light {
        LightSource::Distant(l) => ft::LightSource::Distant(ft::DistantLight {
            azimuth: l.azimuth,
            elevation: l.elevation,
        }),
        LightSource::Point(l) => ft::LightSource::Point(ft::PointLight {
            x: l.x,
            y: l.y,
            z: l.z,
        }),
        LightSource::Spot(l) => ft::LightSource::Spot(ft::SpotLight {
            x: l.x,
            y: l.y,
            z: l.z,
            points_at_x: l.points_at_x,
            points_at_y: l.points_at_y,
            points_at_z: l.points_at_z,
            specular_exponent: l.specular_exponent,
            limiting_cone_angle: l.limiting_cone_angle,
        }),
    }
}
