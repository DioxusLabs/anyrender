// Copyright 2024 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Conversion of [`usvg::filter::Filter`] chains into an [`anyrender::Filter`] graph.
//!
//! The resulting graph is attached to a layer via [`anyrender::PaintScene::push_layer`].
//! Whether (and how faithfully) the filter is actually applied depends on the backend.
//!
//! Primitive subregions are resolved by usvg's filter graph.
//!
//! Known approximations (accepted silently):
//!
//! - `feConvolveMatrix` `kernelUnitLength` is ignored.
//!
//! Filters that cannot be expressed at all (see [`convert_primitive`]) cause the whole
//! conversion to fail, in which case the caller falls back to the error handler and
//! renders the group unfiltered.

use anyrender::filters::{
    EdgeMode, Filter, FilterColorSpace, FilterEffect, FilterId, FilterImage, FilterInput,
    FilterInputs, FilterSource,
    blur::GaussianBlurFilter,
    color_transformation::ColorMatrix,
    component_transfer::{
        ComponentTransferFilter, GammaTransferFunction, LinearTransferFunction, TransferFunction,
    },
    composite::{ArithmeticCompositeOperator, CompositeOperator},
    convolution::ConvolutionKernel,
    displacement::{ColorChannel, DisplacementMapFilter},
    lighting::{
        DiffuseLightingFilter, DistantLightSource, LightSource, PointLightSource,
        SpecularLightingFilter, SpotLightSource,
    },
    morphology::{MorphologyFilter, MorphologyOperator},
    shadow::DropShadow,
    turbulence::{TurbulenceFilter, TurbulenceType},
};
use kurbo::{Affine, Rect, Vec2};
use peniko::{Color, Mix};
use std::sync::Arc;
use usvg::filtra_types::{self as svg, Input, Primitive};

/// Convert a chain of usvg filters (an element may have multiple filters applied
/// in sequence) into a single [`anyrender::Filter`] graph.
///
/// Returns `None` if any primitive cannot be expressed with [`FilterEffect`].
pub(crate) fn to_anyrender_filter(filters: &[Arc<usvg::filter::Filter>]) -> Option<Filter> {
    let mut graph = Filter::new(to_rect(filters.first()?.region));
    // Output of the previous filter in the chain. It acts as `SourceGraphic`
    // for the next filter.
    let mut chain_input: Option<FilterId> = None;
    for filter in filters {
        chain_input = Some(convert_filter(&mut graph, filter, chain_input)?);
    }
    Some(graph)
}

/// Convert a single usvg filter, appending its primitives to `graph`.
///
/// Returns the [`FilterId`] of the filter's result.
fn convert_filter(
    graph: &mut Filter,
    filter: &usvg::filter::Filter,
    chain_input: Option<FilterId>,
) -> Option<FilterId> {
    graph.set_region(to_rect(filter.region));
    let mut ctx = FilterContext {
        graph,
        chain_input,
        source_alpha: None,
        results: Vec::with_capacity(filter.nodes().len()),
        color_space: FilterColorSpace::default(),
        subregion: to_rect(filter.region),
    };

    for (node, subregion) in filter.nodes().iter().zip(filter.subregions()) {
        ctx.color_space = match node.color_interpolation {
            svg::ColorInterpolation::Srgb | svg::ColorInterpolation::Auto => FilterColorSpace::Srgb,
            svg::ColorInterpolation::LinearRgb => FilterColorSpace::LinearRgb,
        };
        ctx.subregion = to_rect(subregion);
        let id = convert_primitive(&mut ctx, node)?;
        ctx.results.push(id);
    }

    ctx.results.last().copied()
}

fn to_rect(rect: svg::Rect) -> Rect {
    let x = f64::from(rect.x);
    let y = f64::from(rect.y);
    if rect.width <= 0.0 || rect.height <= 0.0 {
        return Rect::new(x, y, x, y);
    }
    // Compute edges at usvg's precision before widening them to user space.
    Rect::new(
        x,
        y,
        f64::from(rect.x + rect.width),
        f64::from(rect.y + rect.height),
    )
}

struct FilterContext<'a> {
    graph: &'a mut Filter,
    /// Result of the previous filter in a filter chain (acts as `SourceGraphic`).
    chain_input: Option<FilterId>,
    /// Memoized `SourceAlpha` node derived from `chain_input`.
    source_alpha: Option<FilterId>,
    /// The graph node id of each converted usvg primitive.
    results: Vec<FilterId>,
    /// Color space of the primitive being converted.
    color_space: FilterColorSpace,
    /// Subregion of the primitive being converted.
    subregion: Rect,
}

impl FilterContext<'_> {
    fn add(&mut self, effect: FilterEffect, inputs: FilterInputs) -> FilterId {
        self.graph
            .add_with_subregion(effect, inputs, self.color_space, Some(self.subregion))
    }

    fn resolve_input(&mut self, input: Input) -> FilterInput {
        match input {
            Input::SourceGraphic => match self.chain_input {
                Some(id) => FilterInput::Result(id),
                None => FilterInput::Source(FilterSource::SourceGraphic),
            },
            Input::SourceAlpha => match self.chain_input {
                Some(id) => {
                    let alpha_id = *self.source_alpha.get_or_insert_with(|| {
                        self.graph.add(
                            FilterEffect::ColorMatrix(ColorMatrix::SOURCE_ALPHA),
                            FilterInputs::single(FilterInput::Result(id)),
                        )
                    });
                    FilterInput::Result(alpha_id)
                }
                None => FilterInput::Source(FilterSource::SourceAlpha),
            },
            Input::Result(index) => FilterInput::Result(self.results[index]),
        }
    }
}

/// Convert a single filter primitive, appending it (and any helper nodes) to the graph.
///
/// Returns `None` for primitives that cannot be expressed.
fn convert_primitive(
    ctx: &mut FilterContext<'_>,
    node: &svg::Node<usvg::Group>,
) -> Option<FilterId> {
    let id = match &node.primitive {
        Primitive::Blend(fe) => {
            if fe.no_composite {
                return None;
            }
            let input1 = ctx.resolve_input(node.inputs[0]);
            let input2 = ctx.resolve_input(node.inputs[1]);
            ctx.add(
                FilterEffect::Blend(to_mix(fe.mode)),
                FilterInputs::dual(input1, input2),
            )
        }
        Primitive::ColorMatrix(fe) => {
            let matrix = to_color_matrix(fe);
            let input = ctx.resolve_input(node.inputs[0]);
            ctx.add(
                FilterEffect::ColorMatrix(matrix),
                FilterInputs::single(input),
            )
        }
        Primitive::ComponentTransfer(fe) => {
            let filter = ComponentTransferFilter {
                red_function: to_transfer_function(&fe.red),
                green_function: to_transfer_function(&fe.green),
                blue_function: to_transfer_function(&fe.blue),
                alpha_function: to_transfer_function(&fe.alpha),
            };
            let input = ctx.resolve_input(node.inputs[0]);
            ctx.add(
                FilterEffect::ComponentTransfer(filter),
                FilterInputs::single(input),
            )
        }
        Primitive::Composite(fe) => {
            let operator = match fe.operator {
                svg::CompositeOperator::Over => CompositeOperator::Over,
                svg::CompositeOperator::In => CompositeOperator::In,
                svg::CompositeOperator::Out => CompositeOperator::Out,
                svg::CompositeOperator::Atop => CompositeOperator::Atop,
                svg::CompositeOperator::Xor => CompositeOperator::Xor,
                svg::CompositeOperator::Lighter => CompositeOperator::Lighter,
                svg::CompositeOperator::Arithmetic { k1, k2, k3, k4 } => {
                    CompositeOperator::Arithmetic(ArithmeticCompositeOperator { k1, k2, k3, k4 })
                }
            };
            let input1 = ctx.resolve_input(node.inputs[0]);
            let input2 = ctx.resolve_input(node.inputs[1]);
            ctx.add(
                FilterEffect::Composite(operator),
                FilterInputs::dual(input1, input2),
            )
        }
        Primitive::ConvolveMatrix(fe) => {
            let input = ctx.resolve_input(node.inputs[0]);
            let effect = to_convolution(fe).map_or(
                FilterEffect::Offset(Vec2::ZERO),
                FilterEffect::ConvolveMatrix,
            );
            ctx.add(effect, FilterInputs::single(input))
        }
        Primitive::DiffuseLighting(fe) => {
            let filter = DiffuseLightingFilter {
                surface_scale: fe.surface_scale,
                diffuse_constant: fe.diffuse_constant,
                kernel_unit_length: 1.0,
                light_source: to_light_source(fe.light_source),
                lighting_color: to_color(fe.lighting_color, 1.0).with_alpha(1.0),
            };
            let input = ctx.resolve_input(node.inputs[0]);
            ctx.add(
                FilterEffect::DiffuseLighting(filter),
                FilterInputs::single(input),
            )
        }
        Primitive::SpecularLighting(fe) => {
            let filter = SpecularLightingFilter {
                surface_scale: fe.surface_scale,
                specular_constant: fe.specular_constant,
                specular_exponent: fe.specular_exponent,
                kernel_unit_length: 1.0,
                light_source: to_light_source(fe.light_source),
                lighting_color: to_color(fe.lighting_color, 1.0).with_alpha(1.0),
            };
            let input = ctx.resolve_input(node.inputs[0]);
            ctx.add(
                FilterEffect::SpecularLighting(filter),
                FilterInputs::single(input),
            )
        }
        Primitive::DisplacementMap(fe) => {
            let filter = DisplacementMapFilter {
                scale: fe.scale,
                x_channel: to_color_channel(fe.x_channel),
                y_channel: to_color_channel(fe.y_channel),
            };
            let input1 = ctx.resolve_input(node.inputs[0]);
            let input2 = ctx.resolve_input(node.inputs[1]);
            ctx.add(
                FilterEffect::DisplacementMap(filter),
                FilterInputs::dual(input1, input2),
            )
        }
        Primitive::DropShadow(fe) => {
            let effect = FilterEffect::DropShadow(DropShadow {
                dx: fe.dx,
                dy: fe.dy,
                std_deviation_x: fe.std_dev_x.max(0.0),
                std_deviation_y: fe.std_dev_y.max(0.0),
                color: to_color(fe.color, fe.opacity),
                edge_mode: EdgeMode::None,
            });
            let input = ctx.resolve_input(node.inputs[0]);
            ctx.add(effect, FilterInputs::single(input))
        }
        Primitive::Flood(fe) => ctx.add(
            FilterEffect::Flood(to_color(fe.color, fe.opacity)),
            FilterInputs::NONE,
        ),
        Primitive::GaussianBlur(fe) => {
            let blur = GaussianBlurFilter {
                std_deviation_x: fe.std_dev_x.max(0.0),
                std_deviation_y: fe.std_dev_y.max(0.0),
                edge_mode: to_edge_mode(fe.edge_mode),
            };
            let input = ctx.resolve_input(node.inputs[0]);
            ctx.add(
                FilterEffect::GaussianBlur(blur),
                FilterInputs::single(input),
            )
        }
        Primitive::Image(fe) => {
            // As in resvg, the content is positioned relative to the primitive subregion.
            let origin = ctx.subregion.origin().to_vec2();
            let mut scene = anyrender::recording::Scene::new();
            let mut unsupported = false;
            crate::render::render_group(
                &mut scene,
                fe,
                Affine::translate(origin),
                &mut |_: &mut anyrender::recording::Scene, _: &usvg::Node, _: Affine| {
                    unsupported = true
                },
                &mut crate::util::PatternCache::default(),
            );
            if unsupported {
                return None;
            }
            ctx.add(
                FilterEffect::Image(FilterImage { scene }),
                FilterInputs::NONE,
            )
        }
        Primitive::Merge(_) => match node.inputs.as_slice() {
            [] => ctx.add(FilterEffect::Flood(Color::TRANSPARENT), FilterInputs::NONE),
            [input] => {
                let input = ctx.resolve_input(*input);
                ctx.add(
                    FilterEffect::Offset(Vec2::ZERO),
                    FilterInputs::single(input),
                )
            }
            [first, second, rest @ ..] => {
                // Merge later inputs over earlier inputs.
                let below = ctx.resolve_input(*first);
                let above = ctx.resolve_input(*second);
                let mut result = ctx.add(
                    FilterEffect::Composite(CompositeOperator::Over),
                    FilterInputs::dual(above, below),
                );
                for &input in rest {
                    let above = ctx.resolve_input(input);
                    result = ctx.add(
                        FilterEffect::Composite(CompositeOperator::Over),
                        FilterInputs::dual(above, FilterInput::Result(result)),
                    );
                }
                result
            }
        },
        Primitive::Morphology(fe) if !(fe.radius_x > 0.0 && fe.radius_y > 0.0) => {
            let input = ctx.resolve_input(node.inputs[0]);
            ctx.add(
                FilterEffect::Offset(Vec2::ZERO),
                FilterInputs::single(input),
            )
        }
        Primitive::Morphology(fe) => {
            let filter = MorphologyFilter {
                operator: match fe.operator {
                    svg::MorphologyOperator::Erode => MorphologyOperator::Erode,
                    svg::MorphologyOperator::Dilate => MorphologyOperator::Dilate,
                },
                radius_x: fe.radius_x,
                radius_y: fe.radius_y,
            };
            let input = ctx.resolve_input(node.inputs[0]);
            ctx.add(
                FilterEffect::Morphology(filter),
                FilterInputs::single(input),
            )
        }
        Primitive::Offset(fe) => {
            let input = ctx.resolve_input(node.inputs[0]);
            ctx.add(
                FilterEffect::Offset(Vec2::new(fe.dx as f64, fe.dy as f64)),
                FilterInputs::single(input),
            )
        }
        Primitive::Tile(_) => {
            let input = ctx.resolve_input(node.inputs[0]);
            ctx.add(FilterEffect::Tile, FilterInputs::single(input))
        }
        Primitive::Turbulence(fe) => {
            let (base_frequency_x, base_frequency_y) =
                if fe.base_frequency_x >= 0.0 && fe.base_frequency_y >= 0.0 {
                    (fe.base_frequency_x, fe.base_frequency_y)
                } else {
                    (0.0, 0.0)
                };
            let filter = TurbulenceFilter {
                base_frequency_x,
                base_frequency_y,
                stitch_tiles: fe.stitch_tiles,
                num_octaves: u32::try_from(fe.num_octaves).unwrap_or(1),
                seed: fe.seed,
                turbulence_type: match fe.kind {
                    svg::TurbulenceType::FractalNoise => TurbulenceType::FractalNoise,
                    svg::TurbulenceType::Turbulence => TurbulenceType::Turbulence,
                },
            };
            ctx.add(FilterEffect::Turbulence(filter), FilterInputs::NONE)
        }
    };

    Some(id)
}

fn to_color_matrix(kind: &svg::ColorMatrix) -> ColorMatrix {
    match kind {
        svg::ColorMatrix::Matrix(values) => ColorMatrix(*values),
        svg::ColorMatrix::Saturate(amount) => ColorMatrix::saturate(*amount),
        svg::ColorMatrix::HueRotate(degrees) => ColorMatrix::hue_rotate(degrees.to_radians()),
        svg::ColorMatrix::LuminanceToAlpha => ColorMatrix::LUMINANCE_TO_ALPHA,
    }
}

fn to_transfer_function(func: &svg::TransferFunction) -> TransferFunction {
    match func {
        svg::TransferFunction::Identity => TransferFunction::Identity,
        svg::TransferFunction::Table(values) => match values.len() {
            // An empty table is an identity transform, and a single-value
            // table is a constant function.
            // See <https://www.w3.org/TR/filter-effects-1/#element-attrdef-fecomponenttransfer-tablevalues>
            0 => TransferFunction::Identity,
            1 => TransferFunction::Table([values[0], values[0]].into_iter().collect()),
            _ => TransferFunction::Table(values.iter().copied().collect()),
        },
        svg::TransferFunction::Discrete(values) => match values.len() {
            0 => TransferFunction::Identity,
            _ => TransferFunction::Discrete(values.clone()),
        },
        svg::TransferFunction::Linear { slope, intercept } => {
            TransferFunction::Linear(LinearTransferFunction {
                slope: *slope,
                intercept: *intercept,
            })
        }
        svg::TransferFunction::Gamma {
            amplitude,
            exponent,
            offset,
        } => TransferFunction::Gamma(GammaTransferFunction {
            amplitude: *amplitude,
            exponent: *exponent,
            offset: *offset,
        }),
    }
}

fn to_color_channel(channel: svg::ColorChannel) -> ColorChannel {
    match channel {
        svg::ColorChannel::R => ColorChannel::Red,
        svg::ColorChannel::G => ColorChannel::Green,
        svg::ColorChannel::B => ColorChannel::Blue,
        svg::ColorChannel::A => ColorChannel::Alpha,
    }
}

fn to_light_source(light_source: svg::LightSource) -> LightSource {
    match light_source {
        svg::LightSource::Distant(light) => LightSource::Distant(DistantLightSource {
            azimuth: light.azimuth,
            elevation: light.elevation,
        }),
        svg::LightSource::Point(light) => LightSource::Point(PointLightSource {
            x: light.x,
            y: light.y,
            z: light.z,
        }),
        svg::LightSource::Spot(light) => LightSource::Spot(SpotLightSource {
            x: light.x,
            y: light.y,
            z: light.z,
            points_at_x: light.points_at_x,
            points_at_y: light.points_at_y,
            points_at_z: light.points_at_z,
            specular_exponent: light.specular_exponent,
            limiting_cone_angle: light.limiting_cone_angle,
        }),
    }
}

fn to_color(color: svg::Color, opacity: f32) -> Color {
    let color = color.with_opacity(opacity);
    Color::new([color.r, color.g, color.b, color.a].map(|channel| channel.clamp(0.0, 1.0)))
}

fn to_convolution(fe: &svg::ConvolveMatrix) -> Option<ConvolutionKernel> {
    if u64::from(fe.order_x) * u64::from(fe.order_y) != fe.kernel.len() as u64 {
        return None;
    }
    let target = |value: Option<i32>, order| {
        value
            .and_then(|target| u32::try_from(target).ok())
            .filter(|&target| target < order)
            .unwrap_or(order / 2)
    };
    let divisor = fe
        .divisor
        .filter(|&divisor| divisor != 0.0 && divisor.is_finite())
        .unwrap_or_else(
            || match fe.kernel.iter().map(|&weight| f64::from(weight)).sum() {
                0.0 => 1.0,
                sum => sum as f32,
            },
        );
    Some(ConvolutionKernel {
        columns: fe.order_x,
        rows: fe.order_y,
        values: fe.kernel.clone(),
        target_x: target(fe.target_x, fe.order_x),
        target_y: target(fe.target_y, fe.order_y),
        edge_mode: to_edge_mode(fe.edge_mode),
        divisor,
        bias: fe.bias,
        preserve_alpha: fe.preserve_alpha,
    })
}

fn to_edge_mode(mode: svg::EdgeMode) -> EdgeMode {
    match mode {
        svg::EdgeMode::None => EdgeMode::None,
        svg::EdgeMode::Duplicate => EdgeMode::Duplicate,
        svg::EdgeMode::Wrap => EdgeMode::Wrap,
        svg::EdgeMode::Mirror => EdgeMode::Mirror,
    }
}

fn to_mix(mode: svg::BlendMode) -> Mix {
    match mode {
        svg::BlendMode::Normal => Mix::Normal,
        svg::BlendMode::Multiply => Mix::Multiply,
        svg::BlendMode::Screen => Mix::Screen,
        svg::BlendMode::Overlay => Mix::Overlay,
        svg::BlendMode::Darken => Mix::Darken,
        svg::BlendMode::Lighten => Mix::Lighten,
        svg::BlendMode::ColorDodge => Mix::ColorDodge,
        svg::BlendMode::ColorBurn => Mix::ColorBurn,
        svg::BlendMode::HardLight => Mix::HardLight,
        svg::BlendMode::SoftLight => Mix::SoftLight,
        svg::BlendMode::Difference => Mix::Difference,
        svg::BlendMode::Exclusion => Mix::Exclusion,
        svg::BlendMode::Hue => Mix::Hue,
        svg::BlendMode::Saturation => Mix::Saturation,
        svg::BlendMode::Color => Mix::Color,
        svg::BlendMode::Luminosity => Mix::Luminosity,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filters_of_first_group(svg: &str) -> Vec<Arc<usvg::filter::Filter>> {
        let tree =
            usvg::Tree::from_str(svg, &usvg::Options::default(), &usvg::Resolvers::default())
                .unwrap();
        let usvg::Node::Group(group) = &tree.root().children()[0] else {
            panic!("expected group");
        };
        group.filters().to_vec()
    }

    fn convert(svg: &str) -> Option<Filter> {
        to_anyrender_filter(&filters_of_first_group(svg))
    }

    #[test]
    fn gaussian_blur() {
        let graph = convert(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                <g filter="url(#f)">
                    <filter id="f"><feGaussianBlur stdDeviation="3"/></filter>
                    <rect width="50" height="50" fill="red"/>
                </g>
            </svg>"##,
        )
        .unwrap();
        assert_eq!(graph.nodes().len(), 1);
        assert_eq!(graph.nodes()[0].effect, FilterEffect::blur(3.0));
        assert_eq!(graph.output(), FilterId(0));
    }

    #[test]
    fn output_is_final_result_when_it_is_an_earlier_node() {
        let graph = convert(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                <g filter="url(#f)">
                    <filter id="f">
                        <feGaussianBlur stdDeviation="2" result="blur"/>
                        <feOffset dx="4" dy="4"/>
                        <feMerge><feMergeNode in="blur"/></feMerge>
                    </filter>
                    <rect width="50" height="50" fill="red"/>
                </g>
            </svg>"##,
        )
        .unwrap();
        let output = &graph.nodes()[graph.output().0 as usize];
        assert_eq!(output.effect, FilterEffect::Offset(Vec2::ZERO));
        assert_eq!(
            output.inputs,
            FilterInputs::single(FilterInput::Result(FilterId(0)))
        );
    }

    #[test]
    fn drop_shadow() {
        let graph = convert(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                <g filter="url(#f)">
                    <filter id="f">
                        <feDropShadow dx="2" dy="4" stdDeviation="1.5" flood-color="black" flood-opacity="0.5"/>
                    </filter>
                    <rect width="50" height="50" fill="red"/>
                </g>
            </svg>"##,
        )
        .unwrap();
        assert_eq!(graph.nodes().len(), 1);
        assert_eq!(
            graph.nodes()[0].effect,
            FilterEffect::drop_shadow(2.0, 4.0, 1.5, Color::BLACK.with_alpha(0.5))
        );
    }

    #[test]
    fn references_resolve_to_named_results() {
        let graph = convert(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                <g filter="url(#f)">
                    <filter id="f">
                        <feFlood flood-color="lime" result="fill"/>
                        <feGaussianBlur in="SourceGraphic" stdDeviation="2" result="blurred"/>
                        <feComposite in="fill" in2="blurred" operator="in"/>
                    </filter>
                    <rect width="50" height="50" fill="red"/>
                </g>
            </svg>"##,
        )
        .unwrap();
        assert_eq!(graph.nodes().len(), 3);
        let composite = &graph.nodes()[2];
        assert_eq!(
            composite.effect,
            FilterEffect::Composite(CompositeOperator::In)
        );
        assert_eq!(
            composite.inputs.primary,
            Some(FilterInput::Result(FilterId(0)))
        );
        assert_eq!(
            composite.inputs.secondary,
            Some(FilterInput::Result(FilterId(1)))
        );
        assert_eq!(graph.output(), FilterId(2));
    }

    #[test]
    fn merge_becomes_composite_chain() {
        let graph = convert(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                <g filter="url(#f)">
                    <filter id="f">
                        <feOffset dx="5" dy="5" result="off"/>
                        <feMerge>
                            <feMergeNode in="off"/>
                            <feMergeNode in="SourceGraphic"/>
                        </feMerge>
                    </filter>
                    <rect width="50" height="50" fill="red"/>
                </g>
            </svg>"##,
        )
        .unwrap();
        // feOffset + one composite for the two merge nodes
        assert_eq!(graph.nodes().len(), 2);
        let composite = &graph.nodes()[1];
        assert_eq!(
            composite.effect,
            FilterEffect::Composite(CompositeOperator::Over)
        );
        // Later merge nodes render on top: SourceGraphic over "off".
        assert_eq!(
            composite.inputs.primary,
            Some(FilterInput::Source(FilterSource::SourceGraphic))
        );
        assert_eq!(
            composite.inputs.secondary,
            Some(FilterInput::Result(FilterId(0)))
        );
    }

    fn single_node(primitive: &str) -> anyrender::filters::FilterGraphNode {
        let graph = convert(&format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                <g filter="url(#f)">
                    <filter id="f">{primitive}</filter>
                    <rect width="50" height="50" fill="red"/>
                </g>
            </svg>"##
        ))
        .unwrap();
        assert_eq!(graph.nodes().len(), 1);
        graph.nodes()[0].clone()
    }

    #[test]
    fn anisotropic_blur() {
        let node = single_node(r#"<feGaussianBlur stdDeviation="3 7"/>"#);
        let FilterEffect::GaussianBlur(blur) = node.effect else {
            panic!("expected blur, got {:?}", node.effect);
        };
        assert_eq!((blur.std_deviation_x, blur.std_deviation_y), (3.0, 7.0));
    }

    #[test]
    fn color_interpolation_filters() {
        let default = single_node(r#"<feGaussianBlur stdDeviation="3"/>"#);
        assert_eq!(default.color_space, FilterColorSpace::LinearRgb);
        let srgb =
            single_node(r#"<feGaussianBlur stdDeviation="3" color-interpolation-filters="sRGB"/>"#);
        assert_eq!(srgb.color_space, FilterColorSpace::Srgb);
    }

    #[test]
    fn rectangular_convolve_matrix() {
        let node = single_node(
            r#"<feConvolveMatrix order="3 2" kernelMatrix="1 2 3 4 5 6" targetX="2" targetY="0" edgeMode="wrap"/>"#,
        );
        let FilterEffect::ConvolveMatrix(kernel) = node.effect else {
            panic!("expected convolve, got {:?}", node.effect);
        };
        assert_eq!((kernel.columns, kernel.rows), (3, 2));
        assert_eq!((kernel.target_x, kernel.target_y), (2, 0));
        assert_eq!(kernel.edge_mode, anyrender::filters::EdgeMode::Wrap);
        assert_eq!(kernel.values.len(), 6);
    }

    #[test]
    fn convolution_uses_defaults_for_invalid_attributes() {
        let node = single_node(
            r#"<feConvolveMatrix order="2" kernelMatrix="1 2 3 4" targetX="-1" targetY="2" divisor="0" edgeMode="mirror"/>"#,
        );
        let FilterEffect::ConvolveMatrix(kernel) = node.effect else {
            panic!("expected convolve, got {:?}", node.effect);
        };
        assert_eq!((kernel.target_x, kernel.target_y), (1, 1));
        assert_eq!(kernel.divisor, 10.0);
        assert_eq!(kernel.edge_mode, EdgeMode::Mirror);

        let invalid = single_node(r#"<feConvolveMatrix order="2" kernelMatrix="1 2 3"/>"#);
        assert_eq!(invalid.effect, FilterEffect::Offset(Vec2::ZERO));
        assert_eq!(
            invalid.inputs,
            FilterInputs::single(FilterInput::Source(FilterSource::SourceGraphic))
        );
    }

    #[test]
    fn convolution_zero_sum_uses_unit_divisor() {
        let node = single_node(
            r#"<feConvolveMatrix kernelMatrix="0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 -0.8"/>"#,
        );
        let FilterEffect::ConvolveMatrix(kernel) = node.effect else {
            panic!("expected convolve");
        };
        assert_eq!(kernel.divisor, 1.0);
    }

    #[test]
    fn raw_blur_and_morphology_parameters_are_normalized() {
        let blur = single_node(r#"<feGaussianBlur stdDeviation="-2 3"/>"#);
        let FilterEffect::GaussianBlur(blur) = blur.effect else {
            panic!("expected blur");
        };
        assert_eq!((blur.std_deviation_x, blur.std_deviation_y), (0.0, 3.0));
        let morphology = single_node(r#"<feMorphology radius="0 3"/>"#);
        assert_eq!(morphology.effect, FilterEffect::Offset(Vec2::ZERO));
    }

    #[test]
    fn turbulence_rejects_negative_frequency_pairs_and_octaves() {
        let node =
            single_node(r#"<feTurbulence baseFrequency="0.05 -0.2" numOctaves="-2" seed="1.9"/>"#);
        let FilterEffect::Turbulence(turbulence) = node.effect else {
            panic!("expected turbulence");
        };
        assert_eq!(
            (turbulence.base_frequency_x, turbulence.base_frequency_y),
            (0.0, 0.0)
        );
        assert_eq!(turbulence.num_octaves, 1);
        assert_eq!(turbulence.seed, 1.9);
    }

    #[test]
    fn lighting_color() {
        let node = single_node(
            r#"<feDiffuseLighting lighting-color="rgba(10, 20, 30, 0.5)"><feDistantLight/></feDiffuseLighting>"#,
        );
        let FilterEffect::DiffuseLighting(lighting) = node.effect else {
            panic!("expected diffuse lighting, got {:?}", node.effect);
        };
        assert_eq!(
            lighting.lighting_color.to_rgba8(),
            Color::from_rgb8(10, 20, 30).to_rgba8()
        );
    }

    #[test]
    fn turbulence_frequency_pair_and_stitch_tiles() {
        let node = single_node(r#"<feTurbulence baseFrequency="0.05 0.2" stitchTiles="stitch"/>"#);
        let FilterEffect::Turbulence(turbulence) = node.effect else {
            panic!("expected turbulence, got {:?}", node.effect);
        };
        assert_eq!(
            (turbulence.base_frequency_x, turbulence.base_frequency_y),
            (0.05, 0.2)
        );
        assert!(turbulence.stitch_tiles);
    }

    /// usvg computes the filter region in f32.
    fn rounded(r: Rect) -> Rect {
        Rect::new(r.x0.round(), r.y0.round(), r.x1.round(), r.y1.round())
    }

    #[test]
    fn primitive_subregions() {
        let flood = single_node(r#"<feFlood x="10" y="20" width="30" height="5"/>"#);
        assert_eq!(flood.subregion, Rect::new(10.0, 20.0, 40.0, 25.0));

        // Without x/y/width/height, the subregion is the filter region: by default the
        // 50x50 bounding box grown by 10% on each side.
        let blur = single_node(r#"<feGaussianBlur stdDeviation="3"/>"#);
        assert_eq!(rounded(blur.subregion), Rect::new(-5.0, -5.0, 55.0, 55.0));

        // The explicit x overrides just that part of the default subregion.
        let offset = single_node(r#"<feOffset x="10" dx="5"/>"#);
        assert_eq!(rounded(offset.subregion), Rect::new(10.0, -5.0, 55.0, 55.0));
    }

    #[test]
    fn fractional_primitive_subregion_keeps_usvg_edges() {
        let rect = to_rect(svg::Rect::new(49.6, 49.6, 100.0, 100.0));
        assert_eq!(
            rect,
            Rect::new(
                f64::from(49.6_f32),
                f64::from(49.6_f32),
                f64::from(149.6_f32),
                f64::from(149.6_f32),
            )
        );
    }

    #[test]
    fn filter_region() {
        let graph = convert(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                <g filter="url(#f)">
                    <filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="20" height="30">
                        <feFlood x="10" y="10" width="40" height="40" flood-color="green"/>
                    </filter>
                    <rect width="50" height="50" fill="red"/>
                </g>
            </svg>"##,
        )
        .unwrap();
        assert_eq!(graph.nodes()[0].region, Rect::new(0.0, 0.0, 20.0, 30.0));
        // Subregions are clipped to the filter region.
        assert_eq!(
            graph.nodes()[0].subregion,
            Rect::new(10.0, 10.0, 20.0, 30.0)
        );

        // Without x/y/width/height, the region is the bounding box grown by 10% on each side.
        let graph = convert(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                <g filter="url(#f)">
                    <filter id="f"><feGaussianBlur stdDeviation="3"/></filter>
                    <rect width="50" height="50" fill="red"/>
                </g>
            </svg>"##,
        )
        .unwrap();
        assert_eq!(
            rounded(graph.nodes()[0].region),
            Rect::new(-5.0, -5.0, 55.0, 55.0)
        );
    }

    #[test]
    fn chained_filters_keep_their_own_regions() {
        let graph = convert(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">
                <g filter="url(#small) url(#large)">
                    <filter id="small" filterUnits="userSpaceOnUse" x="40" y="40" width="120" height="120">
                        <feOffset/>
                    </filter>
                    <filter id="large" filterUnits="userSpaceOnUse" x="0" y="0" width="200" height="200">
                        <feOffset/>
                    </filter>
                    <rect width="200" height="200" fill="red"/>
                </g>
            </svg>"##,
        )
        .unwrap();
        let regions: Vec<_> = graph
            .nodes()
            .iter()
            .map(|n| (n.subregion, n.region))
            .collect();
        assert_eq!(
            regions,
            [
                (
                    Rect::new(40.0, 40.0, 160.0, 160.0),
                    Rect::new(40.0, 40.0, 160.0, 160.0)
                ),
                // The previous filter's result is this filter's source graphic.
                (
                    Rect::new(0.0, 0.0, 200.0, 200.0),
                    Rect::new(0.0, 0.0, 200.0, 200.0)
                ),
            ]
        );
    }

    #[test]
    fn tile_takes_its_input_subregion() {
        let graph = convert(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                <g filter="url(#f)">
                    <filter id="f">
                        <feFlood x="0" y="0" width="10" height="10" flood-color="green"/>
                        <feTile/>
                    </filter>
                    <rect width="50" height="50" fill="red"/>
                </g>
            </svg>"##,
        )
        .unwrap();
        let [flood, tile] = graph.nodes() else {
            panic!("expected two nodes, got {:?}", graph.nodes());
        };
        assert_eq!(flood.subregion, Rect::new(0.0, 0.0, 10.0, 10.0));
        assert_eq!(tile.effect, FilterEffect::Tile);
        assert_eq!(tile.inputs.primary, Some(FilterInput::Result(FilterId(0))));
        assert_eq!(rounded(tile.subregion), Rect::new(-5.0, -5.0, 55.0, 55.0));
    }

    #[test]
    fn image_links_to_an_element() {
        let graph = convert(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                <g filter="url(#f)">
                    <filter id="f"><feImage href="#r"/></filter>
                    <rect id="r" width="50" height="50" fill="red"/>
                </g>
            </svg>"##,
        )
        .unwrap();
        let [node] = graph.nodes() else {
            panic!("expected one node, got {:?}", graph.nodes());
        };
        let FilterEffect::Image(image) = &node.effect else {
            panic!("expected image, got {:?}", node.effect);
        };
        assert!(!image.scene.commands.is_empty());
    }

    #[test]
    fn image_records_its_content_at_the_subregion() {
        let node = single_node(
            r#"<feImage x="10" y="20" width="30" height="30"
                href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="/>"#,
        );
        assert_eq!(node.subregion, Rect::new(10.0, 20.0, 40.0, 50.0));
        assert_eq!(node.inputs, FilterInputs::NONE);
        let FilterEffect::Image(image) = node.effect else {
            panic!("expected image, got {:?}", node.effect);
        };
        let [anyrender::recording::RenderCommand::Fill(fill)] = image.scene.commands.as_slice()
        else {
            panic!("expected one fill, got {:?}", image.scene.commands);
        };
        assert_eq!(fill.transform.translation(), Vec2::new(10.0, 20.0));
    }
}
