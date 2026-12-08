//! Integration tests for scene serialization.

use std::io::{Cursor, Read};

use std::sync::Arc;

use anyrender::filters::{FilterEffect, FilterImage, FilterInputs};
use anyrender::recording::{RenderCommand, Scene};
use anyrender::{AntiAliasing, Filter, Glyph, GlyphPixelSnap, Paint, PaintScene};
use anyrender_serialize::{
    ArchiveError, ResourceManifest, SceneArchive, SerializableRenderCommand, SerializeConfig,
};
use kurbo::{Affine, Rect, RoundedRect, Stroke, Vec2};
use peniko::{
    Blob, Color, Compose, Fill, FontData, ImageAlphaType, ImageBrush, ImageData, ImageFormat, Mix,
};
use read_fonts::TableProvider;
use zip::ZipArchive;

#[test]
fn test_empty_scene_roundtrip() {
    assert_scene_roundtrip(&Scene::new());
}

#[test]
fn legacy_clips_default_to_nonzero() {
    let mut scene = Scene::new();
    let clip = Rect::new(0.0, 0.0, 100.0, 100.0);
    scene.push_layer(
        Fill::NonZero,
        Mix::Normal,
        1.0,
        Affine::IDENTITY,
        &clip,
        None,
        None,
    );
    scene.push_clip_layer(Fill::NonZero, Affine::IDENTITY, &clip);
    let archive = SceneArchive::from_scene(&scene, &default_config()).unwrap();
    for command in &archive.commands {
        let mut value = serde_json::to_value(command).unwrap();
        let fields = value
            .as_object_mut()
            .unwrap()
            .values_mut()
            .next()
            .unwrap()
            .as_object_mut()
            .unwrap();
        assert!(fields.remove("fill").is_some());
        let restored: SerializableRenderCommand = serde_json::from_value(value).unwrap();
        assert_eq!(&restored, command);
    }
}

#[test]
fn anti_aliasing_roundtrips_and_defaults_to_enabled() {
    let mut scene = Scene::new();
    let rect = Rect::new(0.0, 0.0, 100.0, 100.0);
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::BLACK,
        None,
        &rect,
        AntiAliasing::Enabled,
    );
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::BLACK,
        None,
        &rect,
        AntiAliasing::Disabled,
    );
    scene.stroke(
        &Stroke::new(1.0),
        Affine::IDENTITY,
        Color::BLACK,
        None,
        &rect,
        AntiAliasing::Disabled,
    );
    let archive = SceneArchive::from_scene(&scene, &default_config()).unwrap();
    let restored = archive.to_scene().unwrap();
    let flags: Vec<AntiAliasing> = restored
        .commands
        .iter()
        .map(|command| match command {
            RenderCommand::Fill(fill) => fill.anti_aliasing,
            RenderCommand::Stroke(stroke) => stroke.anti_aliasing,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(
        flags,
        [
            AntiAliasing::Enabled,
            AntiAliasing::Disabled,
            AntiAliasing::Disabled
        ]
    );

    let value = serde_json::to_value(&archive.commands[0]).unwrap();
    let fields = value.as_object().unwrap().values().next().unwrap();
    assert!(fields.get("anti_aliasing").is_none());
}

#[test]
fn pixel_snap_roundtrips_and_reads_legacy_hint() {
    let font = roboto_font();
    let mut scene = Scene::new();
    let modes = [
        GlyphPixelSnap::Hinted,
        GlyphPixelSnap::Baseline,
        GlyphPixelSnap::None,
    ];
    for pixel_snap in modes {
        scene.draw_glyphs(
            &font,
            12.0,
            pixel_snap,
            &[],
            Vec2::ZERO,
            Fill::NonZero,
            Color::BLACK,
            1.0,
            Affine::IDENTITY,
            None,
            [Glyph {
                id: 1,
                x: 0.0,
                y: 0.0,
            }]
            .into_iter(),
            AntiAliasing::Enabled,
        );
    }
    let archive = SceneArchive::from_scene(&scene, &default_config()).unwrap();
    let restored = archive.to_scene().unwrap();
    let pixel_snap = |command: &RenderCommand| match command {
        RenderCommand::GlyphRun(glyph_run) => glyph_run.pixel_snap,
        _ => unreachable!(),
    };
    let restored_modes: Vec<_> = restored.commands.iter().map(pixel_snap).collect();
    assert_eq!(restored_modes, modes);

    // Archives written before `GlyphPixelSnap` store a `hint` flag instead.
    for (hint, expected) in [
        (true, GlyphPixelSnap::Hinted),
        (false, GlyphPixelSnap::Baseline),
    ] {
        let mut value = serde_json::to_value(&archive.commands[0]).unwrap();
        let fields = value.as_object_mut().unwrap().values_mut().next().unwrap();
        let fields = fields.as_object_mut().unwrap();
        fields.remove("pixel_snap").unwrap();
        fields.insert("hint".into(), hint.into());
        let command = serde_json::from_value(value).unwrap();
        let restored = SceneArchive {
            commands: vec![command],
            ..archive.clone()
        }
        .to_scene()
        .unwrap();
        assert_eq!(pixel_snap(&restored.commands[0]), expected);
    }
}

/// Tests that all non-image and non-font command types survive a roundtrip.
#[test]
fn test_all_command_types_roundtrip() {
    let mut scene = Scene::new();

    // Layer with blend mode
    scene.push_layer(
        Fill::EvenOdd,
        Mix::Multiply,
        0.75,
        Affine::translate((5.0, 5.0)),
        &Rect::new(0.0, 0.0, 500.0, 500.0),
        None,
        None,
    );

    // Fill (NonZero)
    scene.fill(
        Fill::NonZero,
        Affine::translate((10.0, 20.0)),
        Color::from_rgb8(255, 0, 0),
        None,
        &Rect::new(0.0, 0.0, 100.0, 50.0),
        AntiAliasing::Enabled,
    );

    // Fill (EvenOdd) with brush transform
    scene.fill(
        Fill::EvenOdd,
        Affine::IDENTITY,
        Color::from_rgb8(0, 0, 255),
        Some(Affine::rotate(std::f64::consts::PI / 4.0)),
        &Rect::new(0.0, 0.0, 50.0, 50.0),
        AntiAliasing::Enabled,
    );

    // Stroke
    scene.stroke(
        &Stroke::new(3.5),
        Affine::scale(2.0),
        Color::from_rgb8(0, 255, 0),
        None,
        &Rect::new(10.0, 10.0, 90.0, 90.0),
        AntiAliasing::Enabled,
    );

    // Box shadow
    scene.draw_box_shadow(
        Affine::translate((0.0, 100.0)),
        &RoundedRect::new(0.0, 0.0, 100.0, 50.0, 5.0).into(),
        kurbo::Vec2::new(2.0, 3.0),
        4.0,
        3.0,
        Color::from_rgba8(0, 0, 0, 100),
        anyrender::BoxShadowKind::Outset,
    );
    // Inset box shadow
    scene.draw_box_shadow(
        Affine::translate((120.0, 100.0)),
        &RoundedRect::new(0.0, 0.0, 100.0, 50.0, 5.0).into(),
        kurbo::Vec2::new(-2.0, 1.0),
        4.0,
        3.0,
        Color::from_rgba8(0, 0, 0, 100),
        anyrender::BoxShadowKind::Inset,
    );

    // Clip layer
    scene.push_clip_layer(
        Fill::EvenOdd,
        Affine::scale(1.5),
        &Rect::new(50.0, 50.0, 150.0, 150.0),
    );
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgb8(255, 255, 0),
        None,
        &Rect::new(0.0, 0.0, 200.0, 200.0),
        AntiAliasing::Enabled,
    );
    scene.pop_layer();

    // Layer with compose blend mode
    scene.push_layer(
        Fill::NonZero,
        Compose::SrcOver,
        1.0,
        Affine::IDENTITY,
        &Rect::new(0.0, 0.0, 500.0, 500.0),
        None,
        None,
    );
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgb8(128, 128, 128),
        None,
        &Rect::new(0.0, 0.0, 100.0, 100.0),
        AntiAliasing::Enabled,
    );
    scene.pop_layer();

    scene.pop_layer();

    assert_scene_roundtrip(&scene);
}

#[test]
fn test_image_data_roundtrip() {
    let pixels: Vec<u8> = vec![
        255, 0, 0, 255, // red
        0, 255, 0, 255, // green
        0, 0, 255, 255, // blue
        255, 255, 255, 255, // white
    ];
    let image_data = ImageData {
        data: Blob::from(pixels.clone()),
        format: ImageFormat::Rgba8,
        alpha_type: ImageAlphaType::Alpha,
        width: 2,
        height: 2,
    };

    let mut scene = Scene::new();
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        ImageBrush::new(image_data).as_ref(),
        None,
        &Rect::new(0.0, 0.0, 100.0, 100.0),
        AntiAliasing::Enabled,
    );

    let data = serialize_to_vec(&scene, &default_config()).unwrap();
    let archive = archive_deserialize_from_slice(&data).unwrap();

    // Verify manifest metadata
    assert_eq!(archive.manifest.images.len(), 1);
    assert_eq!(archive.manifest.images[0].width, 2);
    assert_eq!(archive.manifest.images[0].height, 2);
    assert_eq!(archive.manifest.images[0].entry.size, 16);

    // Verify pixel data survives the roundtrip
    let restored = archive.to_scene().unwrap();
    assert_eq!(extract_image_pixels(&restored, 0), pixels);
}

#[test]
fn test_image_deduplication() {
    let image_brush = ImageBrush::new(make_1x1_image(255, 0, 0, 255));

    let mut scene = Scene::new();
    // Same image drawn twice
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        image_brush.as_ref(),
        None,
        &Rect::new(0.0, 0.0, 50.0, 50.0),
        AntiAliasing::Enabled,
    );
    scene.fill(
        Fill::NonZero,
        Affine::translate((50.0, 0.0)),
        image_brush.as_ref(),
        None,
        &Rect::new(0.0, 0.0, 50.0, 50.0),
        AntiAliasing::Enabled,
    );

    let archive = SceneArchive::from_scene(&scene, &default_config()).unwrap();
    assert_eq!(archive.commands.len(), 2);
    assert_eq!(archive.images.len(), 1); // deduplicated
}

#[test]
fn test_multiple_different_images() {
    let red_pixels = vec![255, 0, 0, 255];
    let blue_pixels = vec![0, 0, 255, 255];

    let mut scene = Scene::new();
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        ImageBrush::new(make_1x1_image(255, 0, 0, 255)).as_ref(),
        None,
        &Rect::new(0.0, 0.0, 50.0, 50.0),
        AntiAliasing::Enabled,
    );
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        ImageBrush::new(make_1x1_image(0, 0, 255, 255)).as_ref(),
        None,
        &Rect::new(0.0, 0.0, 50.0, 50.0),
        AntiAliasing::Enabled,
    );

    let archive = SceneArchive::from_scene(&scene, &default_config()).unwrap();
    assert_eq!(archive.commands.len(), 2);
    assert_eq!(archive.images.len(), 2);

    // Verify pixel data survives roundtrip
    let data = archive_serialize_to_vec(&archive).unwrap();
    let restored = archive_deserialize_from_slice(&data)
        .unwrap()
        .to_scene()
        .unwrap();
    assert_eq!(extract_image_pixels(&restored, 0), red_pixels);
    assert_eq!(extract_image_pixels(&restored, 1), blue_pixels);
}

#[test]
fn test_glyph_run_roundtrip() {
    let font = roboto_font();

    let scene = build_glyph_scene(&font);
    let data = serialize_to_vec(&scene, &default_config()).unwrap();
    let archive = archive_deserialize_from_slice(&data).unwrap();

    // Verify font metadata
    assert_eq!(archive.manifest.fonts.len(), 1);

    assert!(archive.manifest.fonts[0].entry.path.ends_with(".ttf"));
    assert_eq!(archive.manifest.fonts[0].entry.size, font.data.data().len(),);
    let restored = archive.to_scene().unwrap();
    assert_glyph_run_preserved(&restored);
}

#[test]
fn test_glyph_run_roundtrip_with_subsetting_and_woff2() {
    let font = roboto_font();
    let original_font_size = font.data.data().len();

    let scene = build_glyph_scene(&font);
    let config = subset_and_woff2_config();
    let data = serialize_to_vec(&scene, &config).unwrap();
    let archive = archive_deserialize_from_slice(&data).unwrap();

    assert_eq!(archive.manifest.fonts.len(), 1);
    assert!(archive.manifest.fonts[0].entry.path.ends_with(".woff2"));
    assert!(
        archive.manifest.fonts[0].entry.size < original_font_size,
        "Subsetted font ({} bytes) should be smaller than original ({} bytes)",
        archive.manifest.fonts[0].entry.size,
        original_font_size
    );

    // Verify subsetting
    {
        let ttf_data = wuff::decompress_woff2(archive.fonts[0].data()).unwrap();
        let font_ref = read_fonts::FontRef::new(&ttf_data).unwrap();
        let loca = font_ref.loca(None).unwrap();
        let glyf = font_ref.glyf().unwrap();

        // The used glyph IDs (43, 72, 79) should have outlines in the subsetted font
        for &gid in &[43u32, 72, 79] {
            let glyph = loca
                .get_glyf(read_fonts::types::GlyphId::new(gid), &glyf)
                .unwrap();
            assert!(
                glyph.is_some(),
                "Glyph {gid} should have an outline in the subsetted font"
            );
        }

        // An unused glyph ID should be an empty slot (RETAIN_GIDS preserves IDs
        // but removes outlines for glyphs not in the subset)
        let unused_glyph = loca
            .get_glyf(read_fonts::types::GlyphId::new(50), &glyf)
            .unwrap();
        assert!(
            unused_glyph.is_none(),
            "Glyph 50 should be an empty slot in the subsetted font"
        );
    }

    // Verify the scene roundtrip
    let restored = archive.to_scene().unwrap();
    assert_glyph_run_preserved(&restored);
}

#[test]
fn test_font_deduplication() {
    let font = roboto_font();

    let mut scene = Scene::new();
    // Two glyph runs with the same font
    for x_offset in [0.0, 100.0] {
        scene.draw_glyphs(
            &font,
            12.0,
            GlyphPixelSnap::Baseline,
            &[],
            Vec2 { x: 0.0, y: 0.0 },
            Fill::NonZero,
            Color::from_rgb8(0, 0, 0),
            1.0,
            Affine::translate((x_offset, 0.0)),
            None,
            [Glyph {
                id: 1,
                x: 0.0,
                y: 0.0,
            }]
            .into_iter(),
            AntiAliasing::Enabled,
        );
    }

    let archive = SceneArchive::from_scene(&scene, &default_config()).unwrap();
    assert_eq!(archive.commands.len(), 2);
    assert_eq!(archive.fonts.len(), 1); // deduplicated
}

#[test]
fn test_resource_manifest_version() {
    assert_eq!(ResourceManifest::CURRENT_VERSION, 4);
}

#[test]
fn test_archive_contains_expected_files() {
    let mut scene = Scene::new();
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgb8(255, 0, 0),
        None,
        &Rect::new(0.0, 0.0, 100.0, 100.0),
        AntiAliasing::Enabled,
    );

    let data = serialize_to_vec(&scene, &default_config()).unwrap();
    let mut zip = ZipArchive::new(Cursor::new(&data)).unwrap();

    // Verify resources.json
    let mut resources_json = String::new();
    zip.by_name("resources.json")
        .unwrap()
        .read_to_string(&mut resources_json)
        .unwrap();
    let manifest: ResourceManifest = serde_json::from_str(&resources_json).unwrap();
    assert_eq!(manifest.version, ResourceManifest::CURRENT_VERSION);
    assert!(manifest.images.is_empty());
    assert!(manifest.fonts.is_empty());

    // Verify draw_commands.json
    let mut commands_json = String::new();
    zip.by_name("draw_commands.json")
        .unwrap()
        .read_to_string(&mut commands_json)
        .unwrap();
    let commands: Vec<SerializableRenderCommand> = serde_json::from_str(&commands_json).unwrap();
    assert_eq!(commands.len(), 1);
}

/// Builds a layer whose filter draws `content` with an feImage primitive.
fn push_filter_image_layer(scene: &mut Scene, content: Scene) {
    let mut filter = Filter::new(Rect::new(0.0, 0.0, 100.0, 100.0));
    filter.add(
        FilterEffect::Image(FilterImage { scene: content }),
        FilterInputs::NONE,
    );
    scene.push_layer(
        Fill::NonZero,
        Mix::Normal,
        1.0,
        Affine::IDENTITY,
        &Rect::new(0.0, 0.0, 100.0, 100.0),
        Some(Arc::new(filter)),
        None,
    );
}

#[test]
fn filter_image_scenes_roundtrip() {
    let font = roboto_font();

    // The innermost scene, drawn by an feImage inside another feImage's scene.
    let mut inner = Scene::with_tolerance(0.25);
    inner.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgb8(0, 0, 255),
        None,
        &Rect::new(0.0, 0.0, 10.0, 10.0),
        AntiAliasing::Enabled,
    );

    let mut outer = build_glyph_scene(&font);
    outer.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        ImageBrush::new(make_1x1_image(255, 0, 0, 255)).as_ref(),
        None,
        &Rect::new(0.0, 0.0, 20.0, 20.0),
        AntiAliasing::Enabled,
    );
    push_filter_image_layer(&mut outer, inner);
    outer.pop_layer();

    let mut sibling = Scene::new();
    sibling.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgb8(0, 255, 0),
        None,
        &Rect::new(0.0, 0.0, 30.0, 30.0),
        AntiAliasing::Enabled,
    );

    let mut scene = Scene::new();
    push_filter_image_layer(&mut scene, outer);
    scene.pop_layer();
    push_filter_image_layer(&mut scene, sibling);
    scene.pop_layer();

    let archive = SceneArchive::from_scene(&scene, &default_config()).unwrap();
    // feImage scenes are stored inline in their filter graph node.
    let SerializableRenderCommand::PushLayer(layer) = &archive.commands[0] else {
        panic!("expected a layer");
    };
    let outer_image = layer.filter.as_ref().unwrap().images().next().unwrap();
    assert_eq!(outer_image.commands.len(), 4);
    let SerializableRenderCommand::PushLayer(nested_layer) = &outer_image.commands[2] else {
        panic!("expected a nested layer");
    };
    let inner_image = nested_layer
        .filter
        .as_ref()
        .unwrap()
        .images()
        .next()
        .unwrap();
    assert_eq!(inner_image.tolerance, 0.25);
    assert_eq!(inner_image.commands.len(), 1);
    assert_eq!(archive.images.len(), 1);
    assert_eq!(archive.fonts.len(), 1);

    // Fonts and images come back as new blobs, so compare the archives the scenes make.
    let restored = deserialize_from_slice(&archive_serialize_to_vec(&archive).unwrap()).unwrap();
    let restored_archive = SceneArchive::from_scene(&restored, &default_config()).unwrap();
    assert_eq!(restored_archive.commands, archive.commands);
    assert_eq!(restored_archive.images[0].data.data(), &[255, 0, 0, 255]);
    assert_eq!(restored_archive.fonts[0].data(), archive.fonts[0].data());

    let RenderCommand::PushLayer(layer) = &restored.commands[0] else {
        panic!("expected a layer");
    };
    let outer = &layer
        .filter
        .as_ref()
        .unwrap()
        .images()
        .next()
        .unwrap()
        .scene;
    assert_eq!(outer.commands.len(), 4);
}

// Helpers

fn default_config() -> SerializeConfig {
    SerializeConfig::new()
}

fn subset_and_woff2_config() -> SerializeConfig {
    SerializeConfig::new()
        .with_subset_fonts(true)
        .with_woff2_fonts(true)
}

fn serialize_to_vec(scene: &Scene, config: &SerializeConfig) -> Result<Vec<u8>, ArchiveError> {
    let mut buf = Cursor::new(Vec::new());
    SceneArchive::from_scene(scene, config)?.serialize(&mut buf)?;
    Ok(buf.into_inner())
}

fn deserialize_from_slice(data: &[u8]) -> Result<Scene, ArchiveError> {
    SceneArchive::deserialize(Cursor::new(data))?.to_scene()
}

fn archive_serialize_to_vec(archive: &SceneArchive) -> Result<Vec<u8>, ArchiveError> {
    let mut buf = Cursor::new(Vec::new());
    archive.serialize(&mut buf)?;
    Ok(buf.into_inner())
}

fn archive_deserialize_from_slice(data: &[u8]) -> Result<SceneArchive, ArchiveError> {
    SceneArchive::deserialize(Cursor::new(data))
}

fn assert_scene_roundtrip(scene: &Scene) {
    let data = serialize_to_vec(scene, &default_config()).unwrap();
    let restored = deserialize_from_slice(&data).unwrap();
    assert_eq!(*scene, restored);
}

fn make_1x1_image(r: u8, g: u8, b: u8, a: u8) -> ImageData {
    ImageData {
        data: Blob::from(vec![r, g, b, a]),
        format: ImageFormat::Rgba8,
        alpha_type: ImageAlphaType::Alpha,
        width: 1,
        height: 1,
    }
}

fn extract_image_pixels(scene: &Scene, command_index: usize) -> Vec<u8> {
    match &scene.commands[command_index] {
        RenderCommand::Fill(f) => match &f.brush {
            Paint::Image(img) => img.image.data.data().to_vec(),
            other => panic!("Expected image brush, got {other:?}"),
        },
        other => panic!("Expected Fill command, got {other:?}"),
    }
}

fn roboto_font() -> FontData {
    static ROBOTO_BYTES: &[u8] = include_bytes!("../../../assets/fonts/roboto/Roboto.ttf");
    FontData::new(Blob::from(ROBOTO_BYTES.to_vec()), 0)
}

fn build_glyph_scene(font: &FontData) -> Scene {
    let mut scene = Scene::new();
    let glyphs = [
        Glyph {
            id: 43,
            x: 0.0,
            y: 0.0,
        },
        Glyph {
            id: 72,
            x: 10.0,
            y: 0.0,
        },
        Glyph {
            id: 79,
            x: 20.0,
            y: 0.0,
        },
    ];
    scene.draw_glyphs(
        font,
        16.0,
        GlyphPixelSnap::Baseline,
        &[],
        Vec2 { x: 0.0, y: 0.0 },
        Fill::NonZero,
        Color::from_rgb8(0, 0, 0),
        1.0,
        Affine::translate((10.0, 50.0)),
        None,
        glyphs.into_iter(),
        AntiAliasing::Enabled,
    );
    scene
}

fn assert_glyph_run_preserved(restored: &Scene) {
    assert_eq!(restored.commands.len(), 1);

    match &restored.commands[0] {
        RenderCommand::GlyphRun(glyph_run) => {
            assert_eq!(glyph_run.font_size, 16.0);
            assert_eq!(glyph_run.pixel_snap, GlyphPixelSnap::Baseline);
            assert_eq!(glyph_run.brush_alpha, 1.0);
            assert_eq!(glyph_run.transform, Affine::translate((10.0, 50.0)));
            assert_eq!(glyph_run.glyph_transform, None);
            assert_eq!(glyph_run.glyphs.len(), 3);
            // Glyph positions are preserved
            assert_eq!(glyph_run.glyphs[0].x, 0.0);
            assert_eq!(glyph_run.glyphs[1].x, 10.0);
            assert_eq!(glyph_run.glyphs[2].x, 20.0);
            // Glyph IDs are preserved (RETAIN_GIDS keeps original IDs)
            assert_eq!(glyph_run.glyphs[0].id, 43);
            assert_eq!(glyph_run.glyphs[1].id, 72);
            assert_eq!(glyph_run.glyphs[2].id, 79);
        }
        other => panic!("Expected GlyphRun command, got {other:?}"),
    }
}
