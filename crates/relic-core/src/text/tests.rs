use std::sync::Arc;

use glam::{Vec2, Vec3};

use super::*;
use crate::font::fixture_tests::{FontBuilder, fixture_builder, fixture_font};
use crate::material::BlendMode;
use crate::mesh_tests::{
    assert_close, assert_faces_match_normals, assert_watertight, assert_well_formed, signed_volume,
    surface_area,
};
use crate::texture::TextureId;

/// Area of the fixture's ring glyph in square ems (see the font tests).
const RING_AREA: f32 = 10.0 / 3.0 * (0.35 * 0.35 - 0.15 * 0.15);

fn assert_closed_solid(mesh: &MeshData) {
    assert_well_formed(mesh);
    assert_faces_match_normals(mesh);
    assert_watertight(mesh);
    assert!(signed_volume(mesh) > 0.0, "faces must wind outward");
}

fn bounds(mesh: &MeshData) -> (Vec3, Vec3) {
    let aabb = mesh.local_aabb().expect("bounds");
    (aabb.min, aabb.max)
}

fn origins(layout: &TextLayout) -> Vec<Vec2> {
    layout.glyphs().iter().map(|glyph| glyph.origin).collect()
}

#[test]
fn glyphs_advance_along_the_baseline_scaled_by_size() {
    let font = fixture_font();
    let options = TextOptions::default().with_size(2.0);
    let layout = TextLayout::new("IO.", &font, &options);
    assert_eq!(
        origins(&layout),
        [Vec2::ZERO, Vec2::new(0.8, 0.0), Vec2::new(2.2, 0.0)]
    );
    assert_eq!(
        layout
            .glyphs()
            .iter()
            .map(|g| (g.ch, g.glyph))
            .collect::<Vec<_>>(),
        [('I', 2), ('O', 3), ('.', 5)]
    );
    assert_close(layout.width(), (0.4 + 0.7 + 0.3) * 2.0, 1e-6);
    // One line: ascent 0.8 em above the baseline, descent 0.2 em below.
    let (min, max) = layout.bounds();
    assert_close(max.y, 1.6, 1e-6);
    assert_close(min.y, -0.4, 1e-6);
    assert_close(layout.height(), 2.0, 1e-6);
    assert_eq!(layout.line_count(), 1);
}

#[test]
fn kerning_pulls_pairs_together_only_when_enabled() {
    let font = fixture_font();
    let kerned = TextLayout::new("AV", &font, &TextOptions::default());
    assert_close(kerned.glyphs()[1].origin.x, 0.42, 1e-6);
    assert_close(kerned.width(), 0.92, 1e-6);

    let plain = TextLayout::new("AV", &font, &TextOptions::default().with_kerning(false));
    assert_close(plain.glyphs()[1].origin.x, 0.5, 1e-6);
    // The pair is directional.
    let reversed = TextLayout::new("VA", &font, &TextOptions::default());
    assert_close(reversed.glyphs()[1].origin.x, 0.5, 1e-6);
}

#[test]
fn letter_spacing_separates_glyphs_without_padding_the_line() {
    let font = fixture_font();
    let options = TextOptions::default().with_letter_spacing(0.1);
    let layout = TextLayout::new("III", &font, &options);
    assert_close(layout.glyphs()[1].origin.x, 0.5, 1e-6);
    assert_close(layout.glyphs()[2].origin.x, 1.0, 1e-6);
    assert_close(layout.width(), 1.4, 1e-6);
}

#[test]
fn lines_stack_downward_and_align_independently() {
    let font = fixture_font();
    let text = "I\r\nIO\n";
    let left = TextLayout::new(text, &font, &TextOptions::default().with_line_height(2.0));
    assert_eq!(left.line_count(), 3);
    assert_eq!(left.glyphs().len(), 3, "line breaks produce no glyphs");
    assert_eq!(
        left.glyphs().iter().map(|g| g.line).collect::<Vec<_>>(),
        [0, 1, 1]
    );
    // Natural line height is 1.1 em, doubled.
    assert_close(left.glyphs()[1].origin.y, -2.2, 1e-6);
    let (min, max) = left.bounds();
    assert_close(min.x.abs() + max.x, 1.1, 1e-6);
    assert_close(min.y, -4.4 - 0.2, 1e-6);

    let centered = TextLayout::new(
        "I\nIO",
        &font,
        &TextOptions::default().with_align(TextAlign::Center),
    );
    assert_eq!(
        origins(&centered),
        [
            Vec2::new(-0.2, 0.0),
            Vec2::new(-0.55, -1.1),
            Vec2::new(-0.15, -1.1)
        ]
    );
    assert_close(centered.center().x, 0.0, 1e-6);

    let right = TextLayout::new(
        "I\nIO",
        &font,
        &TextOptions::default().with_align(TextAlign::Right),
    );
    assert_close(right.glyphs()[0].origin.x, -0.4, 1e-6);
    assert_close(right.glyphs()[1].origin.x, -1.1, 1e-6);
    assert_close(right.bounds().1.x, 0.0, 1e-6);
}

#[test]
fn tabs_advance_four_spaces_and_control_characters_vanish() {
    let font = fixture_font();
    let options = TextOptions::default();
    let tabbed = TextLayout::new("I\tI", &font, &options);
    let spaced = TextLayout::new("I    I", &font, &options);
    assert_eq!(tabbed.glyphs().len(), 2);
    assert_close(
        tabbed.glyphs()[1].origin.x,
        spaced.glyphs()[5].origin.x,
        1e-6,
    );
    assert_close(tabbed.width(), spaced.width(), 1e-6);

    // Without this, a stray control character would render as a missing-glyph box.
    let noisy = TextLayout::new("I\u{7}\u{1b}O", &font, &options);
    assert_eq!(
        origins(&noisy),
        origins(&TextLayout::new("IO", &font, &options))
    );
}

#[test]
fn empty_text_is_one_empty_line() {
    let font = fixture_font();
    let layout = TextLayout::new("", &font, &TextOptions::default());
    assert!(layout.glyphs().is_empty());
    assert_eq!(layout.line_count(), 1);
    assert_eq!(layout.width(), 0.0);
    assert_close(layout.height(), 1.0, 1e-6);
    assert!(text_mesh("", &font, &TextOptions::default()).is_empty());
    assert!(text_mesh(" \n ", &font, &TextOptions::default()).is_empty());
}

#[test]
fn a_degenerate_size_falls_back_to_one_unit() {
    let font = fixture_font();
    for size in [0.0, -3.0, f32::NAN, f32::INFINITY] {
        let options = TextOptions::default().with_size(size);
        assert_close(TextLayout::new("I", &font, &options).width(), 0.4, 1e-6);
        assert_closed_solid(&text_mesh("I", &font, &options));
    }
}

#[test]
fn letters_extrude_into_closed_solids_of_the_glyph_area() {
    let font = fixture_font();
    let options = TextOptions::default().with_size(2.0).with_depth(0.5);
    let bar = text_mesh("I", &font, &options);
    assert_closed_solid(&bar);
    assert_close(signed_volume(&bar), 0.2 * 0.7 * 4.0 * 0.5, 1e-4);
    let (min, max) = bounds(&bar);
    assert!((min - Vec3::new(0.2, 0.0, 0.0)).length() < 1e-5);
    assert!((max - Vec3::new(0.6, 1.4, 0.5)).length() < 1e-5);
}

#[test]
fn counters_are_cut_through_as_holes() {
    let font = fixture_font();
    let options = TextOptions::default().with_curve_segments(24);
    let ring = text_mesh("O", &font, &options);
    assert_closed_solid(&ring);
    assert_close(signed_volume(&ring), RING_AREA * 0.2, 5e-3);
    // The hole has walls of its own: more lateral area than the outer rim alone.
    let outer_only = 10.0 / 3.0 * 0.35 * 0.35 * 2.0;
    assert!(surface_area(&ring) > outer_only);
}

#[test]
fn strings_merge_every_letter_at_its_layout_position() {
    let font = fixture_font();
    let options = TextOptions::default();
    let one = text_mesh("I", &font, &options);
    let spaced = text_mesh("I I", &font, &options);
    assert_closed_solid(&spaced);
    assert_eq!(
        spaced.indices.len(),
        one.indices.len() * 2,
        "spaces add nothing"
    );
    assert_close(signed_volume(&spaced), signed_volume(&one) * 2.0, 1e-4);
    // Second bar: advance 0.4 + space 0.25, then the bar's own 0.1..0.3 extent.
    assert_close(bounds(&spaced).1.x, 0.4 + 0.25 + 0.3, 1e-5);

    let multi = text_mesh("I\nI", &font, &options);
    assert_close(bounds(&multi).0.y, -1.1, 1e-5);
}

#[test]
fn composite_and_multi_part_glyphs_extrude_every_part() {
    let font = fixture_font();
    let colon = text_mesh(":", &font, &TextOptions::default().with_depth(1.0));
    assert_closed_solid(&colon);
    assert_close(signed_volume(&colon), 0.01 + 0.0025, 1e-4);
}

#[test]
fn unmapped_characters_render_the_missing_glyph_box() {
    let font = fixture_font();
    let tofu = text_mesh("?", &font, &TextOptions::default().with_depth(1.0));
    assert_closed_solid(&tofu);
    assert_close(signed_volume(&tofu), 0.5 * 0.7 - 0.3 * 0.5, 1e-4);
}

#[test]
fn bevels_extend_letters_beyond_their_faces() {
    let font = fixture_font();
    let options = TextOptions::default()
        .with_depth(0.3)
        .with_bevel(Bevel::new(0.05, 0.02));
    let mesh = text_mesh("IO", &font, &options);
    assert_closed_solid(&mesh);
    let (min, max) = bounds(&mesh);
    assert_close(min.z, -0.05, 1e-5);
    assert_close(max.z, 0.35, 1e-5);
    assert_close(min.x, 0.1 - 0.02, 1e-4);
}

#[test]
fn zero_depth_text_is_flat_and_faces_forward() {
    let font = fixture_font();
    let flat = text_mesh("I", &font, &TextOptions::default().with_depth(0.0));
    assert_well_formed(&flat);
    assert_faces_match_normals(&flat);
    assert!(
        flat.vertices
            .iter()
            .all(|v| Vec3::from(v.normal) == Vec3::Z)
    );
    assert!(flat.vertices.iter().all(|v| v.pos[2] == 0.0));
    assert_close(surface_area(&flat), 0.14, 1e-5);
}

#[test]
fn long_strings_stay_within_the_index_budget() {
    let font = fixture_font();
    // Detail is traded away first: a string that fits only at lower resolution keeps every
    // letter.
    let detailed = TextOptions::default()
        .with_curve_segments(32)
        .with_bevel(Bevel::new(0.02, 0.02).with_segments(8));
    let text = "O".repeat(120);
    let mesh = text_mesh(&text, &font, &detailed);
    assert_closed_solid(&mesh);
    assert!(mesh.vertices.len() <= usize::from(u16::MAX));
    let full = signed_volume(&text_mesh("O", &font, &detailed)) * 120.0;
    assert_close(signed_volume(&mesh), full, 0.08);
    assert_close(bounds(&mesh).1.x, 0.7 * 120.0, 1e-3);

    // When even the coarsest letters cannot all fit, whole trailing letters are dropped
    // instead of the mesh collapsing.
    let endless = "I".repeat(4000);
    let truncated = text_mesh(&endless, &font, &TextOptions::default());
    assert_closed_solid(&truncated);
    let per_letter = text_mesh("I", &font, &TextOptions::default());
    let kept = truncated.vertices.len() / per_letter.vertices.len();
    assert_eq!(kept, usize::from(u16::MAX) / per_letter.vertices.len());
    assert_eq!(truncated.indices.len(), per_letter.indices.len() * kept);
}

#[test]
fn per_letter_geometry_shares_meshes_between_repeated_letters() {
    let font = fixture_font();
    let options = TextOptions::default().with_align(TextAlign::Center);
    let glyphs = TextGeometry::glyphs("IO I", &font, &options);
    assert_eq!(glyphs.iter().map(|g| g.ch).collect::<String>(), "IOI");

    let layout = TextLayout::new("IO I", &font, &options);
    assert_eq!(glyphs[2].origin, layout.glyphs()[3].origin);
    let mesh = |glyph: &TextGlyph| match &glyph.geometry {
        Geometry::Custom(mesh) => Arc::clone(mesh),
        other => panic!("expected a custom mesh, got {other:?}"),
    };
    assert!(Arc::ptr_eq(&mesh(&glyphs[0]), &mesh(&glyphs[2])));
    assert!(!Arc::ptr_eq(&mesh(&glyphs[0]), &mesh(&glyphs[1])));
    // Each letter is modeled around its own origin, not its place in the string.
    assert_close(bounds(&mesh(&glyphs[2])).0.x, 0.1, 1e-5);
    assert_closed_solid(&mesh(&glyphs[1]));

    let merged = TextGeometry::new("IO I", &font, &options);
    let total: usize = glyphs.iter().map(|g| mesh(g).indices.len()).sum();
    assert_eq!(merged.to_mesh_data().indices.len(), total);
}

/// Atlas alpha at `point` (ems, relative to the glyph origin), nearest texel.
fn sample(atlas: &SdfFontAtlas, glyph: u16, point: Vec2) -> f32 {
    let placed = atlas.glyph(glyph).expect("glyph baked");
    let texture = atlas.texture();
    let extent = Vec2::new(texture.width() as f32, texture.height() as f32);
    let t = (point - placed.plane_min) / (placed.plane_max - placed.plane_min);
    let uv = Vec2::new(
        placed.uv_min.x + t.x * (placed.uv_max.x - placed.uv_min.x),
        placed.uv_max.y + t.y * (placed.uv_min.y - placed.uv_max.y),
    );
    let texel = (uv * extent).floor();
    let index = (texel.y as usize * texture.width() as usize + texel.x as usize) * 4;
    f32::from(texture.rgba()[index + 3]) / 255.0
}

#[test]
fn distance_fields_cross_one_half_on_the_outline() {
    let font = fixture_font();
    let config = SdfAtlasConfig::default().with_em_px(40).with_spread_px(4);
    let atlas = SdfFontAtlas::build(&font, "IO. I".chars(), &config);
    assert_eq!(atlas.len(), 3, "duplicates and blanks take no space");
    assert!(!atlas.is_empty());
    assert_close(atlas.spread_em(), 0.1, 1e-6);
    assert!(atlas.glyph(font.glyph_id(' ')).is_none());
    assert!(atlas.glyph(font.glyph_id('A')).is_none());

    // The bar is 8 texels wide: the texel centers beside its axis are 3.5 texels inside.
    let bar = font.glyph_id('I');
    assert_close(
        sample(&atlas, bar, Vec2::new(0.2, 0.35)),
        0.5 + 3.5 / 8.0,
        0.01,
    );
    // Half a texel either side of the left edge straddles the 0.5 iso-line symmetrically.
    let inside = sample(&atlas, bar, Vec2::new(0.1 + 0.0125, 0.35));
    let outside = sample(&atlas, bar, Vec2::new(0.1 - 0.0125, 0.35));
    assert!(inside > 0.5 && outside < 0.5, "{inside} / {outside}");
    assert_close(inside + outside, 1.0, 0.02);
    assert_close(inside - outside, 1.0 / 8.0, 0.1);
    // Far outside, the field bottoms out.
    assert!(sample(&atlas, bar, Vec2::new(0.02, 0.35)) < 0.1);

    // The ring's counter is outside the glyph; its band is inside.
    let ring = font.glyph_id('O');
    assert!(sample(&atlas, ring, Vec2::new(0.35, 0.35)) < 0.2);
    assert!(sample(&atlas, ring, Vec2::new(0.1, 0.35)) > 0.8);
    assert!(sample(&atlas, ring, Vec2::new(0.35, 0.6)) > 0.8);
}

#[test]
fn atlas_coverage_matches_the_glyph_area() {
    let font = fixture_font();
    let config = SdfAtlasConfig::default().with_em_px(64).with_spread_px(4);
    let atlas = SdfFontAtlas::build(&font, ['O'], &config);
    let texture = atlas.texture();
    let texels = texture.rgba().as_chunks::<4>().0;
    let covered = texels.iter().filter(|texel| texel[3] > 127).count();
    assert_close(covered as f32 / (64.0 * 64.0), RING_AREA, 0.03);
    assert!(texels.iter().all(|texel| texel[..3] == [255; 3]));
    assert!(!texture.srgb(), "distance data must not be gamma-decoded");
}

#[test]
fn atlas_packs_glyphs_without_overlap_inside_the_size_limit() {
    let font = fixture_font();
    let atlas = SdfFontAtlas::build(&font, font.chars(), &SdfAtlasConfig::default());
    assert_eq!(atlas.len(), 6);
    let glyphs: Vec<SdfGlyph> = font
        .chars()
        .filter_map(|ch| atlas.glyph(font.glyph_id(ch)).copied())
        .collect();
    for (i, a) in glyphs.iter().enumerate() {
        assert!(a.uv_min.cmpge(Vec2::ZERO).all() && a.uv_max.cmple(Vec2::ONE).all());
        assert!(a.uv_min.cmplt(a.uv_max).all());
        for b in &glyphs[i + 1..] {
            let disjoint = a.uv_max.cmple(b.uv_min).any() || b.uv_max.cmple(a.uv_min).any();
            assert!(disjoint, "{a:?} overlaps {b:?}");
        }
    }

    // A limit too small for a glyph leaves it out instead of failing the whole atlas.
    let tight = SdfAtlasConfig::default().with_em_px(128).with_max_size(64);
    let partial = SdfFontAtlas::build(&font, font.chars(), &tight);
    assert!(partial.glyph(font.glyph_id('.')).is_some());
    assert!(partial.glyph(font.glyph_id('O')).is_none());
    assert!(partial.texture().width() <= 64 && partial.texture().height() <= 64);

    // A glyph thousands of ems across (here: a font declaring one unit per em) is skipped before
    // any texels are allocated for it.
    let vast = crate::Font::from_bytes(
        FontBuilder {
            units_per_em: 1,
            ..fixture_builder()
        }
        .build(),
    )
    .expect("font parses");
    assert!(SdfFontAtlas::build(&vast, vast.chars(), &SdfAtlasConfig::default()).is_empty());

    let empty = SdfFontAtlas::build(&font, [' '], &SdfAtlasConfig::default());
    assert!(empty.is_empty());
    assert_eq!((empty.texture().width(), empty.texture().height()), (1, 1));
}

#[test]
fn label_quads_frame_each_glyph_with_the_spread_margin() {
    let font = fixture_font();
    let config = SdfAtlasConfig::default().with_em_px(40).with_spread_px(4);
    let atlas = SdfFontAtlas::ascii(&font, &config);
    let options = TextOptions::default().with_size(2.0);
    let mesh = sdf_text_mesh("I ZI", &font, &atlas, &options);
    assert_well_formed(&mesh);
    assert_faces_match_normals(&mesh);
    // The space has no quad; the unmapped 'Z' shows the font's missing-glyph box.
    assert_eq!((mesh.vertices.len(), mesh.indices.len()), (12, 18));
    assert!(
        mesh.vertices
            .iter()
            .all(|v| Vec3::from(v.normal) == Vec3::Z)
    );

    // First quad: the bar (0.1..0.3 × 0..0.7 em) grown by the 0.1 em spread, at size 2.
    let (bottom_left, top_right) = (mesh.vertices[0], mesh.vertices[2]);
    assert!((Vec3::from(bottom_left.pos) - Vec3::new(0.0, -0.2, 0.0)).length() < 1e-5);
    assert!((Vec3::from(top_right.pos) - Vec3::new(0.8, 1.6, 0.0)).length() < 1e-5);
    // The top of the glyph samples the top (first) rows of its atlas cell.
    let placed = atlas.glyph(font.glyph_id('I')).expect("baked");
    assert_eq!(bottom_left.uv, [placed.uv_min.x, placed.uv_max.y]);
    assert_eq!(top_right.uv, [placed.uv_max.x, placed.uv_min.y]);

    // The last quad sits at its layout position: after 'I', ' ', and the missing glyph.
    let last = Vec3::from(mesh.vertices[8].pos);
    assert_close(last.x, (0.4 + 0.25 + 0.6) * 2.0, 1e-5);

    // Characters that were never baked are skipped without disturbing the rest.
    let sparse = SdfFontAtlas::build(&font, ['I'], &config);
    let mesh = sdf_text_mesh("OIO", &font, &sparse, &options);
    assert_eq!(mesh.vertices.len(), 4);
    assert_close(mesh.vertices[0].pos[0], 0.7 * 2.0, 1e-5);

    let geometry = SdfTextGeometry::new("I", &font, &atlas, &options);
    assert_eq!(geometry.to_mesh_data().vertices.len(), 4);
}

#[test]
fn label_material_cuts_out_at_the_outline() {
    let texture = TextureId::from_raw(3);
    let material = SdfFontAtlas::material(texture, 0xff8800);
    assert_eq!(material.albedo_map, Some(texture));
    assert_close(material.alpha_cutoff, 0.5, 1e-6);
    assert!(material.double_sided);
    assert_eq!(material.blend_mode, BlendMode::Opaque);
}

#[test]
fn kerning_free_fonts_and_options_round_trip_through_builders() {
    let font = crate::Font::from_bytes(
        FontBuilder {
            kerning: Vec::new(),
            ..fixture_builder()
        }
        .build(),
    )
    .expect("font parses");
    assert_close(
        TextLayout::new("AV", &font, &TextOptions::default()).width(),
        1.0,
        1e-6,
    );

    let extrude = ExtrudeOptions::default().with_depth(0.7).with_steps(3);
    let options = TextOptions::default().with_extrude(extrude);
    assert_eq!(options.extrude, extrude);
    assert_eq!(
        TextOptions::default().extrude.curve_segments,
        DEFAULT_TEXT_CURVE_SEGMENTS
    );
}
