use glam::Vec2;

use super::fixture_tests::{
    CmapKind, Component, FontBuilder, TestGlyph, fixture_builder, fixture_font, rect, retag,
};
use super::*;
use crate::math::hash;
use crate::mesh_tests::assert_close;

fn parse(builder: &FontBuilder) -> Font {
    Font::from_bytes(builder.build()).expect("font parses")
}

fn shape_area(shape: &Shape2D) -> f32 {
    shape.extract_points(48).area()
}

#[test]
fn metrics_are_normalized_to_the_em_square() {
    let font = fixture_font();
    assert_eq!(font.units_per_em(), 1000);
    assert_eq!(font.glyph_count(), 8);
    assert_close(font.ascent(), 0.8, 1e-6);
    assert_close(font.descent(), -0.2, 1e-6);
    assert_close(font.line_gap(), 0.1, 1e-6);
    assert_close(font.line_height(), 1.1, 1e-6);
    assert_close(font.advance(font.glyph_id('O')), 0.7, 1e-6);
    assert_eq!(
        font.advance(999),
        0.0,
        "out-of-range glyph ids have no advance"
    );
}

#[test]
fn characters_map_to_glyphs_and_unknown_ones_fall_back_to_notdef() {
    let font = fixture_font();
    assert_eq!(
        [' ', 'I', 'O', ':', '.', 'A', 'V'].map(|ch| font.glyph_id(ch)),
        [1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(font.glyph_id('Z'), 0);
    assert!(font.has_glyph('I') && !font.has_glyph('Z'));
    assert_eq!(font.chars().collect::<String>(), " .:AIOV");
}

#[test]
fn every_cmap_layout_yields_the_same_mapping() {
    let reference: Vec<char> = fixture_font().chars().collect();
    for cmap in [CmapKind::RangeOffsets, CmapKind::Groups, CmapKind::MacRoman] {
        let font = parse(&FontBuilder {
            cmap,
            ..fixture_builder()
        });
        assert_eq!(font.chars().collect::<Vec<_>>(), reference, "{cmap:?}");
        for &ch in &reference {
            assert_eq!(
                font.glyph_id(ch),
                fixture_font().glyph_id(ch),
                "{cmap:?} {ch:?}"
            );
        }
    }
}

#[test]
fn legacy_mac_roman_tables_map_ascii_only() {
    let mut builder = FontBuilder {
        cmap: CmapKind::MacRoman,
        ..fixture_builder()
    };
    // Mac Roman 0x8E is 'é', not U+008E: codes past ASCII must not leak through as Latin-1.
    builder.chars.push(('\u{8e}', 5));
    let font = parse(&builder);
    assert_eq!(font.chars().collect::<String>(), " .:AIOV");
    assert_eq!(font.glyph_id('I'), 2);
    assert_eq!(font.glyph_id('\u{8e}'), 0);
}

#[test]
fn format_12_reaches_beyond_the_basic_multilingual_plane() {
    let mut builder = FontBuilder {
        cmap: CmapKind::Groups,
        ..fixture_builder()
    };
    builder.chars.push(('😀', 5));
    let font = parse(&builder);
    assert_eq!(font.glyph_id('😀'), 5);

    // Format 4 cannot express it, and must simply not map it.
    builder.cmap = CmapKind::Deltas;
    assert_eq!(parse(&builder).glyph_id('😀'), 0);
}

/// Byte offset of table `tag` in a serialized font.
fn table_offset(font: &[u8], tag: &[u8; 4]) -> usize {
    let tables = usize::from(u16::from_be_bytes([font[4], font[5]]));
    (0..tables)
        .map(|i| 12 + i * 16)
        .find(|&record| &font[record..record + 4] == tag)
        .map(|record| {
            u32::from_be_bytes([
                font[record + 8],
                font[record + 9],
                font[record + 10],
                font[record + 11],
            ]) as usize
        })
        .expect("table present")
}

#[test]
fn overlapping_full_range_cmap_groups_are_bounded() {
    // Two thousand groups that each claim the entire code space would mean billions of
    // lookups if every group were walked in full.
    let mut builder = FontBuilder {
        cmap: CmapKind::Groups,
        ..fixture_builder()
    };
    builder.chars = (0..2000_u32)
        .filter_map(|i| Some((char::from_u32(0x4E00 + i)?, 2)))
        .collect();
    let mut data = builder.build();
    let groups = table_offset(&data, b"cmap") + 12 + 16;
    for group in 0..2000 {
        let record = groups + group * 12;
        data[record..record + 4].copy_from_slice(&0_u32.to_be_bytes());
        data[record + 4..record + 8].copy_from_slice(&0x10_FFFF_u32.to_be_bytes());
        data[record + 8..record + 12].copy_from_slice(&0_u32.to_be_bytes());
    }
    let font = Font::from_bytes(data).expect("font parses");
    // Glyph ids past the font's eight glyphs are discarded, so only the first few codes map.
    assert_eq!(font.chars().count(), 7);
    assert_eq!(font.glyph_id('\u{2}'), 2);
}

#[test]
fn format_12_is_accepted_on_any_unicode_platform_encoding() {
    // Some system fonts file their only table under platform 0 (Unicode), encoding 3.
    let mut data = FontBuilder {
        cmap: CmapKind::Groups,
        ..fixture_builder()
    }
    .build();
    let record = table_offset(&data, b"cmap") + 4;
    data[record..record + 4].copy_from_slice(&[0, 0, 0, 3]);
    let font = Font::from_bytes(data).expect("font parses");
    assert_eq!(font.chars().collect::<String>(), " .:AIOV");

    // An encoding nobody can interpret is not guessed at.
    let mut data = fixture_builder().build();
    let record = table_offset(&data, b"cmap") + 4;
    data[record..record + 4].copy_from_slice(&[0, 3, 0, 5]);
    assert_eq!(
        Font::from_bytes(data).err(),
        Some(FontError::MissingTable("cmap (Unicode subtable)"))
    );
}

#[test]
fn mappings_to_missing_glyphs_are_dropped() {
    let mut builder = fixture_builder();
    builder.chars.push(('Q', 200));
    assert_eq!(parse(&builder).glyph_id('Q'), 0);
}

#[test]
fn glyphs_past_the_last_metric_record_share_its_advance() {
    let font = parse(&FontBuilder {
        metric_count: Some(3),
        ..fixture_builder()
    });
    assert_close(font.advance(1), 0.25, 1e-6);
    assert_close(font.advance(2), 0.4, 1e-6);
    for glyph in 3..8 {
        assert_close(font.advance(glyph), 0.4, 1e-6);
    }
}

#[test]
fn kerning_is_directional_and_absent_pairs_are_zero() {
    let font = fixture_font();
    let (a, v) = (font.glyph_id('A'), font.glyph_id('V'));
    assert_close(font.kerning(a, v), -0.08, 1e-6);
    assert_eq!(font.kerning(v, a), 0.0);

    let unkerned = parse(&FontBuilder {
        kerning: Vec::new(),
        ..fixture_builder()
    });
    assert_eq!(unkerned.kerning(a, v), 0.0);
}

#[test]
fn simple_outlines_decode_to_em_coordinates() {
    let font = fixture_font();
    let outline = font.outline(font.glyph_id('I'));
    let expected = [(0.1, 0.0), (0.1, 0.7), (0.3, 0.7), (0.3, 0.0)];
    assert_eq!(outline.contours().len(), 1);
    for (point, (x, y)) in outline.contours()[0].iter().zip(expected) {
        assert!(point.on_curve);
        assert!((point.point - Vec2::new(x, y)).length() < 1e-6);
    }
    let (min, max) = outline.bounds().expect("bounds");
    assert!((min - Vec2::new(0.1, 0.0)).length() < 1e-6);
    assert!((max - Vec2::new(0.3, 0.7)).length() < 1e-6);

    assert!(font.outline(font.glyph_id(' ')).is_empty());
    assert!(font.outline(9999).is_empty());
    assert_eq!(font.outline(9999).bounds(), None);
}

#[test]
fn packed_and_plain_encodings_decode_identically() {
    let reference = fixture_font();
    for (compact, long_loca) in [(false, false), (false, true), (true, true)] {
        let font = parse(&FontBuilder {
            compact,
            long_loca,
            ..fixture_builder()
        });
        for glyph in 0..8 {
            assert_eq!(
                font.outline(glyph),
                reference.outline(glyph),
                "glyph {glyph} (compact {compact}, long loca {long_loca})"
            );
        }
    }
}

#[test]
fn composite_glyphs_place_and_scale_their_components() {
    let font = fixture_font();
    let outline = font.outline(font.glyph_id(':'));
    assert_eq!(outline.contours().len(), 2);
    let corners = |contour: &[GlyphPoint]| {
        let first = contour[0].point;
        contour.iter().fold((first, first), |(lo, hi), p| {
            (lo.min(p.point), hi.max(p.point))
        })
    };
    let (lower_min, lower_max) = corners(&outline.contours()[0]);
    assert!((lower_min - Vec2::new(0.1, 0.0)).length() < 1e-6);
    assert!((lower_max - Vec2::new(0.2, 0.1)).length() < 1e-6);
    // The upper dot is the same glyph at half scale, lifted 400 units.
    let (upper_min, upper_max) = corners(&outline.contours()[1]);
    assert!((upper_min - Vec2::new(0.05, 0.4)).length() < 1e-6);
    assert!((upper_max - Vec2::new(0.1, 0.45)).length() < 1e-6);
}

#[test]
fn nested_composites_compose_their_transforms() {
    let mut builder = fixture_builder();
    // Glyph 8 references the colon (itself a composite) at half scale, shifted right.
    builder.glyphs.push((
        TestGlyph::Composite(vec![Component {
            glyph: 4,
            dx: 1000,
            dy: 0,
            scale: Some(0.5),
            mirror: false,
        }]),
        300,
    ));
    let outline = parse(&builder).outline(8);
    let (min, max) = outline.bounds().expect("bounds");
    // Colon spans x 50..200, y 0..450 → halved and moved one em right.
    assert!((min - Vec2::new(1.025, 0.0)).length() < 1e-5, "{min}");
    assert!((max - Vec2::new(1.1, 0.225)).length() < 1e-5, "{max}");
}

#[test]
fn mirrored_components_keep_their_counters_as_holes() {
    let mut builder = fixture_builder();
    // The ring flipped left-to-right about x = 0, then moved back onto its advance box.
    builder.glyphs.push((
        TestGlyph::Composite(vec![Component {
            glyph: 3,
            dx: 700,
            dy: 0,
            scale: None,
            mirror: true,
        }]),
        700,
    ));
    let font = parse(&builder);
    let (mirrored, upright) = (font.outline(8), font.outline(3));
    assert_eq!(mirrored.bounds(), upright.bounds());
    let shapes = mirrored.shapes(1.0);
    assert_eq!((shapes.len(), shapes[0].holes().len()), (1, 1));
    assert_close(
        shape_area(&shapes[0]),
        shape_area(&upright.shapes(1.0)[0]),
        1e-4,
    );

    // Mirroring reverses point order so solids still wind clockwise next to unmirrored parts.
    let signed_area = |contour: &[GlyphPoint]| -> f32 {
        (0..contour.len())
            .map(|i| {
                contour[i]
                    .point
                    .perp_dot(contour[(i + 1) % contour.len()].point)
            })
            .sum()
    };
    for (a, b) in mirrored.contours().iter().zip(upright.contours()) {
        assert_eq!(signed_area(a) > 0.0, signed_area(b) > 0.0);
    }
}

#[test]
fn overlapping_strokes_stay_solid() {
    let mut builder = fixture_builder();
    // A slashed zero as variable fonts draw it: the ring plus a bar across its counter, wound
    // the same way as the ring's outer contour.
    let TestGlyph::Simple(mut contours) = builder.glyphs[3].0.clone() else {
        panic!("the ring is a simple glyph");
    };
    contours.push(rect(100, 300, 600, 400));
    builder.glyphs.push((TestGlyph::Simple(contours), 700));
    let shapes = parse(&builder).outline(8).shapes(1.0);
    assert_eq!(
        shapes.iter().map(|s| s.holes().len()).collect::<Vec<_>>(),
        [1, 0]
    );
    assert_close(shape_area(&shapes[1]), 0.5 * 0.1, 1e-4);
}

#[test]
fn self_referencing_composites_terminate_with_an_empty_outline() {
    let mut builder = fixture_builder();
    builder.glyphs.push((
        TestGlyph::Composite(vec![
            Component {
                glyph: 8,
                dx: 10,
                dy: 0,
                scale: None,
                mirror: false,
            },
            Component {
                glyph: 8,
                dx: 0,
                dy: 10,
                scale: None,
                mirror: false,
            },
        ]),
        300,
    ));
    let font = parse(&builder);
    assert!(font.outline(8).is_empty());
    // The damage is contained to that glyph.
    assert!(!font.outline(2).is_empty());
}

#[test]
fn outlines_become_closed_paths_with_implied_curve_points() {
    let font = fixture_font();
    let paths = font.outline(font.glyph_id('O')).paths(2.0);
    assert_eq!(paths.len(), 2);
    assert!(paths.iter().all(Path2D::is_closed));

    // Each quadrant of the ring is one parabola spanning a corner: its area is 5/6 r².
    let shapes = font.outline(font.glyph_id('O')).shapes(1.0);
    assert_eq!(shapes.len(), 1);
    assert_eq!(shapes[0].holes().len(), 1);
    let expected = 10.0 / 3.0 * (0.35_f32.powi(2) - 0.15_f32.powi(2));
    assert_close(shape_area(&shapes[0]), expected, 2e-3);

    // Scaling the outline scales its area quadratically.
    let doubled = font.outline(font.glyph_id('O')).shapes(2.0);
    assert_close(shape_area(&doubled[0]), expected * 4.0, 2e-3);
}

#[test]
fn glyph_shapes_separate_solids_from_counters() {
    let font = fixture_font();
    let notdef = font.outline(0).shapes(1.0);
    assert_eq!((notdef.len(), notdef[0].holes().len()), (1, 1));
    assert_close(shape_area(&notdef[0]), 0.5 * 0.7 - 0.3 * 0.5, 1e-4);

    let colon = font.outline(font.glyph_id(':')).shapes(1.0);
    assert_eq!(colon.len(), 2);
    assert!(colon.iter().all(|shape| shape.holes().is_empty()));
    assert_close(colon.iter().map(shape_area).sum(), 0.01 + 0.0025, 1e-4);

    let triangle = font.outline(font.glyph_id('A')).shapes(1.0);
    assert_close(shape_area(&triangle[0]), 0.5 * 0.5 * 0.7, 1e-4);
}

#[test]
fn contours_may_start_or_end_on_a_control_point() {
    let mut builder = fixture_builder();
    // The ring's outer contour rotated to begin with a control point.
    let mut rotated = vec![
        (700, 700, false),
        (700, 350, true),
        (700, 0, false),
        (350, 0, true),
        (0, 0, false),
        (0, 350, true),
        (0, 700, false),
        (350, 700, true),
    ];
    builder
        .glyphs
        .push((TestGlyph::Simple(vec![rotated.clone()]), 700));
    // …and rotated the other way, so the closing segment is the curve.
    rotated.rotate_right(1);
    builder.glyphs.push((TestGlyph::Simple(vec![rotated]), 700));
    let font = parse(&builder);
    let expected = 10.0 / 3.0 * 0.35_f32.powi(2);
    for glyph in [8, 9] {
        let shapes = font.outline(glyph).shapes(1.0);
        assert_eq!(shapes.len(), 1, "glyph {glyph}");
        assert_close(shape_area(&shapes[0]), expected, 2e-3);
    }
}

#[test]
fn single_point_contours_are_ignored() {
    let mut builder = fixture_builder();
    builder.glyphs.push((
        TestGlyph::Simple(vec![vec![(50, 50, true)], rect(0, 0, 100, 100)]),
        200,
    ));
    let outline = parse(&builder).outline(8);
    assert_eq!(outline.contours().len(), 1);
    assert_eq!(outline.paths(1.0).len(), 1);
}

#[test]
fn collections_expose_their_first_face() {
    let font = Font::from_bytes(fixture_builder().build_collection()).expect("collection parses");
    let reference = fixture_font();
    assert_eq!(font.glyph_count(), reference.glyph_count());
    for glyph in 0..8 {
        assert_eq!(font.outline(glyph), reference.outline(glyph));
    }
}

#[test]
fn unsupported_and_invalid_containers_are_classified() {
    assert_eq!(
        Font::from_bytes(Vec::new()).err(),
        Some(FontError::Truncated)
    );
    assert_eq!(
        Font::from_bytes(b"not a font at all".to_vec()).err(),
        Some(FontError::InvalidMagic)
    );
    for (magic, label) in [(b"OTTO", "OpenType CFF"), (b"wOFF", "compressed WOFF")] {
        let mut data = fixture_builder().build();
        data[..4].copy_from_slice(magic);
        assert_eq!(
            Font::from_bytes(data).err(),
            Some(FontError::UnsupportedOutlines(label))
        );
    }

    // A TrueType-flavored container that actually carries PostScript outlines.
    let mut cff = fixture_builder().build();
    retag(&mut cff, b"glyf", b"CFF ");
    assert_eq!(
        Font::from_bytes(cff).err(),
        Some(FontError::UnsupportedOutlines("OpenType CFF"))
    );
}

#[test]
fn missing_required_tables_are_named() {
    for (tag, name) in [
        (b"head", "head"),
        (b"maxp", "maxp"),
        (b"hhea", "hhea"),
        (b"hmtx", "hmtx"),
        (b"loca", "loca"),
        (b"glyf", "glyf"),
        (b"cmap", "cmap"),
    ] {
        let mut data = fixture_builder().build();
        retag(&mut data, tag, b"zzzz");
        assert_eq!(
            Font::from_bytes(data).err(),
            Some(FontError::MissingTable(name))
        );
    }
}

#[test]
fn errors_describe_themselves() {
    let missing = FontError::MissingTable("glyf").to_string();
    assert!(missing.contains("glyf"), "{missing}");
    let unsupported = FontError::UnsupportedOutlines("OpenType CFF").to_string();
    assert!(unsupported.contains("CFF"), "{unsupported}");
    assert!(matches!(
        load_font_from_path("this/font/does/not/exist.ttf"),
        Err(FontError::Io(_))
    ));
    let debug = format!("{:?}", fixture_font());
    assert!(debug.contains("glyphs: 8"), "{debug}");
}

/// Touches every code path that reads font bytes after a successful parse.
fn exercise(font: &Font) {
    for glyph in 0..font.glyph_count().min(64) as u16 {
        let outline = font.outline(glyph);
        let _ = outline.shapes(1.0);
        let _ = font.advance(glyph);
        let _ = font.kerning(glyph, glyph);
    }
    let _ = font.chars().count();
}

#[test]
fn truncated_fonts_never_panic() {
    let data = fixture_builder().build();
    for len in 0..data.len() {
        if let Ok(font) = Font::from_bytes(data[..len].to_vec()) {
            exercise(&font);
        }
    }
}

#[test]
fn corrupted_fonts_never_panic() {
    for (variant, builder) in [
        fixture_builder(),
        FontBuilder {
            cmap: CmapKind::Groups,
            long_loca: true,
            compact: false,
            ..fixture_builder()
        },
        FontBuilder {
            cmap: CmapKind::RangeOffsets,
            ..fixture_builder()
        },
    ]
    .into_iter()
    .enumerate()
    {
        let pristine = builder.build();
        for round in 0..1500_i32 {
            let mut data = pristine.clone();
            let salt = variant as i32 * 7919;
            let flips = 1 + (hash(round, salt) * 4.0) as usize;
            for flip in 0..flips {
                let seed = round * 31 + flip as i32;
                let at = (hash(seed, salt + 1) * data.len() as f32) as usize % data.len();
                data[at] = (hash(seed, salt + 2) * 256.0) as u8;
            }
            if let Ok(font) = Font::from_bytes(data) {
                exercise(&font);
            }
        }
    }
}
