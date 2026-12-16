use glam::Vec3;

use super::*;
use crate::color::srgb_channel_to_linear;

/// The cube from the original PLY format description.
const CUBE: &str = "ply
format ascii 1.0
comment made by Greg Turk
comment this file is a cube
element vertex 8
property float x
property float y
property float z
element face 6
property list uchar int vertex_index
end_header
0 0 0
0 0 1
0 1 1
0 1 0
1 0 0
1 0 1
1 1 1
1 1 0
4 0 1 2 3
4 7 6 5 4
4 0 4 5 1
4 1 5 6 2
4 2 6 7 3
4 3 7 4 0
";

fn bits(values: &[Vec3]) -> Vec<[u32; 3]> {
    values
        .iter()
        .map(|v| v.to_array().map(f32::to_bits))
        .collect()
}

/// A binary file with awkward types, a property to skip, and an element to skip.
fn mixed_binary(big: bool) -> Vec<u8> {
    let name = if big {
        "binary_big_endian"
    } else {
        "binary_little_endian"
    };
    let mut out = format!(
        "ply\nformat {name} 1.0\nelement vertex 3\nproperty double x\nproperty float y\n\
         property short z\nproperty ushort confidence\nproperty uchar red\nproperty uchar green\n\
         property uchar blue\nelement edge 2\nproperty int vertex1\nproperty list ushort float weights\n\
         element face 1\nproperty uchar flags\nproperty list uchar uint vertex_indices\nend_header\n"
    )
    .into_bytes();
    macro_rules! put {
        ($value:expr) => {
            out.extend_from_slice(&if big {
                $value.to_be_bytes()
            } else {
                $value.to_le_bytes()
            })
        };
    }
    for (x, y, z, rgb) in [
        (0.5f64, 1.5f32, -2i16, [255u8, 0, 0]),
        (-3.25, 0.0, 7, [0, 255, 0]),
        (1e-3, -8.0, 300, [0, 0, 255]),
    ] {
        put!(x);
        put!(y);
        put!(z);
        put!(40_000u16);
        out.extend_from_slice(&rgb);
    }
    // Two edges, each with a variable-length list that must be stepped over.
    put!(1i32);
    put!(2u16);
    put!(0.25f32);
    put!(0.75f32);
    put!(2i32);
    put!(0u16);
    // One triangle.
    out.push(9);
    out.push(3);
    put!(2u32);
    put!(1u32);
    put!(0u32);
    out
}

#[test]
fn parses_the_classic_ascii_cube() {
    let cube = parse_ply(CUBE.as_bytes()).unwrap();
    assert_eq!(cube.header.format, PlyFormat::Ascii);
    assert_eq!(
        cube.header.comments,
        ["made by Greg Turk", "this file is a cube"]
    );
    assert_eq!(cube.header.element("vertex").unwrap().count, 8);
    let face = cube.header.element("face").unwrap();
    assert_eq!(
        face.property("vertex_index").unwrap().ty,
        PlyPropertyType::List {
            count: PlyScalarType::U8,
            item: PlyScalarType::I32,
        }
    );
    assert!(!cube.header.is_gaussian_splat());

    assert_eq!(cube.positions.len(), 8);
    assert_eq!(cube.positions[6], Vec3::ONE);
    assert!(cube.normals.is_empty() && cube.colors.is_empty() && cube.uvs.is_empty());
    // Each quad becomes a two-triangle fan around its first corner.
    assert_eq!(cube.triangle_count(), 12);
    assert_eq!(cube.indices[..6], [0, 1, 2, 0, 2, 3]);
    assert_eq!(cube.indices[6..12], [7, 6, 5, 7, 5, 4]);

    let aabb = cube.aabb().unwrap();
    assert_eq!((aabb.min, aabb.max), (Vec3::ZERO, Vec3::ONE));
    assert_eq!(parse_ply_header(CUBE.as_bytes()).unwrap(), cube.header);
}

#[test]
fn both_binary_byte_orders_decode_to_the_same_geometry() {
    let little = parse_ply(&mixed_binary(false)).unwrap();
    let big = parse_ply(&mixed_binary(true)).unwrap();
    assert_eq!(little.header.format, PlyFormat::BinaryLittleEndian);
    assert_eq!(big.header.format, PlyFormat::BinaryBigEndian);

    for asset in [&little, &big] {
        assert_eq!(
            asset.positions,
            [
                Vec3::new(0.5, 1.5, -2.0),
                Vec3::new(-3.25, 0.0, 7.0),
                Vec3::new(1e-3, -8.0, 300.0),
            ]
        );
        assert_eq!(
            asset.colors,
            [
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0]
            ]
        );
        assert_eq!(asset.indices, [2, 1, 0]);
    }
}

#[test]
fn ascii_bodies_tolerate_crlf_and_free_form_whitespace() {
    let source = "ply\r\nformat ascii 1.0\r\nobj_info scanner 7\r\nelement vertex 2\r\n\
                  property float32 x\r\nproperty float32 y\r\nproperty float32 z\r\n\
                  end_header\r\n1 2\r\n3   4e0\t+5 6.0";
    let ply = parse_ply(source.as_bytes()).unwrap();
    assert_eq!(ply.header.comments, ["scanner 7"]);
    assert_eq!(
        ply.positions,
        [Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0)]
    );
}

#[test]
fn sized_type_names_and_property_aliases_are_understood() {
    let source = "ply\nformat ascii 1.0\nelement vertex 1\n\
                  property float64 x\nproperty float32 y\nproperty int16 z\n\
                  property float nx\nproperty float ny\nproperty float nz\n\
                  property uint8 diffuse_red\nproperty uint8 diffuse_green\nproperty uint8 diffuse_blue\n\
                  property float texture_u\nproperty float texture_v\n\
                  end_header\n1 2 3 0 0 1 255 255 0 0.25 0.75\n";
    let ply = parse_ply(source.as_bytes()).unwrap();
    assert_eq!(ply.positions, [Vec3::new(1.0, 2.0, 3.0)]);
    assert_eq!(ply.normals, [Vec3::Z]);
    assert_eq!(ply.colors, [[1.0, 1.0, 0.0, 1.0]]);
    assert_eq!(ply.uvs, [[0.25, 0.75]]);

    for (name, ty) in [("char", PlyScalarType::I8), ("uint", PlyScalarType::U32)] {
        assert_eq!(PlyScalarType::from_name(name), Some(ty));
    }
    assert_eq!(PlyScalarType::from_name("vec3"), None);
    assert_eq!(PlyScalarType::F64.size(), 8);
}

#[test]
fn colors_are_normalized_by_type_and_decoded_from_srgb() {
    let file = |ty: &str, row: &str| {
        format!(
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n\
             property float z\nproperty {ty} red\nproperty {ty} green\nproperty {ty} blue\n\
             property {ty} alpha\nend_header\n0 0 0 {row}\n"
        )
    };
    let mid = srgb_channel_to_linear(128.0 / 255.0);

    let bytes = parse_ply(file("uchar", "255 128 0 51").as_bytes()).unwrap();
    assert_eq!(bytes.colors, [[1.0, mid, 0.0, 0.2]]);

    let words = parse_ply(file("ushort", "65535 0 65535 65535").as_bytes()).unwrap();
    assert_eq!(words.colors, [[1.0, 0.0, 1.0, 1.0]]);

    // Every integer type is normalized by its own maximum: half of it is half brightness. End
    // values alone would not show a wrong divisor, since they clamp to the same result.
    for (ty, half, max) in [
        ("char", "64", 127.0),
        ("short", "16384", 32767.0),
        ("ushort", "32768", 65535.0),
        ("int", "1073741824", 2_147_483_647.0),
        ("uint", "2147483648", 4_294_967_295.0),
    ] {
        let row = format!("{half} {half} {half} {half}");
        let parsed = parse_ply(file(ty, &row).as_bytes()).unwrap();
        let value: f64 = half.parse().unwrap();
        let expected = (value / max) as f32;
        let [red, .., alpha] = parsed.colors[0];
        assert!((alpha - expected).abs() < 1e-6, "{ty} alpha {alpha}");
        assert!(
            (red - srgb_channel_to_linear(expected)).abs() < 1e-6,
            "{ty} red {red}"
        );
    }

    // Floats are already 0..1, still sRGB-encoded unless the caller says otherwise; alpha is
    // never gamma-decoded, and out-of-range values are clamped.
    let floats = file("float", "0.5 2.0 -1.0 0.5");
    let decoded = parse_ply(floats.as_bytes()).unwrap();
    assert_eq!(
        decoded.colors,
        [[srgb_channel_to_linear(0.5), 1.0, 0.0, 0.5]]
    );
    let options = PlyLoadOptions::new().with_linear_colors(true);
    let linear = parse_ply_with_options(floats.as_bytes(), &options).unwrap();
    assert_eq!(linear.colors, [[0.5, 1.0, 0.0, 0.5]]);
}

#[test]
fn faces_may_precede_vertices_and_unknown_elements_are_skipped() {
    let source = "ply\nformat ascii 1.0\n\
                  element face 1\nproperty list uchar int vertex_indices\nproperty list uchar float texcoord\n\
                  element material 2\nproperty float shininess\n\
                  element vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
                  end_header\n3 0 1 2 6 0 0 1 0 0 1\n10\n20\n0 0 0\n1 0 0\n0 1 0\n";
    let ply = parse_ply(source.as_bytes()).unwrap();
    assert_eq!(ply.indices, [0, 1, 2]);
    assert_eq!(ply.positions[2], Vec3::Y);
    assert_eq!(ply.header.elements.len(), 3);
}

#[test]
fn round_trips_through_every_encoding() {
    let asset = PlyAsset::from_positions(vec![
        Vec3::new(0.1, -0.0, 1e-30),
        Vec3::new(1.0 / 3.0, 16_777_216.0, -2.5),
        Vec3::new(f32::MAX, f32::MIN_POSITIVE, 7.0),
        Vec3::new(4.0, 5.0, 6.0),
    ])
    .with_normals(vec![Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_ONE.normalize()])
    .with_colors(vec![
        [1.0, 0.0, 0.0, 1.0],
        [0.2, 0.4, 0.6, 0.5],
        [0.0, 0.0, 0.0, 0.0],
        [0.9, 0.8, 0.7, 0.25],
    ])
    .with_uvs(vec![[0.0, 1.0], [0.125, 0.875], [2.5, -1.5], [0.3, 0.7]])
    .with_indices(vec![0, 1, 2, 2, 1, 3]);

    for format in [
        PlyFormat::Ascii,
        PlyFormat::BinaryLittleEndian,
        PlyFormat::BinaryBigEndian,
    ] {
        let restored = parse_ply(&asset.to_bytes(format)).unwrap();
        assert_eq!(restored.header.format, format);
        assert_eq!(
            bits(&restored.positions),
            bits(&asset.positions),
            "{format:?}"
        );
        assert_eq!(bits(&restored.normals), bits(&asset.normals), "{format:?}");
        assert_eq!(restored.uvs, asset.uvs, "{format:?}");
        assert_eq!(restored.indices, asset.indices, "{format:?}");
        // Colors travel as 8-bit sRGB.
        assert_eq!(restored.colors.len(), asset.colors.len());
        for (restored, original) in restored.colors.iter().zip(&asset.colors) {
            for channel in 0..4 {
                let error = (restored[channel] - original[channel]).abs();
                assert!(
                    error < 4e-3,
                    "{format:?} channel {channel}: {restored:?} vs {original:?}"
                );
            }
        }
    }

    // Attribute arrays of the wrong length are left out instead of corrupting the layout.
    let ragged = PlyAsset::from_positions(vec![Vec3::ZERO, Vec3::ONE]).with_normals(vec![Vec3::Y]);
    let restored = parse_ply(&ragged.to_bytes(PlyFormat::Ascii)).unwrap();
    assert_eq!(restored.positions.len(), 2);
    assert!(restored.normals.is_empty());

    let empty = parse_ply(&PlyAsset::default().to_bytes(PlyFormat::BinaryLittleEndian)).unwrap();
    assert!(empty.positions.is_empty() && empty.indices.is_empty());
}

#[test]
fn meshes_get_computed_normals_and_keep_file_normals() {
    let triangle = PlyAsset::from_positions(vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::splat(9.0)])
        .with_indices(vec![0, 1, 2]);
    let meshes = triangle.to_meshes();
    assert_eq!(meshes.len(), 1);
    assert_eq!(meshes[0].indices, [0, 1, 2]);
    assert_eq!(meshes[0].vertices.len(), 4);
    for vertex in &meshes[0].vertices[..3] {
        assert_eq!(
            vertex.normal.map(f32::to_bits),
            [0.0f32, 0.0, 1.0].map(f32::to_bits),
            "counter-clockwise faces +Z"
        );
    }
    assert_eq!(
        Vec3::from_array(meshes[0].vertices[3].normal),
        Vec3::Y,
        "a vertex no triangle uses still gets a unit normal"
    );

    let authored = triangle
        .clone()
        .with_normals(vec![Vec3::NEG_Z; 4])
        .with_uvs(vec![[0.5, 0.25]; 4]);
    let mesh = &authored.to_meshes()[0];
    assert_eq!(Vec3::from_array(mesh.vertices[0].normal), Vec3::NEG_Z);
    assert_eq!(
        mesh.vertices[0].uv.map(f32::to_bits),
        [0.5f32, 0.25].map(f32::to_bits)
    );

    let cloud = PlyAsset::from_positions(vec![Vec3::ZERO; 5]);
    assert!(cloud.to_meshes().is_empty());
    let dangling = PlyAsset::from_positions(vec![Vec3::ZERO; 3]).with_indices(vec![0, 1, 7]);
    assert!(
        dangling.to_meshes().is_empty(),
        "out-of-range indices are refused"
    );
}

#[test]
fn large_meshes_split_at_the_16_bit_index_limit() {
    // A 300 × 300 grid: 90 000 vertices, more than one `u16`-indexed mesh can address.
    let side = 300u32;
    let positions: Vec<Vec3> = (0..side * side)
        .map(|i| Vec3::new((i % side) as f32, 0.0, (i / side) as f32))
        .collect();
    let mut indices = Vec::new();
    for row in 0..side - 1 {
        for col in 0..side - 1 {
            let a = row * side + col;
            indices.extend([a, a + side, a + 1, a + 1, a + side, a + side + 1]);
        }
    }
    let asset = PlyAsset::from_positions(positions).with_indices(indices);
    let meshes = asset.to_meshes();
    assert!(meshes.len() >= 2);

    let mut rebuilt = Vec::new();
    for mesh in &meshes {
        assert!(mesh.vertices.len() <= MAX_SUBMESH_VERTICES);
        assert_eq!(mesh.indices.len() % 3, 0);
        rebuilt.extend(
            mesh.indices
                .iter()
                .map(|&i| Vec3::from_array(mesh.vertices[usize::from(i)].pos)),
        );
        for vertex in &mesh.vertices {
            assert_eq!(Vec3::from_array(vertex.normal), Vec3::Y);
        }
    }
    let original: Vec<Vec3> = asset
        .indices
        .iter()
        .map(|&i| asset.positions[i as usize])
        .collect();
    assert_eq!(
        rebuilt, original,
        "every triangle survives, in order, with its corners"
    );
}

#[test]
fn point_clouds_carry_their_colors() {
    let ply = PlyAsset::from_positions(vec![Vec3::X, Vec3::Y])
        .with_colors(vec![[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.5]]);
    let points = ply.to_points(PointsMaterial::new([1.0; 3], 0.2));
    assert_eq!(points.positions, ply.positions);
    assert_eq!(points.colors, ply.colors);

    let plain = PlyAsset::from_positions(vec![Vec3::X]).to_points(PointsMaterial::default());
    assert!(plain.colors.is_empty());
    assert!(PlyAsset::default().aabb().is_none());
}

#[test]
fn malformed_headers_are_rejected_with_a_reason() {
    let malformed = |source: &str| match parse_ply(source.as_bytes()) {
        Err(PlyError::MalformedHeader(reason)) => reason,
        other => panic!("expected a header error for {source:?}, got {other:?}"),
    };
    assert_eq!(parse_ply(b""), Err(PlyError::InvalidMagic));
    assert_eq!(parse_ply(b"glTF\x02\0\0\0"), Err(PlyError::InvalidMagic));
    assert_eq!(
        parse_ply(b"plyformat ascii 1.0\n"),
        Err(PlyError::InvalidMagic)
    );

    assert!(malformed("ply\nformat ascii 1.0\nelement vertex 0\n").contains("end_header"));
    assert!(malformed("ply\nelement vertex 0\nend_header\n").contains("format"));
    assert!(malformed("ply\nformat ascii 1.0\nvertex 3\nend_header\n").contains("vertex"));
    assert!(malformed("ply\nformat ascii 1.0\nproperty float x\nend_header\n").contains("before"));
    assert!(malformed("ply\nformat ascii 1.0\nelement vertex -1\nend_header\n").contains("count"));
    assert!(malformed("ply\nformat ascii 1.0\nelement vertex\nend_header\n").contains("count"));
    let header = "ply\nformat ascii 1.0\nelement vertex 1\n";
    assert!(malformed(&format!("{header}property vec3 x\nend_header\n")).contains("vec3"));
    assert!(malformed(&format!("{header}property float\nend_header\n")).contains("name"));
    let float_count = format!("{header}property list float int v\nend_header\n");
    assert!(malformed(&float_count).contains("integer"));
    assert!(malformed(&format!("{header}property float y\nend_header\n0\n")).contains("`x`"));

    for (format, reason) in [
        ("binary_middle_endian 1.0", "binary_middle_endian"),
        ("ascii 2.0", "version 2.0"),
        ("ascii", "version missing"),
    ] {
        let source = format!("ply\nformat {format}\nend_header\n");
        assert_eq!(
            parse_ply(source.as_bytes()),
            Err(PlyError::UnsupportedFormat(reason.to_owned()))
        );
    }

    // A file with no vertex element is legal, just empty.
    let no_vertices = parse_ply(b"ply\nformat ascii 1.0\nend_header\n").unwrap();
    assert!(no_vertices.positions.is_empty());
}

#[test]
fn truncated_and_invalid_bodies_name_the_failing_row() {
    let eof = |element: &str, row: usize| {
        Err::<PlyAsset, _>(PlyError::UnexpectedEof {
            element: element.to_owned(),
            row,
        })
    };
    let binary = mixed_binary(false);
    // Vertex rows are 19 bytes; cut the file in the middle of the second one.
    let marker = b"end_header\n";
    let body_at = binary
        .windows(marker.len())
        .position(|w| w == marker)
        .unwrap()
        + marker.len();
    assert_eq!(parse_ply(&binary[..body_at + 30]), eof("vertex", 1));
    assert_eq!(parse_ply(&binary[..binary.len() - 2]), eof("face", 0));
    assert_eq!(parse_ply(&binary[..binary.len() - 16]), eof("edge", 1));

    let ascii = &CUBE[..CUBE.len() - 4];
    assert_eq!(parse_ply(ascii.as_bytes()), eof("face", 5));

    let data_error = |source: String| match parse_ply(source.as_bytes()) {
        Err(PlyError::MalformedData(reason)) => reason,
        other => panic!("expected a data error, got {other:?}"),
    };
    let vertices = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n\
                    property float z\nelement face 1\nproperty list uchar int vertex_indices\n\
                    end_header\n0 0 0\n1 0 0\n0 1 0\n";
    assert!(data_error(vertices.replace("1 0 0", "1 zero 0")).contains("`zero` is not a number"));
    assert!(data_error(format!("{vertices}3 0 1 3\n")).contains("references vertex 3"));
    assert!(data_error(format!("{vertices}3 0 1 -1\n")).contains("invalid vertex index -1"));
    assert!(data_error(format!("{vertices}3 0 1 1.5\n")).contains("invalid vertex index 1.5"));
    assert!(data_error(format!("{vertices}-3 0 1 2\n")).contains("invalid list length -3"));
    assert!(data_error(format!("{vertices}nan 0 1 2\n")).contains("invalid list length"));

    // Points and lines in a face list are ignored rather than rejected.
    let line = parse_ply(format!("{vertices}2 0 1\n").as_bytes()).unwrap();
    assert!(line.indices.is_empty());
}

#[test]
fn hostile_counts_fail_fast_without_large_allocations() {
    let huge = u64::MAX;
    let header = |format: &str, body: &str| {
        format!("ply\nformat {format} 1.0\nelement vertex {huge}\n{body}end_header\n")
    };
    let xyz = "property float x\nproperty float y\nproperty float z\n";

    for format in ["ascii", "binary_little_endian", "binary_big_endian"] {
        let mut file = header(format, xyz).into_bytes();
        file.extend_from_slice(b"1 2 3 4 5 6 7 8 9 10 11 12 ");
        assert!(
            matches!(
                parse_ply(&file),
                Err(PlyError::UnexpectedEof { ref element, .. }) if element == "vertex"
            ),
            "{format}"
        );
    }

    // An element without properties occupies no bytes, whatever its count says.
    let empty_rows = format!(
        "ply\nformat ascii 1.0\nelement marker {huge}\nelement vertex 1\n{xyz}end_header\n1 2 3\n"
    );
    assert_eq!(
        parse_ply(empty_rows.as_bytes()).unwrap().positions,
        [Vec3::new(1.0, 2.0, 3.0)]
    );

    // A list that claims four billion items in a few bytes of file.
    let mut list = b"ply\nformat binary_little_endian 1.0\nelement vertex 0\nproperty float x\n\
                     property float y\nproperty float z\nelement face 1\n\
                     property list uint uint vertex_indices\nend_header\n"
        .to_vec();
    list.extend_from_slice(&u32::MAX.to_le_bytes());
    list.extend_from_slice(&[0; 8]);
    assert!(matches!(
        parse_ply(&list),
        Err(PlyError::UnexpectedEof { .. })
    ));

    let endless = format!("ply\n{}", "comment padding\n".repeat(70_000));
    assert!(matches!(
        parse_ply(endless.as_bytes()),
        Err(PlyError::MalformedHeader(reason)) if reason.contains("1 MiB")
    ));
}

#[test]
fn truncations_and_bit_flips_never_panic() {
    let files = [
        mixed_binary(false),
        mixed_binary(true),
        CUBE.as_bytes().to_vec(),
    ];
    #[expect(
        clippy::let_underscore_must_use,
        reason = "fuzz test checks parse_ply never panics on truncated or corrupted input"
    )]
    for file in &files {
        for end in 0..file.len() {
            let _ = parse_ply(&file[..end]);
        }
        let mut mutated = file.clone();
        for at in 0..mutated.len() {
            for flip in [0x01, 0x80, 0xFF] {
                mutated[at] ^= flip;
                let _ = parse_ply(&mutated);
                mutated[at] ^= flip;
            }
        }
    }
}

#[test]
fn missing_files_surface_as_io_errors() {
    let missing = load_ply_from_path("this/directory/does/not/exist/scan.ply");
    assert!(
        matches!(missing, Err(PlyError::Io(reason)) if reason.contains("scan.ply")),
        "the path is part of the message"
    );
    let eof = PlyError::UnexpectedEof {
        element: "vertex".to_owned(),
        row: 4,
    };
    assert_eq!(
        eof.to_string(),
        "PLY data ends inside element `vertex` at row 4"
    );
}
