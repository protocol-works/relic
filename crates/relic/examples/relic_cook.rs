//! `relic_cook` — Offline `.relicpack` binary asset bundle cooker & inspector CLI.
//!
//! Cooks Wavefront `.obj` / `.mtl` or glTF 2.0 (`.gltf` / `.glb`) assets into a deterministic,
//! endian-safe `.relicpack` binary container with precomputed AABBs, pre-baked 12-bin SAH
//! [`CookedBvh`] hierarchies, textures, PBR materials, scene hierarchy, and optional pre-baked
//! [`MeshletDag`] continuous LOD hierarchies (`--features meshlets`).
//!
//! ```text
//! cargo run -p relic --example relic_cook --release -- model.glb -o model.relicpack
//! cargo run -p relic --example relic_cook --release --features meshlets -- model.obj --meshlets --quantize
//! cargo run -p relic --example relic_cook --release -- --inspect model.relicpack
//! cargo run -p relic --example relic_cook --release -- --demo target/demo_scene.relicpack
//! ```

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use relic::prelude::*;

enum Command {
    Cook {
        input: PathBuf,
        output: PathBuf,
        options: BundleCookOptions,
    },
    Inspect {
        bundle_path: PathBuf,
    },
    Demo {
        output: PathBuf,
        options: BundleCookOptions,
    },
}

fn print_usage() {
    println!(
        "\
relic_cook — Offline .relicpack Binary Asset Cooker & Inspector

USAGE:
  relic_cook <input.{{obj,gltf,glb}}> [-o|--out <out.relicpack>] [OPTIONS]
  relic_cook --inspect <file.relicpack>
  relic_cook --demo <out.relicpack> [OPTIONS]

OPTIONS:
  -o, --out <PATH>       Output .relicpack file path (default: <input>.relicpack)
      --meshlets         Pre-bake continuous-LOD MeshletDag clusters (requires --features meshlets)
      --quantize         Encode vertices in compact 16-byte Quantized16 layout (default: ExactF32)
      --optimize-cache   Reorder triangle indices with Forsyth post-transform vertex-cache opt
      --no-bvh           Skip offline 12-bin SAH CookedBvh pre-baking
      --inspect <PATH>   Verify checksums and print TOC & section details of a .relicpack archive
      --demo <PATH>      Synthesize a multi-mesh textured procedural GLB, cook it, and benchmark load
  -h, --help             Print this help message"
    );
}

fn parse_cli() -> Result<Command, Box<dyn Error>> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut inspect_path: Option<PathBuf> = None;
    let mut demo_path: Option<PathBuf> = None;
    let mut options = BundleCookOptions::new();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "-o" | "--out" => {
                let val = args.next().ok_or("-o/--out requires a path")?;
                output = Some(PathBuf::from(val));
            }
            "--inspect" => {
                let val = args.next().ok_or("--inspect requires a .relicpack path")?;
                inspect_path = Some(PathBuf::from(val));
            }
            "--demo" => {
                let val = args
                    .next()
                    .ok_or("--demo requires an output .relicpack path")?;
                demo_path = Some(PathBuf::from(val));
            }
            "--meshlets" => {
                #[cfg(not(feature = "meshlets"))]
                {
                    return Err(
                        "--meshlets requires building relic_cook with `--features meshlets`".into(),
                    );
                }
                #[cfg(feature = "meshlets")]
                {
                    options = options.with_bake_meshlets(true);
                }
            }
            "--quantize" => {
                options = options.with_mesh_encoding(MeshEncoding::Quantized16);
            }
            "--optimize-cache" => {
                options = options.with_optimize_vertex_cache(true);
            }
            "--no-bvh" => {
                options = options.with_bake_bvh(false);
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown flag '{flag}' (run with --help)").into());
            }
            positional => {
                if input.is_some() {
                    return Err(format!("unexpected second input path '{positional}'").into());
                }
                input = Some(PathBuf::from(positional));
            }
        }
    }

    if let Some(bundle_path) = inspect_path {
        return Ok(Command::Inspect { bundle_path });
    }
    if let Some(out) = demo_path {
        return Ok(Command::Demo {
            output: out,
            options,
        });
    }
    let Some(in_path) = input else {
        print_usage();
        return Err("missing input asset path (or --inspect / --demo)".into());
    };
    let out_path = output.unwrap_or_else(|| in_path.with_extension("relicpack"));
    Ok(Command::Cook {
        input: in_path,
        output: out_path,
        options,
    })
}

fn gltf_load_options() -> GltfLoadOptions {
    #[cfg(feature = "image")]
    {
        GltfLoadOptions::new().with_image_decoder(relic::image::image_decoder())
    }
    #[cfg(not(feature = "image"))]
    {
        GltfLoadOptions::new()
    }
}

fn cook_source_file(
    input: &Path,
    output: &Path,
    options: &BundleCookOptions,
) -> Result<(), Box<dyn Error>> {
    let raw_meta = fs::metadata(input)?;
    let raw_bytes_len = raw_meta.len();
    let ext = input
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let t_parse = Instant::now();
    let (format_label, bundle) = match ext.as_str() {
        "obj" => {
            let obj = load_obj_from_path(input)?;
            let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
            let t_cook = Instant::now();
            let b = AssetBundle::cook_obj(&obj, options);
            let cook_ms = t_cook.elapsed().as_secs_f64() * 1000.0;
            println!(
                "Parsed OBJ ({} submeshes, {} materials) in {parse_ms:.2} ms; cooked in {cook_ms:.2} ms",
                obj.submeshes.len(),
                obj.materials.len()
            );
            ("OBJ", b)
        }
        "glb" => {
            let gltf = load_glb_from_path_with_options(input, gltf_load_options())?;
            let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
            let t_cook = Instant::now();
            let b = AssetBundle::cook_gltf(&gltf, options);
            let cook_ms = t_cook.elapsed().as_secs_f64() * 1000.0;
            println!(
                "Parsed GLB ({} meshes, {} textures, {} nodes) in {parse_ms:.2} ms; cooked in {cook_ms:.2} ms",
                gltf.meshes.len(),
                gltf.textures.len(),
                gltf.nodes.len()
            );
            ("GLB", b)
        }
        "gltf" => {
            let gltf = load_gltf_from_path_with_options(input, gltf_load_options())?;
            let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
            let t_cook = Instant::now();
            let b = AssetBundle::cook_gltf(&gltf, options);
            let cook_ms = t_cook.elapsed().as_secs_f64() * 1000.0;
            println!(
                "Parsed glTF ({} meshes, {} textures, {} nodes) in {parse_ms:.2} ms; cooked in {cook_ms:.2} ms",
                gltf.meshes.len(),
                gltf.textures.len(),
                gltf.nodes.len()
            );
            ("glTF", b)
        }
        other => {
            return Err(format!(
                "unsupported input extension '.{other}' (expected .obj, .gltf, or .glb)"
            )
            .into());
        }
    };
    let total_offline_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

    write_and_report(
        &bundle,
        format_label,
        raw_bytes_len,
        total_offline_ms,
        output,
    )
}

fn write_and_report(
    bundle: &AssetBundle,
    source_label: &str,
    source_bytes: u64,
    offline_ms: f64,
    output: &Path,
) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let t_ser = Instant::now();
    let pack_bytes = bundle.to_bytes()?;
    let ser_ms = t_ser.elapsed().as_secs_f64() * 1000.0;
    fs::write(output, &pack_bytes)?;

    let t_load = Instant::now();
    let verified = AssetBundle::from_bytes(&pack_bytes)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let total_verts: usize = verified
        .meshes()
        .iter()
        .map(|(_, m)| m.vertices.len())
        .sum();
    let total_tris: usize = verified
        .meshes()
        .iter()
        .map(|(_, m)| m.triangle_count())
        .sum();
    let cached_bvhs = verified
        .meshes()
        .iter()
        .filter(|(_, m)| m.has_cached_bvh())
        .count();

    let speedup = if load_ms > 0.0 {
        offline_ms / load_ms
    } else {
        0.0
    };

    println!(
        "Wrote {} ({} bytes, {:.1}% of {} B {source_label}) in {ser_ms:.2} ms",
        output.display(),
        pack_bytes.len(),
        (pack_bytes.len() as f64 / (source_bytes.max(1) as f64)) * 100.0,
        source_bytes
    );
    println!(
        "Summary: {} meshes ({total_verts} verts, {total_tris} tris, {cached_bvhs} pre-warmed BVHs), {} textures, {} materials, {} scenes{}",
        verified.meshes().len(),
        verified.textures().len(),
        verified.materials().len(),
        verified.scenes().len(),
        meshlet_count_suffix(&verified),
    );
    println!(
        "Cold runtime load: {load_ms:.3} ms vs {offline_ms:.2} ms offline parse+cook ({speedup:.1}x faster)"
    );
    Ok(())
}

#[cfg(feature = "meshlets")]
fn meshlet_count_suffix(bundle: &AssetBundle) -> String {
    let dags = bundle.meshlet_dags();
    let clusters: usize = dags.iter().map(|(_, d)| d.clusters.len()).sum();
    format!(", {} MeshletDAGs ({clusters} clusters)", dags.len())
}

#[cfg(not(feature = "meshlets"))]
fn meshlet_count_suffix(_bundle: &AssetBundle) -> String {
    String::new()
}

fn inspect_bundle(path: &Path) -> Result<(), Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let t0 = Instant::now();
    let reader = BundleReader::new(&bytes)?;
    reader.verify_integrity()?;
    let verify_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("Bundle:        {}", path.display());
    println!(
        "Format:        .relicpack v{} (flags={:#010x}, has_meshlets={})",
        reader.version(),
        reader.flags(),
        reader.flags() & BUNDLE_FLAG_HAS_MESHLETS != 0
    );
    println!("Total Size:    {} bytes", reader.total_bytes());
    println!(
        "Checksums:     header_crc32={:#010x}, toc_crc32={:#010x}, payload_fnv1a={:#018x} [VERIFIED in {verify_ms:.3} ms]",
        reader.header_crc32(),
        reader.toc_crc32(),
        reader.payload_fnv1a()
    );
    println!("TOC Entries:   {}", reader.entries().len());
    println!(
        "{:<4} {:<11} {:<24} {:>10} {:>10} {:>10}  DETAILS",
        "IDX", "KIND", "NAME", "OFFSET", "BYTES", "CRC32"
    );
    for (idx, entry) in reader.entries().iter().enumerate() {
        let detail = describe_entry(&reader, idx, entry)?;
        println!(
            "{:<4} {:<11} {:<24} {:>10} {:>10} {:#010x}  {detail}",
            idx, entry.kind, entry.name, entry.offset, entry.byte_len, entry.crc32
        );
    }
    Ok(())
}

fn describe_entry(
    reader: &BundleReader<'_>,
    idx: usize,
    entry: &BundleEntry,
) -> Result<String, BundleError> {
    match entry.kind {
        BundleEntryKind::Mesh => {
            let info = reader.inspect_mesh(idx)?;
            Ok(format!(
                "{:?}, {} verts, {} tris, lm_uv={}",
                info.encoding, info.vertex_count, info.triangle_count, info.has_lightmap_uvs
            ))
        }
        BundleEntryKind::Texture => {
            let info = reader.inspect_texture(idx)?;
            let comp = match info.compressed {
                Some((fmt, lvls)) => format!(", compressed={fmt:?}({lvls} mips)"),
                None => String::new(),
            };
            Ok(format!(
                "{}x{}, rgba_mips={}, srgb={}, aniso={}x{comp}",
                info.width, info.height, info.rgba_mip_levels, info.srgb, info.anisotropy
            ))
        }
        BundleEntryKind::Material => {
            let mat = reader.read_material(idx)?;
            Ok(format!(
                "blend={:?}, metallic={:.2}, roughness={:.2}, double_sided={}",
                mat.blend_mode, mat.metallic, mat.roughness, mat.double_sided
            ))
        }
        BundleEntryKind::Bvh => {
            let bvh = reader.read_bvh(idx)?;
            Ok(format!(
                "{} nodes, {} leaves, {} tris, max_depth={}",
                bvh.nodes().len(),
                bvh.leaf_count(),
                bvh.face_order().len(),
                bvh.max_depth()
            ))
        }
        BundleEntryKind::Scene => {
            let sc = reader.read_scene(idx)?;
            Ok(format!(
                "scene='{}', {} roots, {} nodes",
                sc.name,
                sc.roots.len(),
                sc.nodes.len()
            ))
        }
        BundleEntryKind::MeshletDag => {
            let s = reader.inspect_meshlet_dag(idx)?;
            Ok(format!(
                "{} clusters ({} leaf), {} groups, max_lod={}, {} dag_tris",
                s.cluster_count,
                s.leaf_cluster_count,
                s.group_count,
                s.max_lod_level,
                s.total_dag_triangles
            ))
        }
    }
}

fn run_demo(output: &Path, options: &BundleCookOptions) -> Result<(), Box<dyn Error>> {
    let mut scene = Scene::new();
    let albedo = scene.add_texture(Texture2D::checkerboard(128, 8, 0xd8a657, 0x242936));
    let normals = scene.add_texture(Texture2D::normal_wave(128, 6.0, 0.7));
    let root = scene.add_group("demo_temple", Transform::IDENTITY);
    scene.add_mesh_to(
        root,
        Mesh::new(
            TorusGeometry::new(2.0, 0.55, 64, 96),
            StandardMaterial::gold()
                .with_albedo_map(albedo)
                .with_normal_map(normals),
        )
        .with_name("torus_centerpiece")
        .with_xyz(0.0, 1.8, 0.0),
    );
    scene.add_mesh_to(
        root,
        Mesh::new(
            SphereGeometry::new(1.1, 48),
            PhysicalMaterial::clearcoat_paint(0x3b82f6, 0.25, 0.08),
        )
        .with_name("lacquered_orb")
        .with_xyz(0.0, 1.8, 0.0),
    );
    scene.add_mesh_to(
        root,
        Mesh::new(
            BoxGeometry::new(6.0, 0.4, 6.0),
            StandardMaterial::obsidian(),
        )
        .with_name("plinth")
        .with_xyz(0.0, -0.2, 0.0),
    );

    let glb_bytes = GltfExporter::new().write_glb(&scene);
    let t0 = Instant::now();
    let gltf = parse_glb(&glb_bytes)?;
    let bundle = AssetBundle::cook_gltf(&gltf, options);
    let offline_ms = t0.elapsed().as_secs_f64() * 1000.0;

    write_and_report(
        &bundle,
        "demo GLB",
        glb_bytes.len() as u64,
        offline_ms,
        output,
    )?;
    println!();
    inspect_bundle(output)
}

fn main() -> Result<(), Box<dyn Error>> {
    match parse_cli()? {
        Command::Cook {
            input,
            output,
            options,
        } => cook_source_file(&input, &output, &options),
        Command::Inspect { bundle_path } => inspect_bundle(&bundle_path),
        Command::Demo { output, options } => run_demo(&output, &options),
    }
}
