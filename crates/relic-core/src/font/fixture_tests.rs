//! A TrueType font assembled byte-by-byte in memory, so font and text tests need no font file.
//!
//! [`fixture_font`] is a 1000-unit-per-em face with a handful of geometric glyphs whose areas
//! and metrics are known exactly:
//!
//! | glyph | char | shape | advance |
//! |------:|:----:|-------|--------:|
//! | 0 | — | `.notdef`: 500 × 700 box with a 300 × 500 window | 600 |
//! | 1 | `' '` | blank | 250 |
//! | 2 | `'I'` | 200 × 700 bar at `x = 100..300` | 400 |
//! | 3 | `'O'` | quadratic ring, outer "radius" 350, inner 150, centered on (350, 350) | 700 |
//! | 4 | `':'` | composite: two copies of the dot, the upper one at half scale | 300 |
//! | 5 | `'.'` | 100 × 100 dot at `x = 100..200` | 300 |
//! | 6 | `'A'` | triangle, apex up | 500 |
//! | 7 | `'V'` | triangle, apex down | 500 |

/// One outline point in font units.
pub(crate) type Point = (i16, i16, bool);

/// A reference to another glyph inside a composite.
#[derive(Clone, Debug)]
pub(crate) struct Component {
    pub glyph: u16,
    pub dx: i16,
    pub dy: i16,
    /// Uniform scale, or `None` for an unscaled reference.
    pub scale: Option<f32>,
    /// Mirror the component left-to-right (an `x` scale of `-1`); overrides `scale`.
    pub mirror: bool,
}

#[derive(Clone, Debug)]
pub(crate) enum TestGlyph {
    Empty,
    Simple(Vec<Vec<Point>>),
    Composite(Vec<Component>),
}

/// Which `cmap` subtable layout to emit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CmapKind {
    /// Format 4 with one delta-mapped segment per character.
    Deltas,
    /// Format 4 with segments resolved through the glyph id array.
    RangeOffsets,
    /// Format 12 (32-bit code points).
    Groups,
    /// Format 0 on the legacy Macintosh platform: one glyph byte per Mac Roman code.
    MacRoman,
}

/// Declarative description of a test font; [`Self::build`] serializes it.
#[derive(Clone, Debug)]
pub(crate) struct FontBuilder {
    pub units_per_em: u16,
    pub ascent: i16,
    pub descent: i16,
    pub line_gap: i16,
    pub glyphs: Vec<(TestGlyph, u16)>,
    pub chars: Vec<(char, u16)>,
    pub kerning: Vec<(u16, u16, i16)>,
    pub cmap: CmapKind,
    pub long_loca: bool,
    /// Pack coordinates with short vectors and repeated flags, as real fonts do.
    pub compact: bool,
    /// Number of full `hmtx` records (`None` = one per glyph).
    pub metric_count: Option<u16>,
}

fn be16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn be16i(out: &mut Vec<u8>, value: i16) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn be32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

impl FontBuilder {
    fn simple_glyph(&self, contours: &[Vec<Point>]) -> Vec<u8> {
        let mut out = Vec::new();
        be16i(&mut out, contours.len() as i16);
        out.extend_from_slice(&[0; 8]); // bounding box (unused by the parser)
        let mut end = 0_u16;
        for contour in contours {
            end += contour.len() as u16;
            be16(&mut out, end - 1);
        }
        be16(&mut out, 0); // no hinting instructions

        let points: Vec<Point> = contours.iter().flatten().copied().collect();
        let mut flags: Vec<u8> = Vec::new();
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        let (mut px, mut py) = (0_i16, 0_i16);
        for &(x, y, on_curve) in &points {
            let mut flag = u8::from(on_curve);
            for (delta, bytes, short, same) in [
                (x - px, &mut xs, 0x02_u8, 0x10_u8),
                (y - py, &mut ys, 0x04_u8, 0x20_u8),
            ] {
                if self.compact && delta == 0 {
                    flag |= same;
                } else if self.compact && delta.abs() < 256 {
                    flag |= short | if delta > 0 { same } else { 0 };
                    bytes.push(delta.unsigned_abs() as u8);
                } else {
                    bytes.extend_from_slice(&delta.to_be_bytes());
                }
            }
            (px, py) = (x, y);
            flags.push(flag);
        }
        if self.compact {
            let mut i = 0;
            while i < flags.len() {
                let run = flags[i..]
                    .iter()
                    .take_while(|&&f| f == flags[i])
                    .count()
                    .min(256);
                if run > 1 {
                    out.extend_from_slice(&[flags[i] | 0x08, (run - 1) as u8]);
                } else {
                    out.push(flags[i]);
                }
                i += run;
            }
        } else {
            out.extend_from_slice(&flags);
        }
        out.extend_from_slice(&xs);
        out.extend_from_slice(&ys);
        out
    }

    fn composite_glyph(components: &[Component]) -> Vec<u8> {
        let mut out = Vec::new();
        be16i(&mut out, -1);
        out.extend_from_slice(&[0; 8]);
        for (i, component) in components.iter().enumerate() {
            let words = i8::try_from(component.dx).is_err() || i8::try_from(component.dy).is_err();
            let mut flags = 0x0002_u16; // arguments are x/y offsets
            flags |= u16::from(words);
            flags |= match (component.mirror, component.scale) {
                (true, _) => 0x0040,
                (false, Some(_)) => 0x0008,
                (false, None) => 0,
            };
            flags |= if i + 1 < components.len() { 0x0020 } else { 0 };
            be16(&mut out, flags);
            be16(&mut out, component.glyph);
            if words {
                be16i(&mut out, component.dx);
                be16i(&mut out, component.dy);
            } else {
                out.extend_from_slice(&[component.dx as i8 as u8, component.dy as i8 as u8]);
            }
            if component.mirror {
                be16i(&mut out, -16384);
                be16i(&mut out, 16384);
            } else if let Some(scale) = component.scale {
                be16i(&mut out, (scale * 16384.0).round() as i16);
            }
        }
        out
    }

    fn cmap_table(&self) -> Vec<u8> {
        let mut chars = self.chars.clone();
        chars.sort_by_key(|&(ch, _)| ch);
        let mut sub = Vec::new();
        let (platform, encoding) = match self.cmap {
            CmapKind::MacRoman => {
                be16(&mut sub, 0);
                be16(&mut sub, 262);
                be16(&mut sub, 0);
                let mut glyph_ids = [0_u8; 256];
                for &(ch, glyph) in &chars {
                    if let Ok(code) = u8::try_from(u32::from(ch)) {
                        glyph_ids[usize::from(code)] = glyph as u8;
                    }
                }
                sub.extend_from_slice(&glyph_ids);
                (1, 0)
            }
            CmapKind::Groups => {
                be16(&mut sub, 12);
                be16(&mut sub, 0);
                be32(&mut sub, 16 + chars.len() as u32 * 12);
                be32(&mut sub, 0);
                be32(&mut sub, chars.len() as u32);
                for &(ch, glyph) in &chars {
                    be32(&mut sub, u32::from(ch));
                    be32(&mut sub, u32::from(ch));
                    be32(&mut sub, u32::from(glyph));
                }
                (3, 10)
            }
            CmapKind::Deltas | CmapKind::RangeOffsets => {
                let bmp: Vec<(u16, u16)> = chars
                    .iter()
                    .filter_map(|&(ch, glyph)| Some((u16::try_from(u32::from(ch)).ok()?, glyph)))
                    .collect();
                let segments = bmp.len() + 1;
                be16(&mut sub, 4);
                be16(&mut sub, (16 + segments * 8 + bmp.len() * 2) as u16);
                be16(&mut sub, 0);
                be16(&mut sub, (segments * 2) as u16);
                sub.extend_from_slice(&[0; 6]); // binary-search hints (unused)
                for &(code, _) in &bmp {
                    be16(&mut sub, code);
                }
                be16(&mut sub, 0xFFFF);
                be16(&mut sub, 0);
                for &(code, _) in &bmp {
                    be16(&mut sub, code);
                }
                be16(&mut sub, 0xFFFF);
                let by_offset = self.cmap == CmapKind::RangeOffsets;
                for &(code, glyph) in &bmp {
                    be16(
                        &mut sub,
                        if by_offset {
                            0
                        } else {
                            glyph.wrapping_sub(code)
                        },
                    );
                }
                be16(&mut sub, 1);
                for _ in &bmp {
                    // Bytes from this slot to the character's entry in the glyph id array: the
                    // rest of this array and the entries before it cancel out to a constant.
                    be16(&mut sub, if by_offset { (segments * 2) as u16 } else { 0 });
                }
                be16(&mut sub, 0);
                for &(_, glyph) in &bmp {
                    be16(&mut sub, glyph);
                }
                (3, 1)
            }
        };
        let mut out = Vec::new();
        be16(&mut out, 0);
        be16(&mut out, 1);
        be16(&mut out, platform);
        be16(&mut out, encoding);
        be32(&mut out, 12);
        out.extend_from_slice(&sub);
        out
    }

    fn tables(&self) -> Vec<([u8; 4], Vec<u8>)> {
        let mut head = vec![0_u8; 54];
        head[..4].copy_from_slice(&[0, 1, 0, 0]);
        head[12..16].copy_from_slice(&0x5F0F_3CF5_u32.to_be_bytes());
        head[18..20].copy_from_slice(&self.units_per_em.to_be_bytes());
        head[50..52].copy_from_slice(&i16::from(self.long_loca).to_be_bytes());

        let metric_count = self.metric_count.unwrap_or(self.glyphs.len() as u16);
        let mut hhea = vec![0_u8; 36];
        hhea[..4].copy_from_slice(&[0, 1, 0, 0]);
        hhea[4..6].copy_from_slice(&self.ascent.to_be_bytes());
        hhea[6..8].copy_from_slice(&self.descent.to_be_bytes());
        hhea[8..10].copy_from_slice(&self.line_gap.to_be_bytes());
        hhea[34..36].copy_from_slice(&metric_count.to_be_bytes());

        let mut maxp = vec![0, 1, 0, 0];
        be16(&mut maxp, self.glyphs.len() as u16);

        let mut hmtx = Vec::new();
        for (i, &(_, advance)) in self.glyphs.iter().enumerate() {
            if i < usize::from(metric_count) {
                be16(&mut hmtx, advance);
            }
            be16(&mut hmtx, 0); // left side bearing
        }

        let (mut glyf, mut loca) = (Vec::new(), Vec::new());
        let push_offset = |loca: &mut Vec<u8>, at: usize| {
            if self.long_loca {
                be32(loca, at as u32);
            } else {
                be16(loca, (at / 2) as u16);
            }
        };
        for (glyph, _) in &self.glyphs {
            push_offset(&mut loca, glyf.len());
            glyf.extend(match glyph {
                TestGlyph::Empty => Vec::new(),
                TestGlyph::Simple(contours) => self.simple_glyph(contours),
                TestGlyph::Composite(components) => Self::composite_glyph(components),
            });
            if glyf.len() % 2 == 1 {
                glyf.push(0);
            }
        }
        push_offset(&mut loca, glyf.len());

        let mut tables = vec![
            (*b"cmap", self.cmap_table()),
            (*b"glyf", glyf),
            (*b"head", head),
            (*b"hhea", hhea),
            (*b"hmtx", hmtx),
            (*b"loca", loca),
            (*b"maxp", maxp),
        ];
        if !self.kerning.is_empty() {
            let mut kern = Vec::new();
            be16(&mut kern, 0);
            be16(&mut kern, 1);
            be16(&mut kern, 0);
            be16(&mut kern, (14 + self.kerning.len() * 6) as u16);
            be16(&mut kern, 0x0001); // horizontal, format 0
            be16(&mut kern, self.kerning.len() as u16);
            kern.extend_from_slice(&[0; 6]);
            for &(left, right, value) in &self.kerning {
                be16(&mut kern, left);
                be16(&mut kern, right);
                be16i(&mut kern, value);
            }
            tables.push((*b"kern", kern));
        }
        tables
    }

    /// Serializes the font with its table directory at byte `base` of the returned buffer
    /// (bytes before `base` are zero, for the caller to fill with a collection header).
    fn build_at(&self, base: usize) -> Vec<u8> {
        let tables = self.tables();
        let mut out = vec![0_u8; base];
        out.extend_from_slice(&[0, 1, 0, 0]);
        be16(&mut out, tables.len() as u16);
        out.extend_from_slice(&[0; 6]);
        let mut at = base + 12 + tables.len() * 16;
        for (tag, data) in &tables {
            out.extend_from_slice(tag);
            be32(&mut out, 0);
            be32(&mut out, at as u32);
            be32(&mut out, data.len() as u32);
            at += data.len().next_multiple_of(4);
        }
        for (_, data) in &tables {
            out.extend_from_slice(data);
            out.resize(out.len().next_multiple_of(4), 0);
        }
        out
    }

    /// The font as a standalone `.ttf` byte stream.
    pub(crate) fn build(&self) -> Vec<u8> {
        self.build_at(0)
    }

    /// The font wrapped as the only face of a `.ttc` collection.
    pub(crate) fn build_collection(&self) -> Vec<u8> {
        let mut out = self.build_at(16);
        out[..4].copy_from_slice(b"ttcf");
        out[4..8].copy_from_slice(&[0, 1, 0, 0]);
        out[8..12].copy_from_slice(&1_u32.to_be_bytes());
        out[12..16].copy_from_slice(&16_u32.to_be_bytes());
        out
    }
}

/// Renames table `from` to `to` in a serialized font's directory.
pub(crate) fn retag(font: &mut [u8], from: &[u8; 4], to: &[u8; 4]) {
    let tables = usize::from(u16::from_be_bytes([font[4], font[5]]));
    for i in 0..tables {
        let record = 12 + i * 16;
        if &font[record..record + 4] == from {
            font[record..record + 4].copy_from_slice(to);
        }
    }
}

/// A rectangle wound clockwise (the TrueType convention for filled outlines).
pub(crate) fn rect(x0: i16, y0: i16, x1: i16, y1: i16) -> Vec<Point> {
    vec![
        (x0, y0, true),
        (x0, y1, true),
        (x1, y1, true),
        (x1, y0, true),
    ]
}

/// The fixture described in the module docs.
pub(crate) fn fixture_builder() -> FontBuilder {
    let mut window = rect(100, 100, 400, 600);
    window.reverse();
    let ring_outer = vec![
        (350, 700, true),
        (700, 700, false),
        (700, 350, true),
        (700, 0, false),
        (350, 0, true),
        (0, 0, false),
        (0, 350, true),
        (0, 700, false),
    ];
    // Counter-clockwise and entirely off-curve: every on-curve point is implied.
    let ring_inner = vec![
        (200, 200, false),
        (500, 200, false),
        (500, 500, false),
        (200, 500, false),
    ];
    FontBuilder {
        units_per_em: 1000,
        ascent: 800,
        descent: -200,
        line_gap: 100,
        glyphs: vec![
            (TestGlyph::Simple(vec![rect(0, 0, 500, 700), window]), 600),
            (TestGlyph::Empty, 250),
            (TestGlyph::Simple(vec![rect(100, 0, 300, 700)]), 400),
            (TestGlyph::Simple(vec![ring_outer, ring_inner]), 700),
            (
                TestGlyph::Composite(vec![
                    Component {
                        glyph: 5,
                        dx: 0,
                        dy: 0,
                        scale: None,
                        mirror: false,
                    },
                    Component {
                        glyph: 5,
                        dx: 0,
                        dy: 400,
                        scale: Some(0.5),
                        mirror: false,
                    },
                ]),
                300,
            ),
            (TestGlyph::Simple(vec![rect(100, 0, 200, 100)]), 300),
            (
                TestGlyph::Simple(vec![vec![(0, 0, true), (250, 700, true), (500, 0, true)]]),
                500,
            ),
            (
                TestGlyph::Simple(vec![vec![(0, 700, true), (500, 700, true), (250, 0, true)]]),
                500,
            ),
        ],
        chars: vec![
            (' ', 1),
            ('I', 2),
            ('O', 3),
            (':', 4),
            ('.', 5),
            ('A', 6),
            ('V', 7),
        ],
        kerning: vec![(6, 7, -80)],
        cmap: CmapKind::Deltas,
        long_loca: false,
        compact: true,
        metric_count: None,
    }
}

/// [`fixture_builder`] parsed into a [`crate::Font`].
pub(crate) fn fixture_font() -> crate::Font {
    crate::Font::from_bytes(fixture_builder().build()).expect("fixture font parses")
}
