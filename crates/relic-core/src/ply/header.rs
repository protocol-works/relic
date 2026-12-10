//! PLY header grammar: `ply`, `format`, `comment`, `element`, `property`, `end_header`.

use super::{
    PlyElement, PlyError, PlyFormat, PlyHeader, PlyProperty, PlyPropertyType, PlyScalarType,
};

/// Longest header accepted before `end_header` must have appeared.
const MAX_HEADER_BYTES: usize = 1 << 20;

/// Whether `bytes` open with the PLY magic line. Content sniffing uses this too, so every file
/// the header parser accepts is also recognized as PLY.
pub(crate) fn has_magic(bytes: &[u8]) -> bool {
    Lines { bytes, pos: 0 }.next().map(<[u8]>::trim_ascii) == Some(b"ply".as_slice())
}

/// Parses the header and returns it with the byte offset where the body begins.
pub(crate) fn parse_header(bytes: &[u8]) -> Result<(PlyHeader, usize), PlyError> {
    let mut lines = Lines { bytes, pos: 0 };
    if !has_magic(bytes) {
        return Err(PlyError::InvalidMagic);
    }
    lines.next();

    let mut format = None;
    let mut elements: Vec<PlyElement> = Vec::new();
    let mut comments = Vec::new();
    loop {
        let Some(line) = lines.next() else {
            return Err(malformed("missing `end_header`"));
        };
        if lines.pos > MAX_HEADER_BYTES {
            return Err(malformed("header exceeds 1 MiB"));
        }
        let text = String::from_utf8_lossy(line);
        let text = text.trim();
        let (keyword, rest) = text
            .split_once(|c: char| c.is_ascii_whitespace())
            .map_or((text, ""), |(k, r)| (k, r.trim_start()));
        match keyword {
            "" => {}
            "end_header" => break,
            "comment" | "obj_info" => comments.push(rest.to_owned()),
            "format" => format = Some(parse_format(rest)?),
            "element" => elements.push(parse_element(rest)?),
            "property" => {
                let Some(element) = elements.last_mut() else {
                    return Err(malformed("`property` before any `element`"));
                };
                element.properties.push(parse_property(rest)?);
            }
            other => return Err(malformed(format!("unknown header keyword `{other}`"))),
        }
    }

    let Some(format) = format else {
        return Err(malformed("missing `format` line"));
    };
    Ok((
        PlyHeader {
            format,
            elements,
            comments,
        },
        lines.pos,
    ))
}

fn malformed(message: impl Into<String>) -> PlyError {
    PlyError::MalformedHeader(message.into())
}

fn parse_format(rest: &str) -> Result<PlyFormat, PlyError> {
    let mut words = rest.split_ascii_whitespace();
    let format = match words.next() {
        Some("ascii") => PlyFormat::Ascii,
        Some("binary_little_endian") => PlyFormat::BinaryLittleEndian,
        Some("binary_big_endian") => PlyFormat::BinaryBigEndian,
        other => {
            return Err(PlyError::UnsupportedFormat(
                other.unwrap_or_default().to_owned(),
            ));
        }
    };
    match words.next() {
        Some("1.0") => Ok(format),
        other => Err(PlyError::UnsupportedFormat(format!(
            "version {}",
            other.unwrap_or("missing")
        ))),
    }
}

fn parse_element(rest: &str) -> Result<PlyElement, PlyError> {
    let mut words = rest.split_ascii_whitespace();
    let (Some(name), Some(count)) = (words.next(), words.next()) else {
        return Err(malformed("`element` needs a name and a count"));
    };
    let count = count
        .parse::<usize>()
        .map_err(|_| malformed(format!("element `{name}` has invalid count `{count}`")))?;
    Ok(PlyElement {
        name: name.to_owned(),
        count,
        properties: Vec::new(),
    })
}

fn parse_property(rest: &str) -> Result<PlyProperty, PlyError> {
    let mut words = rest.split_ascii_whitespace().peekable();
    let is_list = words.next_if_eq(&"list").is_some();
    let mut scalar = |what: &str| {
        let word = words.next().unwrap_or_default();
        PlyScalarType::from_name(word)
            .ok_or_else(|| malformed(format!("unknown {what} type `{word}`")))
    };
    let ty = if is_list {
        let count = scalar("list count")?;
        if count.is_float() {
            return Err(malformed("list count type must be an integer"));
        }
        PlyPropertyType::List {
            count,
            item: scalar("list item")?,
        }
    } else {
        PlyPropertyType::Scalar(scalar("property")?)
    };
    let Some(name) = words.next() else {
        return Err(malformed("`property` needs a name"));
    };
    Ok(PlyProperty {
        name: name.to_owned(),
        ty,
    })
}

/// `\n`-terminated lines with an optional trailing `\r`.
struct Lines<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Lines<'a> {
    fn next(&mut self) -> Option<&'a [u8]> {
        let rest = self.bytes.get(self.pos..).filter(|r| !r.is_empty())?;
        let (line, consumed) = match rest.iter().position(|&b| b == b'\n') {
            Some(end) => (&rest[..end], end + 1),
            None => (rest, rest.len()),
        };
        self.pos += consumed;
        Some(line.strip_suffix(b"\r").unwrap_or(line))
    }
}
