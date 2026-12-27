//! Zero-dependency RFC-4648 base64 codec and RFC-8259 JSON parser/formatter.

use std::fmt::Write as _;

use super::{AssetError, MAX_JSON_DEPTH, sanitize_f32};

const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(super) fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        let b2 = bytes[i + 2];
        out.push(BASE64_ALPHABET[(b0 >> 2) as usize] as char);
        out.push(BASE64_ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        out.push(BASE64_ALPHABET[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        out.push(BASE64_ALPHABET[(b2 & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let b0 = bytes[i];
        out.push(BASE64_ALPHABET[(b0 >> 2) as usize] as char);
        out.push(BASE64_ALPHABET[((b0 & 0x03) << 4) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        out.push(BASE64_ALPHABET[(b0 >> 2) as usize] as char);
        out.push(BASE64_ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        out.push(BASE64_ALPHABET[((b1 & 0x0f) << 2) as usize] as char);
        out.push('=');
    }
    out
}

pub(super) fn decode_base64(input: &str) -> Result<Vec<u8>, AssetError> {
    let mut sextets: Vec<u8> = Vec::with_capacity(input.len());
    let mut seen_pad = 0usize;

    for b in input.bytes() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            continue;
        }
        if b == b'=' {
            seen_pad += 1;
            if seen_pad > 2 {
                return Err(AssetError::Base64(String::from("excess '=' padding")));
            }
            continue;
        }
        if seen_pad > 0 {
            return Err(AssetError::Base64(String::from(
                "non-padding character after '='",
            )));
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => {
                return Err(AssetError::Base64(format!("invalid base64 byte 0x{b:02x}")));
            }
        };
        sextets.push(val);
    }

    if sextets.len() % 4 == 1 {
        return Err(AssetError::Base64(String::from(
            "invalid base64 length (mod 4 == 1)",
        )));
    }
    if seen_pad > 0 && !(sextets.len() + seen_pad).is_multiple_of(4) {
        return Err(AssetError::Base64(String::from(
            "misaligned base64 '=' padding",
        )));
    }

    let mut out = Vec::with_capacity((sextets.len() * 3) / 4);
    let mut i = 0usize;
    while i + 4 <= sextets.len() {
        let a = sextets[i];
        let b = sextets[i + 1];
        let c = sextets[i + 2];
        let d = sextets[i + 3];
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        out.push((c << 6) | d);
        i += 4;
    }
    let rem = sextets.len() - i;
    if rem == 2 {
        let a = sextets[i];
        let b = sextets[i + 1];
        out.push((a << 2) | (b >> 4));
    } else if rem == 3 {
        let a = sextets[i];
        let b = sextets[i + 1];
        let c = sextets[i + 2];
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
    }
    Ok(out)
}

pub(super) fn decode_data_uri(uri: &str) -> Result<(Option<String>, Vec<u8>), AssetError> {
    let Some(rest) = uri.get(5..) else {
        return Err(AssetError::Base64(String::from("truncated data: URI")));
    };
    if !uri[..5].eq_ignore_ascii_case("data:") {
        return Err(AssetError::Base64(String::from("URI lacks data: prefix")));
    }
    let Some(comma) = rest.find(',') else {
        return Err(AssetError::Base64(String::from(
            "data: URI missing ',' separator",
        )));
    };
    let header = &rest[..comma];
    let payload = &rest[comma + 1..];

    let mut is_base64 = false;
    let mut mime: Option<String> = None;
    for (idx, part) in header.split(';').enumerate() {
        let trimmed = part.trim();
        if idx == 0 && !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("base64") {
            mime = Some(trimmed.to_ascii_lowercase());
        } else if trimmed.eq_ignore_ascii_case("base64") {
            is_base64 = true;
        }
    }
    if !is_base64 {
        return Err(AssetError::Base64(String::from(
            "data: URI must specify ;base64 encoding",
        )));
    }
    let bytes = decode_base64(payload)?;
    Ok((mime, bytes))
}

#[derive(Clone, Debug)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub(super) fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(entries) => Some(entries),
            _ => None,
        }
    }

    pub(crate) fn get(&self, key: &str) -> Option<&JsonValue> {
        let entries = self.as_object()?;
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub(super) fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub(super) fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub(crate) fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|n| n as f32).filter(|n| n.is_finite())
    }

    pub(super) fn as_usize(&self) -> Option<usize> {
        let n = self.as_f64()?;
        if n < 0.0 || n > (usize::MAX as f64) || (n.fract()).abs() > 0.0 {
            return None;
        }
        Some(n as usize)
    }

    pub(super) fn as_u32(&self) -> Option<u32> {
        let n = self.as_f64()?;
        if n < 0.0 || n > f64::from(u32::MAX) || (n.fract()).abs() > 0.0 {
            return None;
        }
        Some(n as u32)
    }
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        let src = src.strip_prefix('\u{feff}').unwrap_or(src);
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn err<T>(&self, msg: impl Into<String>) -> Result<T, AssetError> {
        Err(AssetError::MalformedJson(format!(
            "offset {}: {}",
            self.pos,
            msg.into()
        )))
    }

    fn parse_document(&mut self) -> Result<JsonValue, AssetError> {
        self.skip_ws();
        let root = self.parse_value(0)?;
        self.skip_ws();
        // Binary GLB JSON chunks allow trailing NUL padding in some exporters alongside 0x20.
        while self.bytes.get(self.pos) == Some(&0) {
            self.pos += 1;
            self.skip_ws();
        }
        if self.pos != self.bytes.len() {
            return self.err("trailing characters after JSON root value");
        }
        Ok(root)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, AssetError> {
        if depth > MAX_JSON_DEPTH {
            return self.err("JSON nesting depth limit exceeded");
        }
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return self.err("unexpected end of JSON input");
        };
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Ok(JsonValue::Bool(true))
                } else {
                    self.err("invalid literal (expected 'true')")
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Ok(JsonValue::Bool(false))
                } else {
                    self.err("invalid literal (expected 'false')")
                }
            }
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(JsonValue::Null)
                } else {
                    self.err("invalid literal (expected 'null')")
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => self.err(format!("unexpected byte 0x{b:02x}")),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, AssetError> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b'"') {
                return self.err("expected '\"' object key");
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return self.err("expected ':' after object key");
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                }
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return self.err("expected ',' or '}' in object"),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, AssetError> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                }
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return self.err("expected ',' or ']' in array"),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, AssetError> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return self.err("truncated \\uXXXX escape");
        };
        let mut val = 0u16;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return self.err("invalid hex digit in \\uXXXX escape"),
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, AssetError> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'"' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return self.err("unescaped control character in JSON string");
            }
            if b == b'\\' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return self.err("unterminated escape sequence");
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        let codepoint = if (0xD800..=0xDBFF).contains(&u1) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return self.err("unpaired UTF-16 high surrogate in JSON string");
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return self.err("invalid UTF-16 low surrogate in JSON string");
                            }
                            0x1_0000 + ((u32::from(u1 - 0xD800)) << 10) + u32::from(u2 - 0xDC00)
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return self.err("unpaired UTF-16 low surrogate in JSON string");
                        } else {
                            u32::from(u1)
                        };
                        let Some(ch) = char::from_u32(codepoint) else {
                            return self.err("invalid Unicode scalar value");
                        };
                        out.push(ch);
                    }
                    _ => return self.err("unknown string escape character"),
                }
                chunk_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        self.err("unterminated JSON string")
    }

    fn parse_number(&mut self) -> Result<JsonValue, AssetError> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(&b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return self.err("leading zero in JSON number");
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return self.err("expected digit in JSON number"),
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return self.err("expected fractional digit after '.'");
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return self.err("expected exponent digit in JSON number");
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = &self.src[start..self.pos];
        let val = slice
            .parse::<f64>()
            .map_err(|_| AssetError::MalformedJson(format!("invalid number '{slice}'")))?;
        if !val.is_finite() {
            return self.err("JSON number overflowed finite f64");
        }
        Ok(JsonValue::Number(val))
    }
}

pub(super) fn parse_json(src: &str) -> Result<JsonValue, AssetError> {
    JsonParser::new(src).parse_document()
}

pub(crate) fn json_f32_array<const N: usize>(
    val: &JsonValue,
    label: &str,
) -> Result<[f32; N], AssetError> {
    let arr = val.as_array().ok_or_else(|| {
        AssetError::MalformedJson(format!("{label} must be a JSON array of {N} numbers"))
    })?;
    if arr.len() != N {
        return Err(AssetError::MalformedJson(format!(
            "{label} expected {N} numbers, found {}",
            arr.len()
        )));
    }
    let mut out = [0.0_f32; N];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item.as_f32().ok_or_else(|| {
            AssetError::MalformedJson(format!("{label}[{i}] is not a finite number"))
        })?;
    }
    Ok(out)
}

pub(super) fn parse_json_f32_vec(val: &JsonValue, label: &str) -> Result<Vec<f32>, AssetError> {
    let arr = val
        .as_array()
        .ok_or_else(|| AssetError::MalformedJson(format!("{label} must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(item.as_f32().ok_or_else(|| {
            AssetError::MalformedJson(format!("{label}[{i}] must be a finite number"))
        })?);
    }
    Ok(out)
}

pub(super) fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "fmt::Write on String is infallible"
                )]
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[inline]
pub(crate) fn fmt_json_f32(v: f32) -> String {
    let clean = sanitize_f32(v);
    format!("{clean}")
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write on String is infallible"
)]
pub(crate) fn fmt_json_f32_slice(slice: &[f32]) -> String {
    let mut out = String::from("[");
    for (i, &v) in slice.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}", sanitize_f32(v));
    }
    out.push(']');
    out
}
