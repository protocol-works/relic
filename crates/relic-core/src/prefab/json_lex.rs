//! Strict zero-dependency RFC-8259 JSON value DOM, lexer, and deterministic formatting helpers.

use std::fmt::Write as _;

use super::PrefabError;

const MAX_JSON_DEPTH: usize = 64;

#[inline]
pub(super) fn clean_f32(v: f32) -> f32 {
    if !v.is_finite() || v == 0.0 { 0.0 } else { v }
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write on String is infallible"
)]
pub(super) fn push_quoted(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write on String is infallible"
)]
pub(super) fn push_f32(out: &mut String, v: f32) {
    let _ = write!(out, "{}", clean_f32(v));
}

pub(super) fn push_f32_array(out: &mut String, vals: &[f32]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        push_f32(out, v);
    }
    out.push(']');
}

#[derive(Clone, Debug)]
pub(super) enum JsonVal {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonVal>),
    Object(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub(super) fn get(&self, key: &str) -> Option<&JsonVal> {
        let Self::Object(entries) = self else {
            return None;
        };
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub(super) fn as_object(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            Self::Object(entries) => Some(entries),
            _ => None,
        }
    }

    pub(super) fn as_array(&self) -> Option<&[JsonVal]> {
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

    pub(super) fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Number(n) => {
                let v = *n as f32;
                v.is_finite().then_some(v)
            }
            _ => None,
        }
    }

    pub(super) fn as_u32(&self) -> Option<u32> {
        let Self::Number(n) = self else {
            return None;
        };
        let v = *n;
        if v < 0.0 || v > f64::from(u32::MAX) || v.fract().abs() > 0.0 {
            return None;
        }
        Some(v as u32)
    }

    pub(super) fn as_usize(&self) -> Option<usize> {
        let Self::Number(n) = self else {
            return None;
        };
        let v = *n;
        if v < 0.0 || v > (u32::MAX as f64) || v.fract().abs() > 0.0 {
            return None;
        }
        Some(v as usize)
    }
}

pub(super) struct StrictJsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> StrictJsonParser<'a> {
    pub(super) fn new(src: &'a str) -> Self {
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

    fn err<T>(&self, reason: impl Into<String>) -> Result<T, PrefabError> {
        Err(PrefabError::MalformedJson {
            offset: self.pos,
            reason: reason.into(),
        })
    }

    pub(super) fn parse_root(&mut self) -> Result<JsonVal, PrefabError> {
        self.skip_ws();
        let root = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return self.err("trailing characters after JSON root value");
        }
        Ok(root)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal, PrefabError> {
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
            b'"' => self.parse_string().map(JsonVal::Str),
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    self.err("invalid literal (expected 'true')")
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    self.err("invalid literal (expected 'false')")
                }
            }
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(JsonVal::Null)
                } else {
                    self.err("invalid literal (expected 'null')")
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => self.err(format!("unexpected byte 0x{b:02x}")),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonVal, PrefabError> {
        self.pos += 1;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonVal::Object(entries));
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
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Object(entries));
                }
                _ => return self.err("expected ',' or '}' in object"),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonVal, PrefabError> {
        self.pos += 1;
        self.skip_ws();
        let mut items = Vec::new();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonVal::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Array(items));
                }
                _ => return self.err("expected ',' or ']' in array"),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, PrefabError> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return self.err("truncated \\uXXXX escape");
        };
        let mut val = 0_u16;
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

    fn parse_string(&mut self) -> Result<String, PrefabError> {
        self.pos += 1;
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
                        let cp = if (0xD800..=0xDBFF).contains(&u1) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return self.err("unpaired UTF-16 high surrogate");
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return self.err("invalid UTF-16 low surrogate");
                            }
                            0x1_0000 + ((u32::from(u1 - 0xD800)) << 10) + u32::from(u2 - 0xDC00)
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return self.err("unpaired UTF-16 low surrogate");
                        } else {
                            u32::from(u1)
                        };
                        let Some(ch) = char::from_u32(cp) else {
                            return self.err("invalid Unicode scalar value");
                        };
                        out.push(ch);
                    }
                    _ => return self.err("unknown string escape sequence"),
                }
                chunk_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        self.err("unterminated JSON string")
    }

    fn parse_number(&mut self) -> Result<JsonVal, PrefabError> {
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
            .map_err(|_| PrefabError::MalformedJson {
                offset: start,
                reason: format!("invalid number '{slice}'"),
            })?;
        if !val.is_finite() {
            return self.err("JSON number overflowed finite f64");
        }
        Ok(JsonVal::Number(val))
    }
}
