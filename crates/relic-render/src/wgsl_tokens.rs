//! Splits WGSL into tokens, for the code that rewrites or checks a project's own shaders.

use std::ops::Range;

/// One identifier, number, `->` or punctuation character.
#[derive(Clone, Debug)]
pub(crate) struct Token<'a> {
    /// Where it is, in bytes.
    pub(crate) span: Range<usize>,
    pub(crate) text: &'a str,
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_ws_and_comments(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    while pos < len {
        if bytes[pos].is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if pos + 1 < len && bytes[pos] == b'/' && bytes[pos + 1] == b'/' {
            pos += 2;
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        if pos + 1 < len && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
            pos += 2;
            let mut depth = 1_u32;
            while pos < len && depth > 0 {
                if pos + 1 < len && bytes[pos] == b'/' && bytes[pos + 1] == b'*' {
                    depth += 1;
                    pos += 2;
                } else if pos + 1 < len && bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                    depth -= 1;
                    pos += 2;
                } else {
                    pos += 1;
                }
            }
            continue;
        }
        break;
    }
    pos
}

/// The first token of `src` at or after byte `from`, past white space and comments.
pub(crate) fn next_token(src: &str, from: usize) -> Option<Token<'_>> {
    let bytes = src.as_bytes();
    let start = skip_ws_and_comments(bytes, from);
    if start >= bytes.len() {
        return None;
    }
    if start + 1 < bytes.len() && bytes[start] == b'-' && bytes[start + 1] == b'>' {
        let span = start..start + 2;
        return Some(Token {
            text: &src[span.clone()],
            span,
        });
    }
    if is_ident_continue(bytes[start]) {
        let mut end = start + 1;
        while end < bytes.len() && is_ident_continue(bytes[end]) {
            end += 1;
        }
        return Some(Token {
            span: start..end,
            text: &src[start..end],
        });
    }
    // Advance one UTF-8 character safely for punctuation or non-ASCII characters.
    let ch_len = src[start..].chars().next().map_or(1, char::len_utf8);
    let end = start + ch_len;
    Some(Token {
        span: start..end,
        text: &src[start..end],
    })
}

/// Every token of `src` from its start.
pub(crate) fn tokens(src: &str) -> impl Iterator<Item = Token<'_>> {
    let mut pos = 0;
    std::iter::from_fn(move || {
        let token = next_token(src, pos)?;
        pos = token.span.end;
        Some(token)
    })
}
