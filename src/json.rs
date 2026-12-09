//! Bounded, dependency-free JSON parser and deterministic escaping helpers.
//!
//! No I/O, clocks, randomness or external crates. Enforces strict byte, nesting,
//! node-count and string bounds, rejects duplicate object keys and rejects
//! non-integer or negative numbers.

use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;

pub const MAX_JSON_BYTES: usize = 524_288;
pub const MAX_JSON_DEPTH: usize = 32;
pub const MAX_JSON_NODES: usize = 32_768;
pub const MAX_JSON_STRING_BYTES: usize = 4_096;

pub type JsonObject = BTreeMap<String, JsonValue>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    U64(u64),
    String(String),
    Array(Vec<JsonValue>),
    Object(JsonObject),
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    if input.len() > MAX_JSON_BYTES {
        return Err(format!(
            "JSON input exceeds maximum size of {MAX_JSON_BYTES} bytes"
        ));
    }
    let mut parser = Parser {
        input,
        bytes: input.as_bytes(),
        pos: 0,
        nodes: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "unexpected trailing token at byte offset {}",
            parser.pos
        ));
    }
    Ok(value)
}

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    nodes: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn bump_node(&mut self) -> Result<(), String> {
        self.nodes += 1;
        if self.nodes > MAX_JSON_NODES {
            return Err(format!(
                "JSON exceeds maximum node limit ({MAX_JSON_NODES})"
            ));
        }
        Ok(())
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(format!(
                "expected {:?} at byte offset {}",
                String::from_utf8_lossy(expected),
                self.pos
            ))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err(format!(
                "JSON exceeds maximum nesting depth ({MAX_JSON_DEPTH})"
            ));
        }
        self.bump_node()?;
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err("unexpected end of JSON input".into());
        };
        match b {
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'0'..=b'9' => Ok(JsonValue::U64(self.parse_u64()?)),
            b'-' => Err(format!(
                "negative numbers are not supported in bounded schema at byte offset {}",
                self.pos
            )),
            _ => Err(format!("unexpected byte 0x{b:02x} at offset {}", self.pos)),
        }
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        let start = self.pos;
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("leading zero in number at byte offset {start}"));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("expected integer at byte offset {start}")),
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(format!(
                "floating-point numbers are not supported in bounded schema at byte offset {start}"
            ));
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in number".to_string())?;
        slice
            .parse::<u64>()
            .map_err(|_| format!("integer overflow at byte offset {start}"))
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape".into());
        }
        let slice = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid UTF-8 in \\uXXXX escape".to_string())?;
        let code =
            u16::from_str_radix(slice, 16).map_err(|_| format!("invalid hex escape \\u{slice}"))?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected string at byte offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(format!(
                    "unescaped control character 0x{b:02x} in string at byte offset {}",
                    self.pos
                ));
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err("unterminated string escape".into());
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
                        let first = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&first) {
                            self.expect_bytes(b"\\u")?;
                            let second = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&second) {
                                return Err("invalid UTF-16 low surrogate in string escape".into());
                            }
                            let combined = 0x10000
                                + (((u32::from(first) - 0xD800) << 10)
                                    | (u32::from(second) - 0xDC00));
                            char::from_u32(combined)
                                .ok_or_else(|| "invalid Unicode scalar value".to_string())?
                        } else if (0xDC00..=0xDFFF).contains(&first) {
                            return Err("unpaired UTF-16 low surrogate in string escape".into());
                        } else {
                            char::from_u32(u32::from(first))
                                .ok_or_else(|| "invalid Unicode scalar value".to_string())?
                        };
                        out.push(ch);
                    }
                    _ => return Err(format!("invalid escape character \\0x{esc:02x}")),
                }
            } else if b < 0x80 {
                out.push(b as char);
                self.pos += 1;
            } else {
                let ch = self.input[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| "unexpected end of string".to_string())?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
            if out.len() > MAX_JSON_STRING_BYTES {
                return Err(format!(
                    "JSON string exceeds maximum length ({MAX_JSON_STRING_BYTES} bytes)"
                ));
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or ']' in array at byte offset {}",
                        self.pos
                    ))
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!(
                    "expected ':' after object key at byte offset {}",
                    self.pos
                ));
            }
            self.pos += 1;
            let value = self.parse_value(depth)?;
            if map.insert(key.clone(), value).is_some() {
                return Err(format!("duplicate JSON object key {key:?}"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in object at byte offset {}",
                        self.pos
                    ))
                }
            }
        }
    }
}

pub fn as_object<'a>(value: &'a JsonValue, what: &str) -> Result<&'a JsonObject, String> {
    match value {
        JsonValue::Object(obj) => Ok(obj),
        _ => Err(format!("{what} must be a JSON object")),
    }
}

pub fn reject_unknown_keys(obj: &JsonObject, allowed: &[&str], what: &str) -> Result<(), String> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("{what} contains unknown field {key:?}"));
        }
    }
    Ok(())
}

pub fn req_str(obj: &JsonObject, key: &str, what: &str) -> Result<String, String> {
    match obj.get(key) {
        Some(JsonValue::String(s)) => Ok(s.clone()),
        Some(_) => Err(format!("{what}.{key} must be a string")),
        None => Err(format!("{what} is missing required string field {key:?}")),
    }
}

pub fn opt_str(obj: &JsonObject, key: &str, what: &str) -> Result<Option<String>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("{what}.{key} must be a string or null")),
    }
}

pub fn req_u64(obj: &JsonObject, key: &str, what: &str) -> Result<u64, String> {
    match obj.get(key) {
        Some(JsonValue::U64(n)) => Ok(*n),
        Some(_) => Err(format!("{what}.{key} must be a non-negative integer")),
        None => Err(format!("{what} is missing required integer field {key:?}")),
    }
}

pub fn opt_u64(obj: &JsonObject, key: &str, what: &str) -> Result<Option<u64>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::U64(n)) => Ok(Some(*n)),
        Some(_) => Err(format!(
            "{what}.{key} must be a non-negative integer or null"
        )),
    }
}

pub fn req_bool(obj: &JsonObject, key: &str, what: &str) -> Result<bool, String> {
    match obj.get(key) {
        Some(JsonValue::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("{what}.{key} must be a boolean")),
        None => Err(format!("{what} is missing required boolean field {key:?}")),
    }
}

pub fn req_array<'a>(
    obj: &'a JsonObject,
    key: &str,
    what: &str,
) -> Result<&'a [JsonValue], String> {
    match obj.get(key) {
        Some(JsonValue::Array(items)) => Ok(items.as_slice()),
        Some(_) => Err(format!("{what}.{key} must be an array")),
        None => Err(format!("{what} is missing required array field {key:?}")),
    }
}

pub fn req_object<'a>(
    obj: &'a JsonObject,
    key: &str,
    what: &str,
) -> Result<&'a JsonObject, String> {
    match obj.get(key) {
        Some(JsonValue::Object(map)) => Ok(map),
        Some(_) => Err(format!("{what}.{key} must be an object")),
        None => Err(format!("{what} is missing required object field {key:?}")),
    }
}

pub fn quoted(value: &str) -> String {
    let mut text = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => text.push_str("\\\""),
            '\\' => text.push_str("\\\\"),
            '\n' => text.push_str("\\n"),
            '\r' => text.push_str("\\r"),
            '\t' => text.push_str("\\t"),
            ch if ch <= '\u{1f}' => {
                write!(text, "\\u{:04x}", ch as u32).expect("String write");
            }
            ch => text.push(ch),
        }
    }
    text.push('"');
    text
}

pub fn opt_quoted(value: Option<&str>) -> String {
    value.map_or_else(|| "null".into(), quoted)
}

pub fn fmt_opt_u64(value: Option<u64>) -> String {
    value.map_or_else(|| "null".into(), |n| n.to_string())
}

pub fn parse_string_list(arr: &[JsonValue], what: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        match item {
            JsonValue::String(s) => out.push(s.clone()),
            _ => return Err(format!("{what}[{idx}] must be a string")),
        }
    }
    Ok(out)
}

pub fn req_str_array(obj: &JsonObject, key: &str, what: &str) -> Result<Vec<String>, String> {
    let arr = req_array(obj, key, what)?;
    parse_string_list(arr, &format!("{what}.{key}"))
}

pub fn fmt_str_array(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| quoted(s)).collect();
    format!("[{}]", parts.join(","))
}

pub fn fmt_opt_i64(value: Option<i64>) -> String {
    value.map_or_else(|| "null".into(), |n| n.to_string())
}
