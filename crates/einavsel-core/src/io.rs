//! Zero-dependency RFC-4180 CSV reader/writer (UTF-8 safe & streaming) and JSON formatting
//! utilities.
//!
//! Designed to ingest real CMS/ACA/Medicare public-use CSV files cleanly (including quoted
//! commas, embedded quotes, UTF-8 text, and missing cells) and emit structured JSON benchmark
//! and estimation reports without external crates.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use crate::error::{EinavselError, Result};

/// Parsed tabular CSV dataset with named columns.
#[derive(Debug, Clone)]
pub struct CsvTable {
    headers: Vec<String>,
    header_index: HashMap<String, usize>,
    rows: Vec<Vec<String>>,
}

/// Streaming RFC-4180 CSV reader over any [`BufRead`] source.
///
/// Handles multi-line quoted fields, escaped quotes (`""`), UTF-8 characters, and CRLF/LF line
/// endings without loading the entire file into memory.
pub struct CsvStreamReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    header_index: HashMap<String, usize>,
    line_number: usize,
    buf: String,
}

impl<R: BufRead> CsvStreamReader<R> {
    /// Open a streaming CSV reader, parsing the header row immediately.
    pub fn new(mut reader: R) -> Result<Self> {
        let mut buf = String::new();
        let mut line_number = 0usize;
        let headers = match read_next_csv_record(&mut reader, &mut buf, &mut line_number)? {
            Some(row) => row,
            None => {
                return Err(EinavselError::insufficient_data(
                    "CsvStreamReader::new",
                    1,
                    0,
                ))
            }
        };
        let mut header_index = HashMap::with_capacity(headers.len());
        for (idx, name) in headers.iter().enumerate() {
            let cleaned = name.trim().trim_start_matches('\u{feff}').to_string();
            header_index.insert(cleaned, idx);
        }
        Ok(Self {
            reader,
            headers,
            header_index,
            line_number,
            buf,
        })
    }

    /// Column header names.
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Look up the zero-based column index of a named column.
    pub fn column_index(&self, name: &str) -> Result<usize> {
        self.header_index
            .get(name)
            .copied()
            .ok_or_else(|| EinavselError::ParseError {
                line: 1,
                field: name.to_string(),
                message: format!("column `{name}` not found in CSV header"),
            })
    }

    /// Read the next CSV record, returning `Ok(None)` at EOF.
    pub fn next_record(&mut self) -> Result<Option<Vec<String>>> {
        read_next_csv_record(&mut self.reader, &mut self.buf, &mut self.line_number)
    }

    /// Current 1-indexed source line number.
    pub fn line_number(&self) -> usize {
        self.line_number
    }

    /// Parse a single cell from the current record as a finite `f64`.
    pub fn parse_f64_cell(&self, record: &[String], col: usize, field_name: &str) -> Result<f64> {
        let raw = record.get(col).map(String::as_str).unwrap_or("").trim();
        let val: f64 = raw.parse().map_err(|_| EinavselError::ParseError {
            line: self.line_number,
            field: field_name.to_string(),
            message: format!("failed to parse `{raw}` as f64"),
        })?;
        if !val.is_finite() {
            return Err(EinavselError::non_finite(format!(
                "CSV field `{field_name}` line {}",
                self.line_number
            )));
        }
        Ok(val)
    }

    /// Parse an optional `f64` cell from the current record (`""` maps to `Ok(None)`).
    pub fn parse_optional_f64_cell(
        &self,
        record: &[String],
        col: usize,
        field_name: &str,
    ) -> Result<Option<f64>> {
        let raw = record.get(col).map(String::as_str).unwrap_or("").trim();
        if raw.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.parse_f64_cell(record, col, field_name)?))
    }
}

impl CsvStreamReader<BufReader<File>> {
    /// Open a CSV file on disk for streaming record-by-record reading.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        Self::new(BufReader::with_capacity(64 * 1024, file))
    }
}

fn read_next_csv_record<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    line_number: &mut usize,
) -> Result<Option<Vec<String>>> {
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut started = false;

    loop {
        buf.clear();
        let bytes_read = reader.read_line(buf)?;
        if bytes_read == 0 {
            if in_quotes {
                return Err(EinavselError::ParseError {
                    line: *line_number,
                    field: String::from("quoted_field"),
                    message: String::from("unterminated quoted CSV field at EOF"),
                });
            }
            if !started {
                return Ok(None);
            }
            row.push(field);
            if row.len() == 1 && row[0].is_empty() {
                return Ok(None);
            }
            return Ok(Some(row));
        }
        *line_number += 1;

        let line = buf.trim_end_matches(['\r', '\n']);
        if !started && line.is_empty() {
            continue;
        }

        // Fast path for unquoted single-line CSV rows (avoids per-char state machine).
        if !started && !line.as_bytes().contains(&b'"') {
            return Ok(Some(line.split(',').map(String::from).collect()));
        }

        if started && in_quotes {
            field.push('\n');
        }
        started = true;

        let mut chars = line.chars().peekable();
        while let Some(ch) = chars.next() {
            if in_quotes {
                if ch == '"' {
                    if chars.peek() == Some(&'"') {
                        chars.next();
                        field.push('"');
                    } else {
                        in_quotes = false;
                    }
                } else {
                    field.push(ch);
                }
            } else {
                match ch {
                    '"' => in_quotes = true,
                    ',' => row.push(std::mem::take(&mut field)),
                    other => field.push(other),
                }
            }
        }

        if !in_quotes {
            row.push(field);
            return Ok(Some(row));
        }
    }
}

impl CsvTable {
    /// Parse an RFC-4180 CSV document from an in-memory string slice (UTF-8 safe).
    pub fn from_str_csv(input: &str) -> Result<Self> {
        let mut reader = CsvStreamReader::new(std::io::Cursor::new(input.as_bytes()))?;
        let headers = reader.headers().to_vec();
        let mut header_index = HashMap::with_capacity(headers.len());
        for (idx, name) in headers.iter().enumerate() {
            let cleaned = name.trim().trim_start_matches('\u{feff}').to_string();
            header_index.insert(cleaned, idx);
        }
        let mut rows = Vec::new();
        while let Some(rec) = reader.next_record()? {
            rows.push(rec);
        }
        Ok(Self {
            headers,
            header_index,
            rows,
        })
    }

    /// Read and parse an RFC-4180 CSV file from disk using buffered streaming I/O.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let mut reader = CsvStreamReader::from_path(path)?;
        let headers = reader.headers().to_vec();
        let mut header_index = HashMap::with_capacity(headers.len());
        for (idx, name) in headers.iter().enumerate() {
            let cleaned = name.trim().trim_start_matches('\u{feff}').to_string();
            header_index.insert(cleaned, idx);
        }
        let mut rows = Vec::new();
        while let Some(rec) = reader.next_record()? {
            rows.push(rec);
        }
        Ok(Self {
            headers,
            header_index,
            rows,
        })
    }

    /// Column header names.
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Number of data rows (excluding the header).
    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    /// Number of columns declared in the header.
    pub fn num_cols(&self) -> usize {
        self.headers.len()
    }

    /// Slice of parsed string rows.
    pub fn rows(&self) -> &[Vec<String>] {
        &self.rows
    }

    /// Look up the zero-based index of a column name.
    pub fn column_index(&self, name: &str) -> Result<usize> {
        self.header_index
            .get(name)
            .copied()
            .ok_or_else(|| EinavselError::ParseError {
                line: 1,
                field: name.to_string(),
                message: format!("column `{name}` not found in CSV header"),
            })
    }

    /// Extract a strictly numeric `f64` column, rejecting empty or non-finite cells.
    pub fn column_f64(&self, name: &str) -> Result<Vec<f64>> {
        let col = self.column_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            let raw = row.get(col).map(String::as_str).unwrap_or("").trim();
            let val: f64 = raw.parse().map_err(|_| EinavselError::ParseError {
                line: idx + 2,
                field: name.to_string(),
                message: format!("failed to parse `{raw}` as f64"),
            })?;
            if !val.is_finite() {
                return Err(EinavselError::non_finite(format!(
                    "CSV column `{name}` line {}",
                    idx + 2
                )));
            }
            out.push(val);
        }
        Ok(out)
    }

    /// Extract a strictly integral `i64` column.
    pub fn column_i64(&self, name: &str) -> Result<Vec<i64>> {
        let col = self.column_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            let raw = row.get(col).map(String::as_str).unwrap_or("").trim();
            let val: i64 = raw.parse().map_err(|_| EinavselError::ParseError {
                line: idx + 2,
                field: name.to_string(),
                message: format!("failed to parse `{raw}` as i64"),
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Extract an optional `f64` column where blank cells map to `None`.
    pub fn column_optional_f64(&self, name: &str) -> Result<Vec<Option<f64>>> {
        let col = self.column_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            let raw = row.get(col).map(String::as_str).unwrap_or("").trim();
            if raw.is_empty() {
                out.push(None);
                continue;
            }
            let val: f64 = raw.parse().map_err(|_| EinavselError::ParseError {
                line: idx + 2,
                field: name.to_string(),
                message: format!("failed to parse `{raw}` as f64"),
            })?;
            if !val.is_finite() {
                return Err(EinavselError::non_finite(format!(
                    "CSV column `{name}` line {}",
                    idx + 2
                )));
            }
            out.push(Some(val));
        }
        Ok(out)
    }

    /// Extract a string column (trimmed).
    pub fn column_str(&self, name: &str) -> Result<Vec<String>> {
        let col = self.column_index(name)?;
        Ok(self
            .rows
            .iter()
            .map(|r| r.get(col).map(|s| s.trim().to_string()).unwrap_or_default())
            .collect())
    }

    /// Write a table to any [`Write`] sink in RFC-4180 CSV format.
    pub fn write_csv<W: Write>(&self, mut writer: W) -> Result<()> {
        write_csv_row(&mut writer, &self.headers)?;
        for row in &self.rows {
            write_csv_row(&mut writer, row)?;
        }
        Ok(())
    }
}

/// Write a single RFC-4180 escaped CSV row followed by `\n`.
pub fn write_csv_row<W: Write, S: AsRef<str>>(writer: &mut W, fields: &[S]) -> Result<()> {
    for (idx, f) in fields.iter().enumerate() {
        if idx > 0 {
            writer.write_all(b",")?;
        }
        let s = f.as_ref();
        if s.contains([',', '"', '\n', '\r']) {
            writer.write_all(b"\"")?;
            for ch in s.chars() {
                if ch == '"' {
                    writer.write_all(b"\"\"")?;
                } else {
                    let mut buf = [0u8; 4];
                    writer.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
                }
            }
            writer.write_all(b"\"")?;
        } else {
            writer.write_all(s.as_bytes())?;
        }
    }
    writer.write_all(b"\n")?;
    Ok(())
}

/// Minimal zero-dependency JSON value tree for deterministic CLI and benchmark reporting.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON finite IEEE-754 floating-point number (formatted with full precision).
    Number(f64),
    /// JSON signed 64-bit integer.
    Integer(i64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Ordered JSON object entries (preserving deterministic key order).
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serialize this JSON value into a compact valid JSON string.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serialize this JSON value into a human-readable indented JSON string.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    /// Parse a UTF-8 RFC-8259 JSON document into a [`JsonValue`].
    pub fn from_json_str(input: &str) -> Result<Self> {
        let mut parser = JsonParser {
            bytes: input.as_bytes(),
            full: input,
            pos: 0,
        };
        parser.skip_ws();
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(EinavselError::ParseError {
                line: 1,
                field: String::from("json"),
                message: format!("trailing characters at byte offset {}", parser.pos),
            });
        }
        Ok(val)
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if x.is_finite() {
                    out.push_str(&format!("{x}"));
                } else {
                    out.push_str("null");
                }
            }
            Self::Integer(n) => out.push_str(&format!("{n}")),
            Self::String(s) => write_escaped_json_string(s, out),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_json_string(k, out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Array(items) if !items.is_empty() => {
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    push_indent(out, indent + 2);
                    item.write_pretty(out, indent + 2);
                }
                out.push('\n');
                push_indent(out, indent);
                out.push(']');
            }
            Self::Object(entries) if !entries.is_empty() => {
                out.push_str("{\n");
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    push_indent(out, indent + 2);
                    write_escaped_json_string(k, out);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                }
                out.push('\n');
                push_indent(out, indent);
                out.push('}');
            }
            _ => self.write_compact(out),
        }
    }
}

fn push_indent(out: &mut String, spaces: usize) {
    for _ in 0..spaces {
        out.push(' ');
    }
}

fn write_escaped_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    full: &'a str,
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn err(&self, msg: impl Into<String>) -> EinavselError {
        EinavselError::ParseError {
            line: 1,
            field: String::from("json"),
            message: msg.into(),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(self.err("unexpected EOF in JSON value"));
        };
        match b {
            b'n' => self.expect_literal(b"null", JsonValue::Null),
            b't' => self.expect_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.expect_literal(b"false", JsonValue::Bool(false)),
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err(format!(
                "unexpected byte `{}` at offset {}",
                b as char, self.pos
            ))),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue> {
        let end = self.pos + lit.len();
        if end <= self.bytes.len() && &self.bytes[self.pos..end] == lit {
            self.pos = end;
            Ok(val)
        } else {
            Err(self.err("invalid JSON literal"))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(self.err("expected `\"` starting JSON string"));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let rem = &self.full[self.pos..];
            let Some(ch) = rem.chars().next() else {
                break;
            };
            self.pos += ch.len_utf8();
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let Some(&esc) = self.bytes.get(self.pos) else {
                        return Err(self.err("unterminated escape in JSON string"));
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
                            let end = self.pos + 4;
                            if end > self.bytes.len() {
                                return Err(self.err("incomplete \\uXXXX escape"));
                            }
                            let hex = &self.full[self.pos..end];
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| self.err("invalid hex in \\uXXXX escape"))?;
                            let decoded = char::from_u32(code)
                                .ok_or_else(|| self.err("invalid Unicode scalar in \\uXXXX"))?;
                            self.pos = end;
                            out.push(decoded);
                        }
                        _ => return Err(self.err("unknown JSON escape sequence")),
                    }
                }
                other => out.push(other),
            }
        }
        Err(self.err("unterminated JSON string"))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                }
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected `,` or `]` in JSON array")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(self.err("expected `:` after JSON object key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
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
                _ => return Err(self.err("expected `,` or `}` in JSON object")),
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        let mut is_float = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if matches!(b, b'.' | b'e' | b'E') {
                is_float = true;
                self.pos += 1;
            } else if matches!(b, b'-' | b'+' | b'0'..=b'9') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let raw = &self.full[start..self.pos];
        if !is_float {
            if let Ok(int_val) = raw.parse::<i64>() {
                return Ok(JsonValue::Integer(int_val));
            }
        }
        let num: f64 = raw
            .parse()
            .map_err(|_| self.err(format!("invalid JSON number `{raw}`")))?;
        if !num.is_finite() {
            return Err(EinavselError::non_finite("JsonValue::from_json_str"));
        }
        Ok(JsonValue::Number(num))
    }
}
