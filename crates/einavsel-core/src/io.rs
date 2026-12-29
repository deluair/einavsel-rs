//! Zero-dependency RFC-4180 CSV reader/writer (UTF-8 safe & streaming) and JSON formatting
//! utilities.
//!
//! Designed to ingest real CMS/ACA/Medicare public-use CSV files cleanly (including quoted
//! commas, embedded quotes, UTF-8 text, and missing cells) and emit structured JSON benchmark
//! and estimation reports without external crates.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::OnceLock;

use crate::error::{EinavselError, Result};

/// Parsed tabular CSV dataset with named columns stored in a flat contiguous byte arena.
///
/// Unquoted rows reference byte spans inside the backing buffer directly (zero per-cell heap
/// allocations); quoted/escaped cells are appended to the arena verbatim per RFC-4180.
pub struct CsvTable {
    headers: Vec<String>,
    header_index: HashMap<String, usize>,
    arena: String,
    spans: Vec<(usize, usize)>,
    row_starts: Vec<usize>,
    materialized_rows: OnceLock<Vec<Vec<String>>>,
}

impl fmt::Debug for CsvTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CsvTable")
            .field("headers", &self.headers)
            .field("num_rows", &self.num_rows())
            .field("num_cols", &self.num_cols())
            .finish()
    }
}

impl Clone for CsvTable {
    fn clone(&self) -> Self {
        Self {
            headers: self.headers.clone(),
            header_index: self.header_index.clone(),
            arena: self.arena.clone(),
            spans: self.spans.clone(),
            row_starts: self.row_starts.clone(),
            materialized_rows: OnceLock::new(),
        }
    }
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

struct ParsedCsvArena {
    headers: Vec<String>,
    header_index: HashMap<String, usize>,
    arena: String,
    spans: Vec<(usize, usize)>,
    row_starts: Vec<usize>,
}

/// Append unescaped RFC-4180 spans from owned `arena` into `spans` and `row_starts`.
///
/// Fast-paths lines containing no `"` byte with zero per-cell heap allocations.
fn parse_csv_into_arena(mut arena: String) -> Result<ParsedCsvArena> {
    let raw_len = arena.len();

    // Estimate row count from the first 4 KiB to minimize Vec reallocations.
    let est_rows = {
        let bytes = arena.as_bytes();
        let sample_len = raw_len.min(4096);
        let nl = bytes[..sample_len].iter().filter(|&&b| b == b'\n').count();
        if sample_len > 0 && nl > 0 {
            ((raw_len / sample_len) + 1) * nl
        } else {
            16
        }
    };

    let mut pos = 0usize;
    let mut line_number = 0usize;
    let mut header_spans: Vec<(usize, usize)> = Vec::new();
    let mut have_header = false;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut row_starts: Vec<usize> = Vec::with_capacity(est_rows + 1);
    let mut escaped_buf = String::new();

    while pos < raw_len {
        let line_start = pos;
        let mut nl_pos = raw_len;
        let mut line_has_quote = false;
        let field_start_mark = spans.len();
        if have_header {
            row_starts.push(field_start_mark);
        }
        {
            let bytes = arena.as_bytes();
            let mut field_start = line_start;
            for (off, &b) in bytes[pos..raw_len].iter().enumerate() {
                if b == b',' {
                    if have_header {
                        spans.push((field_start, line_start + off));
                    } else {
                        header_spans.push((field_start, line_start + off));
                    }
                    field_start = line_start + off + 1;
                } else if b == b'\n' {
                    nl_pos = pos + off;
                    if !line_has_quote {
                        let mut end = nl_pos;
                        if end > line_start && bytes[end - 1] == b'\r' {
                            end -= 1;
                        }
                        if end != line_start {
                            if have_header {
                                spans.push((field_start, end));
                            } else {
                                header_spans.push((field_start, end));
                            }
                        } else if have_header {
                            row_starts.pop();
                        }
                    }
                    break;
                } else if b == b'"' {
                    line_has_quote = true;
                    break;
                }
            }
            if nl_pos == raw_len && !line_has_quote {
                let mut end = raw_len;
                if end > line_start && bytes[end - 1] == b'\r' {
                    end -= 1;
                }
                if end != line_start {
                    if have_header {
                        spans.push((field_start, end));
                    } else {
                        header_spans.push((field_start, end));
                    }
                } else if have_header {
                    row_starts.pop();
                }
            }
        }
        if !line_has_quote {
            pos = if nl_pos < raw_len {
                nl_pos + 1
            } else {
                raw_len
            };
            line_number += 1;
            if !have_header && !header_spans.is_empty() {
                have_header = true;
                let num_cols_est = header_spans.len().max(1);
                spans.reserve(est_rows.saturating_mul(num_cols_est));
            }
            continue;
        }
        // Roll back partial unquoted fields from this line before running RFC-4180 quote parser.
        if have_header {
            spans.truncate(field_start_mark);
        } else {
            header_spans.clear();
        }
        {
            let bytes = arena.as_bytes();
            for (off, &b) in bytes[pos..raw_len].iter().enumerate() {
                if b == b'\n' {
                    nl_pos = pos + off;
                    break;
                }
            }
        }
        let mut line_end = nl_pos;
        if line_end > line_start && arena.as_bytes()[line_end - 1] == b'\r' {
            line_end -= 1;
        }
        pos = if nl_pos < raw_len {
            nl_pos + 1
        } else {
            raw_len
        };
        line_number += 1;

        // RFC-4180 quoted record parser (supports embedded commas, escaped `""`, and multi-line fields).
        let target = if have_header {
            &mut spans
        } else {
            &mut header_spans
        };
        let mut cur = line_start;
        let mut cur_end = line_end;
        let mut in_quotes = false;
        let mut field_started_plain = true;
        let mut plain_start = cur;
        escaped_buf.clear();

        loop {
            while cur < cur_end {
                let b = arena.as_bytes()[cur];
                if in_quotes {
                    if b == b'"' {
                        if cur + 1 < cur_end && arena.as_bytes()[cur + 1] == b'"' {
                            escaped_buf.push('"');
                            cur += 2;
                        } else {
                            in_quotes = false;
                            cur += 1;
                        }
                    } else {
                        let ch_str = &arena[cur..cur_end];
                        let Some(ch) = ch_str.chars().next() else {
                            break;
                        };
                        escaped_buf.push(ch);
                        cur += ch.len_utf8();
                    }
                } else {
                    match b {
                        b'"' => {
                            if field_started_plain {
                                escaped_buf.push_str(&arena[plain_start..cur]);
                                field_started_plain = false;
                            }
                            in_quotes = true;
                            cur += 1;
                        }
                        b',' => {
                            if field_started_plain {
                                target.push((plain_start, cur));
                            } else {
                                let a_start = arena.len();
                                arena.push_str(&escaped_buf);
                                target.push((a_start, arena.len()));
                                escaped_buf.clear();
                                field_started_plain = true;
                            }
                            cur += 1;
                            plain_start = cur;
                        }
                        _ => {
                            if !field_started_plain {
                                let ch_str = &arena[cur..cur_end];
                                let Some(ch) = ch_str.chars().next() else {
                                    break;
                                };
                                escaped_buf.push(ch);
                                cur += ch.len_utf8();
                            } else {
                                cur += 1;
                            }
                        }
                    }
                }
            }

            if !in_quotes {
                if field_started_plain {
                    target.push((plain_start, cur_end));
                } else {
                    let a_start = arena.len();
                    arena.push_str(&escaped_buf);
                    target.push((a_start, arena.len()));
                    escaped_buf.clear();
                }
                break;
            }

            if pos >= raw_len {
                return Err(EinavselError::ParseError {
                    line: line_number,
                    field: String::from("quoted_field"),
                    message: String::from("unterminated quoted CSV field at EOF"),
                });
            }

            // Continue quoted field onto the next line.
            escaped_buf.push('\n');
            let next_start = pos;
            let mut next_nl = raw_len;
            for (off, &b) in arena.as_bytes()[pos..raw_len].iter().enumerate() {
                if b == b'\n' {
                    next_nl = pos + off;
                    break;
                }
            }
            let mut next_end = next_nl;
            if next_end > next_start && arena.as_bytes()[next_end - 1] == b'\r' {
                next_end -= 1;
            }
            pos = if next_nl < raw_len {
                next_nl + 1
            } else {
                raw_len
            };
            line_number += 1;
            cur = next_start;
            cur_end = next_end;
        }

        if !have_header {
            have_header = true;
            let num_cols_est = header_spans.len().max(1);
            spans.reserve(est_rows.saturating_mul(num_cols_est));
        }
    }

    if !have_header {
        return Err(EinavselError::insufficient_data(
            "CsvTable::from_str_csv",
            1,
            0,
        ));
    }

    row_starts.push(spans.len());

    let mut headers = Vec::with_capacity(header_spans.len());
    let mut header_index = HashMap::with_capacity(header_spans.len());
    for (idx, &(s, e)) in header_spans.iter().enumerate() {
        let name = arena[s..e].to_string();
        let cleaned = name.trim().trim_start_matches('\u{feff}').to_string();
        header_index.insert(cleaned, idx);
        headers.push(name);
    }

    Ok(ParsedCsvArena {
        headers,
        header_index,
        arena,
        spans,
        row_starts,
    })
}

impl CsvTable {
    /// Parse an RFC-4180 CSV document from an in-memory string slice (UTF-8 safe).
    pub fn from_str_csv(input: &str) -> Result<Self> {
        let parsed = parse_csv_into_arena(input.to_string())?;
        Ok(Self {
            headers: parsed.headers,
            header_index: parsed.header_index,
            arena: parsed.arena,
            spans: parsed.spans,
            row_starts: parsed.row_starts,
            materialized_rows: OnceLock::new(),
        })
    }

    /// Read and parse an RFC-4180 CSV file from disk into a flat contiguous arena.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let content = fs::read_to_string(path)?;
        let parsed = parse_csv_into_arena(content)?;
        Ok(Self {
            headers: parsed.headers,
            header_index: parsed.header_index,
            arena: parsed.arena,
            spans: parsed.spans,
            row_starts: parsed.row_starts,
            materialized_rows: OnceLock::new(),
        })
    }

    /// Column header names.
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Number of data rows (excluding the header).
    pub fn num_rows(&self) -> usize {
        self.row_starts.len().saturating_sub(1)
    }

    /// Number of columns declared in the header.
    pub fn num_cols(&self) -> usize {
        self.headers.len()
    }

    /// Borrow a single zero-copy cell slice at `(row, col)`.
    #[inline]
    pub fn cell(&self, row: usize, col: usize) -> Option<&str> {
        let r_start = *self.row_starts.get(row)?;
        let r_end = *self.row_starts.get(row + 1)?;
        let idx = r_start + col;
        if idx >= r_end {
            return None;
        }
        let &(s, e) = self.spans.get(idx)?;
        Some(&self.arena[s..e])
    }

    /// Slice of parsed string rows (lazily materialized on first call).
    pub fn rows(&self) -> &[Vec<String>] {
        self.materialized_rows.get_or_init(|| {
            let n_rows = self.num_rows();
            let mut out = Vec::with_capacity(n_rows);
            for r in 0..n_rows {
                let r_start = self.row_starts[r];
                let r_end = self.row_starts[r + 1];
                let mut row = Vec::with_capacity(r_end - r_start);
                for &(s, e) in &self.spans[r_start..r_end] {
                    row.push(self.arena[s..e].to_string());
                }
                out.push(row);
            }
            out
        })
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

    /// Extract a strictly numeric `f64` column directly from the flat arena (zero temp strings).
    pub fn column_f64(&self, name: &str) -> Result<Vec<f64>> {
        let col = self.column_index(name)?;
        let n_rows = self.num_rows();
        let mut out = Vec::with_capacity(n_rows);
        for idx in 0..n_rows {
            let raw = self.cell(idx, col).unwrap_or("").trim();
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

    /// Extract a strictly integral `i64` column directly from the flat arena.
    pub fn column_i64(&self, name: &str) -> Result<Vec<i64>> {
        let col = self.column_index(name)?;
        let n_rows = self.num_rows();
        let mut out = Vec::with_capacity(n_rows);
        for idx in 0..n_rows {
            let raw = self.cell(idx, col).unwrap_or("").trim();
            let val: i64 = raw.parse().map_err(|_| EinavselError::ParseError {
                line: idx + 2,
                field: name.to_string(),
                message: format!("failed to parse `{raw}` as i64"),
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Extract an optional `f64` column where blank cells map to `None` (zero temp strings).
    pub fn column_optional_f64(&self, name: &str) -> Result<Vec<Option<f64>>> {
        let col = self.column_index(name)?;
        let n_rows = self.num_rows();
        let mut out = Vec::with_capacity(n_rows);
        for idx in 0..n_rows {
            let raw = self.cell(idx, col).unwrap_or("").trim();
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

    /// Extract finite non-negative `f64` values from `name` (optionally filtering rows where
    /// `filter_col` equals `filter_val` ASCII-case-insensitively), avoiding per-row String allocs.
    pub fn column_f64_nonneg_filtered(
        &self,
        name: &str,
        filter_col: Option<(&str, &str)>,
    ) -> Result<Vec<f64>> {
        let col = self.column_index(name)?;
        let filter_idx =
            filter_col.and_then(|(fc, fv)| self.column_index(fc).ok().map(|i| (i, fv)));
        let n_rows = self.num_rows();
        let mut out = Vec::with_capacity(n_rows);
        for idx in 0..n_rows {
            if let Some((fi, fv)) = filter_idx {
                if !self
                    .cell(idx, fi)
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case(fv)
                {
                    continue;
                }
            }
            if let Ok(v) = self.cell(idx, col).unwrap_or("").trim().parse::<f64>() {
                if v.is_finite() && v >= 0.0 {
                    out.push(v);
                }
            }
        }
        Ok(out)
    }

    /// Extract a string column (trimmed).
    pub fn column_str(&self, name: &str) -> Result<Vec<String>> {
        let col = self.column_index(name)?;
        let n_rows = self.num_rows();
        let mut out = Vec::with_capacity(n_rows);
        for idx in 0..n_rows {
            out.push(self.cell(idx, col).unwrap_or("").trim().to_string());
        }
        Ok(out)
    }

    /// Write a table to any [`Write`] sink in RFC-4180 CSV format.
    pub fn write_csv<W: Write>(&self, mut writer: W) -> Result<()> {
        write_csv_row(&mut writer, &self.headers)?;
        let n_rows = self.num_rows();
        let mut fields: Vec<&str> = Vec::with_capacity(self.num_cols());
        for r in 0..n_rows {
            fields.clear();
            let r_start = self.row_starts[r];
            let r_end = self.row_starts[r + 1];
            for &(s, e) in &self.spans[r_start..r_end] {
                fields.push(&self.arena[s..e]);
            }
            write_csv_row(&mut writer, &fields)?;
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
