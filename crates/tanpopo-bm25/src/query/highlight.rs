use std::collections::HashSet;

use serde_json::{Map, Value};
use tantivy::tokenizer::TextAnalyzer;

use crate::index::ManagedIndex;

pub fn matches_field_pattern(field: &str, pattern: &str) -> bool {
    if pattern == "*" || field == pattern {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix('*') {
        return field.starts_with(prefix);
    }
    if let Some(suffix) = pattern.strip_prefix('*') {
        return field.ends_with(suffix);
    }
    field.starts_with(&format!("{pattern}."))
}

pub fn filter_and_truncate_source(
    source: &Value,
    source_spec: Option<&Value>,
    extra_excludes: Option<&[String]>,
    max_field_chars: Option<usize>,
) -> Option<Value> {
    if let Some(Value::Bool(false)) = source_spec {
        return None;
    }

    let mut includes: Vec<String> = Vec::new();
    let mut excludes: Vec<String> = Vec::new();

    if let Some(spec) = source_spec {
        match spec {
            Value::String(s) => includes.push(s.clone()),
            Value::Array(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        includes.push(s.to_string());
                    }
                }
            }
            Value::Object(obj) => {
                if let Some(inc) = obj.get("includes").or_else(|| obj.get("include")) {
                    match inc {
                        Value::String(s) => includes.push(s.clone()),
                        Value::Array(arr) => {
                            for item in arr {
                                if let Some(s) = item.as_str() {
                                    includes.push(s.to_string());
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(exc) = obj.get("excludes").or_else(|| obj.get("exclude")) {
                    match exc {
                        Value::String(s) => excludes.push(s.clone()),
                        Value::Array(arr) => {
                            for item in arr {
                                if let Some(s) = item.as_str() {
                                    excludes.push(s.to_string());
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(extra) = extra_excludes {
        excludes.extend(extra.iter().cloned());
    }

    let mut out = if includes.is_empty() && excludes.is_empty() {
        source.clone()
    } else if let Some(obj) = source.as_object() {
        let mut filtered = Map::new();
        for (k, v) in obj {
            let inc_ok =
                includes.is_empty() || includes.iter().any(|p| matches_field_pattern(k, p));
            let exc_hit = excludes.iter().any(|p| matches_field_pattern(k, p));
            if inc_ok && !exc_hit {
                filtered.insert(k.clone(), v.clone());
            }
        }
        Value::Object(filtered)
    } else {
        source.clone()
    };

    if let Some(max_chars) = max_field_chars.filter(|&n| n > 0) {
        truncate_json_strings(&mut out, max_chars);
    }

    Some(out)
}

fn truncate_json_strings(val: &mut Value, max_chars: usize) {
    match val {
        Value::String(s) => {
            let total_chars = s.chars().count();
            if total_chars > max_chars {
                let total_lines = s.lines().count().max(1);
                let byte_end = s
                    .char_indices()
                    .nth(max_chars)
                    .map(|(idx, _)| idx)
                    .unwrap_or(s.len());
                let mut prefix = s[..byte_end].to_string();
                prefix.push_str(&format!(
                    "... [truncated: total {total_chars} chars, {total_lines} lines]"
                ));
                *s = prefix;
            }
        }
        Value::Array(arr) => {
            for item in arr {
                truncate_json_strings(item, max_chars);
            }
        }
        Value::Object(map) => {
            for (_, v) in map.iter_mut() {
                truncate_json_strings(v, max_chars);
            }
        }
        _ => {}
    }
}

pub(crate) struct HighlightConfig {
    fields: Vec<String>,
    fragment_size: usize,
    number_of_fragments: usize,
    pre_tag: String,
    post_tag: String,
    include_line_numbers: bool,
}

impl HighlightConfig {
    pub(crate) fn from_value(val: Option<&Value>) -> Option<Self> {
        let v = val?;
        let mut cfg = Self {
            fields: Vec::new(),
            fragment_size: 160,
            number_of_fragments: 3,
            pre_tag: "<em>".to_string(),
            post_tag: "</em>".to_string(),
            include_line_numbers: true,
        };
        match v {
            Value::Bool(false) => None,
            Value::Bool(true) => Some(cfg),
            Value::Object(map) => {
                if let Some(fs) = map.get("fragment_size").and_then(|x| x.as_u64()) {
                    cfg.fragment_size = (fs as usize).max(20);
                }
                if let Some(nf) = map.get("number_of_fragments").and_then(|x| x.as_u64()) {
                    cfg.number_of_fragments = (nf as usize).max(1);
                }
                if let Some(pre) = map
                    .get("pre_tags")
                    .and_then(|x| x.as_array())
                    .and_then(|a| a.first())
                    .and_then(|x| x.as_str())
                {
                    cfg.pre_tag = pre.to_string();
                }
                if let Some(post) = map
                    .get("post_tags")
                    .and_then(|x| x.as_array())
                    .and_then(|a| a.first())
                    .and_then(|x| x.as_str())
                {
                    cfg.post_tag = post.to_string();
                }
                if let Some(ln) = map.get("include_line_numbers").and_then(|x| x.as_bool()) {
                    cfg.include_line_numbers = ln;
                }
                if let Some(fields_val) = map.get("fields") {
                    match fields_val {
                        Value::Object(fmap) => {
                            for (k, fspec) in fmap {
                                cfg.fields.push(k.clone());
                                if let Some(fobj) = fspec.as_object() {
                                    if let Some(fs) =
                                        fobj.get("fragment_size").and_then(|x| x.as_u64())
                                    {
                                        cfg.fragment_size = (fs as usize).max(20);
                                    }
                                    if let Some(nf) =
                                        fobj.get("number_of_fragments").and_then(|x| x.as_u64())
                                    {
                                        cfg.number_of_fragments = (nf as usize).max(1);
                                    }
                                }
                            }
                        }
                        Value::Array(arr) => {
                            for item in arr {
                                if let Some(s) = item.as_str() {
                                    cfg.fields.push(s.to_string());
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Some(cfg)
            }
            _ => None,
        }
    }
}

pub(crate) fn build_doc_highlights(
    managed: &ManagedIndex,
    source: &Value,
    query_terms: &HashSet<String>,
    cfg: &HighlightConfig,
) -> Map<String, Value> {
    let mut out = Map::new();
    let Some(obj) = source.as_object() else {
        return out;
    };

    for (field_name, field_val) in obj {
        if !cfg.fields.is_empty()
            && !cfg
                .fields
                .iter()
                .any(|pat| matches_field_pattern(field_name, pat))
        {
            continue;
        }
        let Some(text) = field_val.as_str() else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        let snippets = extract_field_snippets(managed, field_name, text, query_terms, cfg);
        if !snippets.is_empty() {
            out.insert(
                field_name.clone(),
                Value::Array(snippets.into_iter().map(Value::String).collect()),
            );
        }
    }
    out
}

/// Resolves the Tantivy `TextAnalyzer` registered for `field_name` (falling back to `"sudachi"`).
pub fn resolve_field_analyzer(managed: &ManagedIndex, field_name: &str) -> Option<TextAnalyzer> {
    let analyzer_name = managed
        .meta
        .mappings
        .properties
        .get(field_name)
        .map(|m| m.index_analyzer())
        .unwrap_or("sudachi");
    managed
        .index
        .tokenizers()
        .get(analyzer_name)
        .or_else(|| managed.index.tokenizers().get("sudachi"))
}

/// Collects non-overlapping `(start_byte, end_byte)` match spans in `text` using Sudachi
/// morphological normalization plus ASCII case-insensitive substring fallback.
pub fn collect_merged_match_spans(
    analyzer_opt: Option<&mut TextAnalyzer>,
    text: &str,
    query_terms: &HashSet<String>,
) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    if let Some(analyzer) = analyzer_opt {
        let mut stream = analyzer.token_stream(text);
        stream.process(&mut |tok| {
            if query_terms.contains(&tok.text.to_lowercase())
                && tok.offset_from < tok.offset_to
                && tok.offset_to <= text.len()
                && text.is_char_boundary(tok.offset_from)
                && text.is_char_boundary(tok.offset_to)
            {
                spans.push((tok.offset_from, tok.offset_to));
            }
        });
    }

    let lower_text = text.to_lowercase();
    if lower_text.len() == text.len() {
        for q in query_terms {
            if q.is_empty() {
                continue;
            }
            let mut search_from = 0;
            while let Some(pos) = lower_text[search_from..].find(q.as_str()) {
                let start = search_from + pos;
                let end = start + q.len();
                if text.is_char_boundary(start) && text.is_char_boundary(end) {
                    spans.push((start, end));
                }
                search_from = end.max(search_from + 1);
                if search_from >= lower_text.len() {
                    break;
                }
            }
        }
    } else {
        for q in query_terms {
            if q.is_empty() {
                continue;
            }
            let mut search_from = 0;
            while let Some(pos) = text[search_from..].find(q.as_str()) {
                let start = search_from + pos;
                let end = start + q.len();
                spans.push((start, end));
                search_from = end.max(search_from + 1);
                if search_from >= text.len() {
                    break;
                }
            }
        }
    }

    if spans.is_empty() {
        return Vec::new();
    }

    spans.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for sp in spans {
        if let Some(last) = merged.last_mut()
            && sp.0 <= last.1
        {
            last.1 = last.1.max(sp.1);
            continue;
        }
        merged.push(sp);
    }
    merged
}

fn extract_field_snippets(
    managed: &ManagedIndex,
    field_name: &str,
    text: &str,
    query_terms: &HashSet<String>,
    cfg: &HighlightConfig,
) -> Vec<String> {
    let mut analyzer_opt = resolve_field_analyzer(managed, field_name);
    let merged = collect_merged_match_spans(analyzer_opt.as_mut(), text, query_terms);
    if merged.is_empty() {
        return Vec::new();
    }

    let line_starts: Vec<usize> = std::iter::once(0)
        .chain(text.match_indices('\n').map(|(i, _)| i + 1))
        .collect();
    let byte_to_line =
        |b: usize| -> usize { line_starts.partition_point(|&start| start <= b).max(1) };

    let char_indices: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let byte_to_char_idx = |b: usize| -> usize { char_indices.partition_point(|&idx| idx < b) };
    let char_idx_to_byte = |c_idx: usize| -> usize {
        if c_idx >= char_indices.len() {
            text.len()
        } else {
            char_indices[c_idx]
        }
    };

    let half_window = (cfg.fragment_size / 2).max(10);
    let mut fragments = Vec::new();
    let mut i = 0;

    while i < merged.len() && fragments.len() < cfg.number_of_fragments {
        let first_span = merged[i];
        let first_char = byte_to_char_idx(first_span.0);
        let win_start_char = first_char.saturating_sub(half_window);
        let max_end_char = win_start_char + cfg.fragment_size;

        let mut j = i;
        while j + 1 < merged.len() {
            let next_end_char = byte_to_char_idx(merged[j + 1].1);
            if next_end_char <= max_end_char {
                j += 1;
            } else {
                break;
            }
        }

        let last_span = merged[j];
        let last_char = byte_to_char_idx(last_span.1);
        let win_end_char = (last_char + half_window).min(char_indices.len());

        let win_start = char_idx_to_byte(win_start_char);
        let win_end = char_idx_to_byte(win_end_char);

        let start_line = byte_to_line(first_span.0);
        let end_line = byte_to_line(last_span.1);

        let mut snippet = String::new();
        if cfg.include_line_numbers {
            if start_line == end_line {
                snippet.push_str(&format!("[L{start_line}] "));
            } else {
                snippet.push_str(&format!("[L{start_line}-L{end_line}] "));
            }
        }
        if win_start > 0 {
            snippet.push_str("...");
        }

        let mut cursor = win_start;
        for &(s_start, s_end) in &merged[i..=j] {
            let clamped_start = s_start.clamp(win_start, win_end);
            let clamped_end = s_end.clamp(win_start, win_end);
            if clamped_start > cursor {
                snippet.push_str(&text[cursor..clamped_start]);
            }
            if clamped_end > clamped_start {
                snippet.push_str(&cfg.pre_tag);
                snippet.push_str(&text[clamped_start..clamped_end]);
                snippet.push_str(&cfg.post_tag);
            }
            cursor = clamped_end;
        }
        if cursor < win_end {
            snippet.push_str(&text[cursor..win_end]);
        }
        if win_end < text.len() {
            snippet.push_str("...");
        }

        fragments.push(snippet);
        i = j + 1;
    }

    fragments
}
