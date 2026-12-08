use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};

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

pub struct HighlightConfig {
    fields: Vec<String>,
    fragment_size: usize,
    number_of_fragments: usize,
    pre_tag: String,
    post_tag: String,
    include_line_numbers: bool,
}

impl HighlightConfig {
    pub fn from_value(val: Option<&Value>) -> Option<Self> {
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

/// Minimum combined text bytes across a batch before spawning worker threads for highlighting.
const PARALLEL_HIGHLIGHT_MIN_BYTES: usize = 8 * 1024;

/// Builds highlights for a batch of `(managed_index, source)` pairs.
/// Uses lock-free work-stealing via `std::thread::scope` when highlighting multiple documents
/// with non-trivial text size, avoiding thread-spawn overhead for small hits.
pub fn build_batch_highlights(
    items: &[(&ManagedIndex, &Value)],
    query_terms: &HashSet<String>,
    cfg: &HighlightConfig,
) -> Vec<Map<String, Value>> {
    if items.is_empty() || query_terms.is_empty() {
        return (0..items.len()).map(|_| Map::new()).collect();
    }

    let total_bytes: usize = items
        .iter()
        .filter_map(|(_, src)| src.as_object())
        .flat_map(|obj| obj.iter())
        .filter(|(field, _)| {
            cfg.fields.is_empty()
                || cfg
                    .fields
                    .iter()
                    .any(|pat| matches_field_pattern(field, pat))
        })
        .filter_map(|(_, v)| v.as_str())
        .map(|s| s.len())
        .sum();

    if items.len() <= 1 || total_bytes < PARALLEL_HIGHLIGHT_MIN_BYTES {
        return items
            .iter()
            .map(|(managed, source)| build_doc_highlights(managed, source, query_terms, cfg))
            .collect();
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(items.len());
    let next_idx = AtomicUsize::new(0);
    let mut results: Vec<Map<String, Value>> = (0..items.len()).map(|_| Map::new()).collect();

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let next_ref = &next_idx;
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= items.len() {
                        break;
                    }
                    let (managed, source) = items[i];
                    let hl = build_doc_highlights(managed, source, query_terms, cfg);
                    if !hl.is_empty() {
                        local.push((i, hl));
                    }
                }
                local
            }));
        }
        for h in handles {
            if let Ok(local) = h.join() {
                for (i, hl) in local {
                    results[i] = hl;
                }
            }
        }
    });

    results
}

pub fn build_doc_highlights(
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
            let matched = query_terms.contains(&tok.text)
                || (tok.text.chars().any(|c| c.is_uppercase())
                    && query_terms.contains(&tok.text.to_lowercase()));
            if matched
                && tok.offset_from < tok.offset_to
                && tok.offset_to <= text.len()
                && text.is_char_boundary(tok.offset_from)
                && text.is_char_boundary(tok.offset_to)
            {
                spans.push((tok.offset_from, tok.offset_to));
            }
        });
    }

    collect_substring_spans(text, query_terms, &mut spans);
    merge_spans(spans)
}

fn collect_substring_spans(
    text: &str,
    query_terms: &HashSet<String>,
    spans: &mut Vec<(usize, usize)>,
) {
    let lower_cow: Cow<'_, str> = if text.chars().any(|c| c.is_uppercase()) {
        Cow::Owned(text.to_lowercase())
    } else {
        Cow::Borrowed(text)
    };
    let haystack = if lower_cow.len() == text.len() {
        lower_cow.as_ref()
    } else {
        text
    };

    for q in query_terms {
        if q.is_empty() {
            continue;
        }
        let mut search_from = 0;
        while let Some(pos) = haystack[search_from..].find(q.as_str()) {
            let start = search_from + pos;
            let end = start + q.len();
            if text.is_char_boundary(start) && text.is_char_boundary(end) {
                spans.push((start, end));
            }
            search_from = end.max(search_from + 1);
            if search_from >= haystack.len() {
                break;
            }
        }
    }
}

fn merge_spans(mut spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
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

/// Threshold below which text is analyzed in a single direct pass without two-phase overhead.
const SMALL_TEXT_DIRECT_BYTES: usize = 4096;
/// Target byte size per Sudachi chunk during morphological fallback scanning.
const SUDACHI_CHUNK_BYTES: usize = 4096;
/// Maximum prefix bytes scanned with full Sudachi when substring-first found 0 matches.
const MORPH_FALLBACK_NO_HIT_BYTES: usize = 32 * 1024;
/// Maximum prefix bytes scanned with full Sudachi when substring-first found 1..(number_of_fragments) matches.
const MORPH_FALLBACK_PARTIAL_BYTES: usize = 16 * 1024;
/// Block size for fast substring-first scanning.
const SUBSTRING_BLOCK_BYTES: usize = 16 * 1024;
/// Local window padding (in bytes) for Sudachi refinement around substring hits.
const LOCAL_WINDOW_PAD_BYTES: usize = 256;

fn floor_char_boundary_idx(text: &str, mut idx: usize) -> usize {
    idx = idx.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary_idx(text: &str, mut idx: usize) -> usize {
    idx = idx.min(text.len());
    while idx < text.len() && !text.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn next_chunk_end(text: &str, start: usize, target_bytes: usize) -> usize {
    if text.len() - start <= target_bytes {
        return text.len();
    }
    let limit = floor_char_boundary_idx(text, start + target_bytes);
    let min_split = ceil_char_boundary_idx(text, start + target_bytes / 2);

    if min_split < limit {
        let search_slice = &text[min_split..limit];
        if let Some(pos) = search_slice.rfind('\n') {
            return min_split + pos + 1;
        }
        if let Some(pos) = search_slice.rfind('。') {
            return min_split + pos + '。'.len_utf8();
        }
        if let Some(pos) = search_slice.rfind(|c: char| c.is_ascii_whitespace()) {
            return min_split + pos + 1;
        }
    }

    if limit > start {
        limit
    } else {
        // Ensure forward progress even if a single multibyte char exceeds target_bytes
        ceil_char_boundary_idx(text, start + 1)
    }
}

fn step_back_chars(text: &str, byte_pos: usize, count: usize) -> usize {
    if count == 0 || byte_pos == 0 {
        return byte_pos;
    }
    text[..byte_pos]
        .char_indices()
        .rev()
        .nth(count - 1)
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn step_forward_chars(text: &str, byte_pos: usize, count: usize) -> usize {
    if count == 0 || byte_pos >= text.len() {
        return byte_pos;
    }
    text[byte_pos..]
        .char_indices()
        .nth(count)
        .map(|(i, _)| byte_pos + i)
        .unwrap_or(text.len())
}

struct FragmentBuilder<'a> {
    text: &'a str,
    cfg: &'a HighlightConfig,
    half_window: usize,
    fragments: Vec<String>,
    cur_win_start: usize,
    cur_max_end: usize,
    cur_spans: Vec<(usize, usize)>,
    line_cursor_byte: usize,
    line_cursor_num: usize,
}

impl<'a> FragmentBuilder<'a> {
    fn new(text: &'a str, cfg: &'a HighlightConfig) -> Self {
        Self {
            text,
            cfg,
            half_window: (cfg.fragment_size / 2).max(10),
            fragments: Vec::with_capacity(cfg.number_of_fragments),
            cur_win_start: 0,
            cur_max_end: 0,
            cur_spans: Vec::new(),
            line_cursor_byte: 0,
            line_cursor_num: 1,
        }
    }

    fn line_of(&mut self, byte_pos: usize) -> usize {
        if byte_pos >= self.line_cursor_byte {
            self.line_cursor_num += self.text.as_bytes()[self.line_cursor_byte..byte_pos]
                .iter()
                .filter(|&&b| b == b'\n')
                .count();
            self.line_cursor_byte = byte_pos;
            self.line_cursor_num
        } else {
            1 + self.text.as_bytes()[..byte_pos]
                .iter()
                .filter(|&&b| b == b'\n')
                .count()
        }
    }

    fn start_fragment(&mut self, sp: (usize, usize)) {
        self.cur_win_start = step_back_chars(self.text, sp.0, self.half_window);
        self.cur_max_end = step_forward_chars(self.text, self.cur_win_start, self.cfg.fragment_size);
        self.cur_spans.clear();
        self.cur_spans.push(sp);
    }

    fn flush_current(&mut self) {
        if self.cur_spans.is_empty() || self.fragments.len() >= self.cfg.number_of_fragments {
            self.cur_spans.clear();
            return;
        }

        let first_span = self.cur_spans[0];
        let last_span = *self.cur_spans.last().unwrap();
        let win_start = self.cur_win_start;
        let win_end = step_forward_chars(self.text, last_span.1, self.half_window);

        let mut snippet = String::new();
        if self.cfg.include_line_numbers {
            let start_line = self.line_of(first_span.0);
            let end_line = self.line_of(last_span.1);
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
        for &(s_start, s_end) in &self.cur_spans {
            let clamped_start = s_start.clamp(win_start, win_end);
            let clamped_end = s_end.clamp(win_start, win_end);
            if clamped_start > cursor {
                snippet.push_str(&self.text[cursor..clamped_start]);
            }
            if clamped_end > clamped_start {
                snippet.push_str(&self.cfg.pre_tag);
                snippet.push_str(&self.text[clamped_start..clamped_end]);
                snippet.push_str(&self.cfg.post_tag);
            }
            cursor = clamped_end;
        }
        if cursor < win_end {
            snippet.push_str(&self.text[cursor..win_end]);
        }
        if win_end < self.text.len() {
            snippet.push_str("...");
        }

        self.fragments.push(snippet);
        self.cur_spans.clear();
    }

    fn push_span(&mut self, sp: (usize, usize)) {
        if self.fragments.len() >= self.cfg.number_of_fragments {
            return;
        }
        if self.cur_spans.is_empty() {
            self.start_fragment(sp);
            return;
        }
        if let Some(last) = self.cur_spans.last_mut()
            && sp.0 <= last.1
        {
            last.1 = last.1.max(sp.1);
            return;
        }
        if sp.1 <= self.cur_max_end {
            self.cur_spans.push(sp);
        } else {
            self.flush_current();
            if self.fragments.len() < self.cfg.number_of_fragments {
                self.start_fragment(sp);
            }
        }
    }

    fn can_stop_at(&self, scanned_up_to: usize) -> bool {
        if self.fragments.len() >= self.cfg.number_of_fragments {
            return true;
        }
        self.fragments.len() + 1 == self.cfg.number_of_fragments
            && !self.cur_spans.is_empty()
            && scanned_up_to > self.cur_max_end
    }

    fn finish(mut self) -> Vec<String> {
        if !self.cur_spans.is_empty() && self.fragments.len() < self.cfg.number_of_fragments {
            self.flush_current();
        }
        self.fragments
    }
}

fn extract_field_snippets(
    managed: &ManagedIndex,
    field_name: &str,
    text: &str,
    query_terms: &HashSet<String>,
    cfg: &HighlightConfig,
) -> Vec<String> {
    let mut analyzer_opt = resolve_field_analyzer(managed, field_name);

    // Small text fast path: single direct pass with zero two-phase overhead.
    if text.len() <= SMALL_TEXT_DIRECT_BYTES {
        let mut builder = FragmentBuilder::new(text, cfg);
        for sp in collect_merged_match_spans(analyzer_opt.as_mut(), text, query_terms) {
            builder.push_span(sp);
        }
        return builder.finish();
    }

    // Phase 1 (Substring-first + local Sudachi refinement):
    // Fast-scan the entire text in 16KB blocks for direct matches, invoking Sudachi only on
    // small ±256B windows around candidate hits. If enough fragments are found, return immediately
    // without ever running full-text morphological analysis.
    let mut sub_builder = FragmentBuilder::new(text, cfg);
    let mut pos = 0;
    while pos < text.len() {
        let blk_end = next_chunk_end(text, pos, SUBSTRING_BLOCK_BYTES);
        let block = &text[pos..blk_end];
        let mut raw_spans = Vec::new();
        collect_substring_spans(block, query_terms, &mut raw_spans);
        if !raw_spans.is_empty() {
            let merged_sub = merge_spans(raw_spans);
            let mut refined_end = pos;
            for (s, e) in merged_sub {
                let g_start = pos + s;
                let g_end = pos + e;
                if g_end <= refined_end {
                    continue;
                }
                let win_start =
                    floor_char_boundary_idx(text, g_start.saturating_sub(LOCAL_WINDOW_PAD_BYTES))
                        .max(refined_end);
                let win_end = ceil_char_boundary_idx(
                    text,
                    (g_end + LOCAL_WINDOW_PAD_BYTES).min(text.len()),
                );
                let local_spans = collect_merged_match_spans(
                    analyzer_opt.as_mut(),
                    &text[win_start..win_end],
                    query_terms,
                );
                for (ls, le) in local_spans {
                    sub_builder.push_span((win_start + ls, win_start + le));
                }
                refined_end = win_end;
                if sub_builder.can_stop_at(refined_end) {
                    return sub_builder.finish();
                }
            }
        }
        pos = blk_end;
        if sub_builder.can_stop_at(pos) {
            return sub_builder.finish();
        }
    }

    let sub_fragments = sub_builder.finish();
    if sub_fragments.len() >= cfg.number_of_fragments {
        return sub_fragments;
    }

    // Phase 2 (Bounded morphological fallback):
    // Substring-first found fewer than `number_of_fragments` hits (e.g. spelling/conjugation
    // variants like 醤油 <-> しょうゆ). Run chunked Sudachi on a bounded prefix with early exit.
    let fallback_limit = if sub_fragments.is_empty() {
        text.len().min(MORPH_FALLBACK_NO_HIT_BYTES)
    } else {
        text.len().min(MORPH_FALLBACK_PARTIAL_BYTES)
    };
    let mut morph_builder = FragmentBuilder::new(text, cfg);
    let mut m_pos = 0;
    while m_pos < fallback_limit {
        let chunk_end = next_chunk_end(text, m_pos, SUDACHI_CHUNK_BYTES);
        let chunk = &text[m_pos..chunk_end];
        let chunk_spans = collect_merged_match_spans(analyzer_opt.as_mut(), chunk, query_terms);
        for (s, e) in chunk_spans {
            morph_builder.push_span((m_pos + s, m_pos + e));
        }
        m_pos = chunk_end;
        if morph_builder.can_stop_at(m_pos) {
            break;
        }
    }
    let morph_fragments = morph_builder.finish();
    if morph_fragments.len() > sub_fragments.len() {
        morph_fragments
    } else {
        sub_fragments
    }
}
