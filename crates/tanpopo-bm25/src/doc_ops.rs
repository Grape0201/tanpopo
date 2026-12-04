use std::collections::HashSet;

use serde_json::{Value, json};

use crate::index::{AppError, IndexManager, ManagedIndex};
use crate::query::{
    collect_merged_match_spans, filter_and_truncate_source, resolve_field_analyzer,
};

pub const DEFAULT_MCP_MAX_FIELD_CHARS: usize = 500;

fn str_arg<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(|v| v.as_str())
}

fn usize_arg(args: &Value, key: &str) -> Option<usize> {
    args.get(key).and_then(|v| v.as_u64()).map(|n| n as usize)
}

fn bool_arg(args: &Value, key: &str) -> Option<bool> {
    args.get(key).and_then(|v| v.as_bool())
}

fn select_target_field(source: &Value, explicit_field: Option<&str>) -> Option<String> {
    if let Some(f) = explicit_field {
        return Some(f.to_string());
    }
    let obj = source.as_object()?;
    if obj.get("content").and_then(|v| v.as_str()).is_some() {
        return Some("content".to_string());
    }
    if obj.get("body").and_then(|v| v.as_str()).is_some() {
        return Some("body".to_string());
    }
    obj.iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k, s.len())))
        .max_by_key(|(_, len)| *len)
        .map(|(k, _)| k.clone())
}

pub fn handle_get_document(mgr: &IndexManager, args: &Value) -> Result<Value, AppError> {
    let index =
        str_arg(args, "index").ok_or_else(|| AppError::BadRequest("'index' is required".into()))?;
    let id = str_arg(args, "id").ok_or_else(|| AppError::BadRequest("'id' is required".into()))?;
    let managed = mgr.get_index(index)?;
    let source = managed
        .get_document(id)?
        .ok_or_else(|| AppError::DocumentNotFound(id.to_string()))?;

    let fields_spec = args.get("fields");
    let explicit_field = str_arg(args, "field");
    let start_line = usize_arg(args, "start_line");
    let end_line = usize_arg(args, "end_line");
    let offset = usize_arg(args, "offset");
    let length = usize_arg(args, "length");
    let outline = bool_arg(args, "outline").unwrap_or(false);

    let has_progressive_opts = fields_spec.is_some()
        || explicit_field.is_some()
        || start_line.is_some()
        || end_line.is_some()
        || offset.is_some()
        || length.is_some()
        || outline;

    if !has_progressive_opts {
        return Ok(json!({ "_index": index, "_id": id, "_source": source }));
    }

    let target_field = select_target_field(&source, explicit_field);
    let mut res = json!({
        "_index": index,
        "_id": id,
    });

    if outline {
        if let Some(ref tf) = target_field
            && let Some(text) = source.get(tf).and_then(|v| v.as_str())
        {
            let lines: Vec<&str> = text.lines().collect();
            let total_lines = lines.len();
            let total_chars = text.chars().count();
            let mut headings = Vec::new();
            for (idx, line) in lines.iter().enumerate() {
                let trimmed = line.trim();
                if is_heading_line(trimmed) {
                    headings.push(json!({
                        "line": idx + 1,
                        "heading": trimmed,
                    }));
                }
            }
            res["outline"] = json!({
                "field": tf,
                "total_lines": total_lines,
                "total_chars": total_chars,
                "headings": headings,
            });
        }
        let excludes = target_field.map(|f| vec![f]);
        if let Some(filtered) = filter_and_truncate_source(
            &source,
            fields_spec,
            excludes.as_deref(),
            Some(DEFAULT_MCP_MAX_FIELD_CHARS),
        ) {
            res["_source"] = filtered;
        }
        return Ok(res);
    }

    if start_line.is_some() || end_line.is_some() {
        let tf = target_field
            .ok_or_else(|| AppError::BadRequest("no string field found to slice".into()))?;
        let text = source
            .get(&tf)
            .and_then(|v| v.as_str())
            .ok_or_else(|| AppError::BadRequest(format!("field [{tf}] is not a string")))?;
        let lines: Vec<&str> = text.lines().collect();
        let total_lines = lines.len();
        let total_chars = text.chars().count();
        let s_line = start_line.unwrap_or(1).max(1);
        let e_line = end_line
            .unwrap_or_else(|| (s_line + 99).min(total_lines.max(1)))
            .max(s_line)
            .min(total_lines.max(1));

        let mut numbered = String::new();
        if total_lines > 0 && s_line <= total_lines {
            for line_no in s_line..=e_line {
                if !numbered.is_empty() {
                    numbered.push('\n');
                }
                numbered.push_str(&format!("{line_no}: {}", lines[line_no - 1]));
            }
        }
        res["slice"] = json!({
            "field": tf,
            "start_line": s_line,
            "end_line": e_line,
            "total_lines": total_lines,
            "total_chars": total_chars,
            "content": numbered,
        });
        let excludes = vec![tf];
        if let Some(filtered) = filter_and_truncate_source(
            &source,
            fields_spec,
            Some(&excludes),
            Some(DEFAULT_MCP_MAX_FIELD_CHARS),
        ) {
            res["_source"] = filtered;
        }
        return Ok(res);
    }

    if offset.is_some() || length.is_some() {
        let tf = target_field
            .ok_or_else(|| AppError::BadRequest("no string field found to slice".into()))?;
        let text = source
            .get(&tf)
            .and_then(|v| v.as_str())
            .ok_or_else(|| AppError::BadRequest(format!("field [{tf}] is not a string")))?;
        let total_chars = text.chars().count();
        let total_lines = text.lines().count();
        let off = offset.unwrap_or(0).min(total_chars);
        let len = length.unwrap_or(2000);
        let sliced: String = text.chars().skip(off).take(len).collect();
        res["slice"] = json!({
            "field": tf,
            "offset": off,
            "length": sliced.chars().count(),
            "total_chars": total_chars,
            "total_lines": total_lines,
            "content": sliced,
        });
        let excludes = vec![tf];
        if let Some(filtered) = filter_and_truncate_source(
            &source,
            fields_spec,
            Some(&excludes),
            Some(DEFAULT_MCP_MAX_FIELD_CHARS),
        ) {
            res["_source"] = filtered;
        }
        return Ok(res);
    }

    if let Some(filtered) = filter_and_truncate_source(&source, fields_spec, None, None) {
        res["_source"] = filtered;
    }
    Ok(res)
}

fn is_heading_line(trimmed: &str) -> bool {
    if trimmed.is_empty() || trimmed.chars().count() > 120 {
        return false;
    }
    if trimmed.starts_with('#') {
        return true;
    }
    let mut chars = trimmed.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if first == '第' && (trimmed.contains('章') || trimmed.contains('節')) {
        return true;
    }
    if first.is_ascii_digit() || ('０'..='９').contains(&first) {
        let rest: String = chars.take(6).collect();
        if rest.contains('.') || rest.contains('．') || rest.contains('、') {
            return true;
        }
    }
    false
}

pub fn handle_search_in_document(mgr: &IndexManager, args: &Value) -> Result<Value, AppError> {
    let index =
        str_arg(args, "index").ok_or_else(|| AppError::BadRequest("'index' is required".into()))?;
    let id = str_arg(args, "id").ok_or_else(|| AppError::BadRequest("'id' is required".into()))?;
    let query_str = str_arg(args, "query")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| AppError::BadRequest("'query' is required".into()))?;
    let target_field = str_arg(args, "field");
    let context_lines = usize_arg(args, "context_lines").unwrap_or(2);
    let max_matches = usize_arg(args, "max_matches").unwrap_or(20).max(1);

    let managed = mgr.get_index(index)?;
    let source = managed
        .get_document(id)?
        .ok_or_else(|| AppError::DocumentNotFound(id.to_string()))?;
    let obj = source
        .as_object()
        .ok_or_else(|| AppError::Internal("document _source is not an object".into()))?;

    let mut matches = Vec::new();
    let mut total_matches = 0usize;

    for (field_name, field_val) in obj {
        if let Some(tf) = target_field
            && field_name != tf
        {
            continue;
        }
        let Some(text) = field_val.as_str() else {
            continue;
        };
        if text.is_empty() {
            continue;
        }

        let field_matches = search_field_lines(
            &managed,
            field_name,
            text,
            query_str,
            context_lines,
            max_matches.saturating_sub(matches.len()),
            &mut total_matches,
        );
        matches.extend(field_matches);
    }

    Ok(json!({
        "_index": index,
        "_id": id,
        "query": query_str,
        "total_matches": total_matches,
        "matches": matches,
    }))
}

fn search_field_lines(
    managed: &ManagedIndex,
    field_name: &str,
    text: &str,
    query_str: &str,
    context_lines: usize,
    remaining_cap: usize,
    total_matches: &mut usize,
) -> Vec<Value> {
    let mut analyzer_opt = resolve_field_analyzer(managed, field_name);

    let mut query_tokens: HashSet<String> = HashSet::new();
    for part in query_str.split_whitespace() {
        let lower = part.trim().to_lowercase();
        if !lower.is_empty() {
            query_tokens.insert(lower);
        }
    }

    if let Some(ref mut analyzer) = analyzer_opt {
        let mut stream = analyzer.token_stream(query_str);
        stream.process(&mut |tok| {
            let lower = tok.text.to_lowercase();
            if !lower.is_empty() {
                query_tokens.insert(lower);
            }
        });
    }

    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut matched_line_spans: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    for (line_idx, &line) in lines.iter().enumerate() {
        if line.is_empty() {
            continue;
        }
        let merged = collect_merged_match_spans(analyzer_opt.as_mut(), line, &query_tokens);
        if !merged.is_empty() {
            matched_line_spans.push((line_idx, merged));
        }
    }

    *total_matches += matched_line_spans.len();
    if matched_line_spans.is_empty() || remaining_cap == 0 {
        return Vec::new();
    }

    let total_lines = lines.len();
    let mut windows: Vec<Value> = Vec::new();
    let mut i = 0;

    while i < matched_line_spans.len() && windows.len() < remaining_cap {
        let first_line_idx = matched_line_spans[i].0;
        let win_start = first_line_idx.saturating_sub(context_lines);
        let mut win_end = (first_line_idx + context_lines).min(total_lines - 1);
        let mut j = i;

        while j + 1 < matched_line_spans.len() {
            let next_idx = matched_line_spans[j + 1].0;
            if next_idx.saturating_sub(context_lines) <= win_end + 1 {
                j += 1;
                win_end = (next_idx + context_lines).min(total_lines - 1);
            } else {
                break;
            }
        }

        let match_line_numbers: Vec<usize> = matched_line_spans[i..=j]
            .iter()
            .map(|&(l_idx, _)| l_idx + 1)
            .collect();

        let mut snippet = String::new();
        for (l_idx, &raw_line) in lines.iter().enumerate().take(win_end + 1).skip(win_start) {
            if !snippet.is_empty() {
                snippet.push('\n');
            }
            let line_no = l_idx + 1;
            if let Some((_, spans)) = matched_line_spans[i..=j]
                .iter()
                .find(|(idx, _)| *idx == l_idx)
            {
                let mut highlighted = String::new();
                let mut cur = 0;
                for &(s, e) in spans {
                    if s > cur {
                        highlighted.push_str(&raw_line[cur..s]);
                    }
                    highlighted.push_str("<em>");
                    highlighted.push_str(&raw_line[s..e]);
                    highlighted.push_str("</em>");
                    cur = e;
                }
                if cur < raw_line.len() {
                    highlighted.push_str(&raw_line[cur..]);
                }
                snippet.push_str(&format!("{line_no}: {highlighted}"));
            } else {
                snippet.push_str(&format!("{line_no}: {raw_line}"));
            }
        }

        windows.push(json!({
            "field": field_name,
            "start_line": win_start + 1,
            "end_line": win_end + 1,
            "match_lines": match_line_numbers,
            "total_lines": total_lines,
            "snippet": snippet,
        }));

        i = j + 1;
    }

    windows
}
