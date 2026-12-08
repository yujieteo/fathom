use crate::config::Modality;
use crate::extractors::EmbedInput;
use crate::storage::NewSegment;
use anyhow::Result;
use std::fs;
use std::path::Path;

const TARGET_DOC_CHARS: usize = 1600;
const OVERLAP_CHARS: usize = 180;
const MAX_DOC_CHUNKS: usize = 200;

pub fn make_excerpt(text: &str, limit: usize) -> String {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= limit {
        collapsed
    } else {
        let prefix: String = collapsed.chars().take(limit).collect();
        format!("{}…", prefix)
    }
}

/// Strip HTML tags cleanly while turning block boundaries into newlines.
pub fn strip_html(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let mut in_tag = false;
    let mut in_skip = false;
    let mut tag_buf = String::new();
    for ch in html.chars() {
        if ch == '<' {
            in_tag = true;
            tag_buf.clear();
            continue;
        }
        if ch == '>' && in_tag {
            in_tag = false;
            let t = tag_buf.trim().to_lowercase();
            if t.starts_with("script") || t.starts_with("style") {
                in_skip = true;
            } else if t.starts_with("/script") || t.starts_with("/style") {
                in_skip = false;
            } else if matches!(
                t.split_whitespace().next().unwrap_or(""),
                "/p" | "/div" | "/li" | "/h1" | "/h2" | "/h3" | "/h4" | "/tr" | "br" | "br/"
            ) {
                out.push('\n');
            }
            continue;
        }
        if in_tag {
            tag_buf.push(ch);
        } else if !in_skip {
            out.push(ch);
        }
    }
    out.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
}

/// Heading-aware structural document chunker: preserves Markdown heading breadcrumbs
/// (`# Doc Title > ## Section`) across every passage so section context is never lost.
pub fn chunk_structured_text(text: &str, doc_title: &str) -> Vec<(String, String)> {
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut cur_body = String::new();

    let current_breadcrumb = |stack: &[(usize, String)]| -> String {
        if stack.is_empty() {
            doc_title.to_string()
        } else {
            let trail = stack
                .iter()
                .map(|(_, h)| h.as_str())
                .collect::<Vec<_>>()
                .join(" > ");
            format!("{} > {}", doc_title, trail)
        }
    };

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            let level = trimmed.chars().take_while(|&c| c == '#').count();
            let heading = trimmed[level..].trim();
            if (1..=6).contains(&level) && !heading.is_empty() {
                if !cur_body.trim().is_empty() {
                    sections.push((current_breadcrumb(&heading_stack), cur_body.trim().to_string()));
                    cur_body.clear();
                }
                while heading_stack.last().is_some_and(|(l, _)| *l >= level) {
                    heading_stack.pop();
                }
                heading_stack.push((level, heading.to_string()));
                continue;
            }
        }
        cur_body.push_str(line);
        cur_body.push('\n');
    }
    if !cur_body.trim().is_empty() {
        sections.push((current_breadcrumb(&heading_stack), cur_body.trim().to_string()));
    }

    let mut chunks = Vec::new();
    for (breadcrumb, body) in sections {
        if chunks.len() >= MAX_DOC_CHUNKS {
            break;
        }
        if body.chars().count() <= TARGET_DOC_CHARS {
            chunks.push((breadcrumb, body));
            continue;
        }
        // Split long section at paragraph/whitespace boundaries with overlap.
        let chars: Vec<char> = body.chars().collect();
        let mut start = 0usize;
        while start < chars.len() && chunks.len() < MAX_DOC_CHUNKS {
            let mut end = (start + TARGET_DOC_CHARS).min(chars.len());
            if end < chars.len() {
                if let Some(ws) = (start + TARGET_DOC_CHARS / 2..end)
                    .rev()
                    .find(|&i| chars[i].is_whitespace())
                {
                    end = ws;
                }
            }
            let piece: String = chars[start..end].iter().collect();
            let piece = piece.trim().to_string();
            if !piece.is_empty() {
                chunks.push((breadcrumb.clone(), piece));
            }
            if end >= chars.len() {
                break;
            }
            let next = end.saturating_sub(OVERLAP_CHARS);
            start = if next <= start { end } else { next };
        }
    }
    chunks
}

pub fn extract_document(path: &Path) -> Result<Option<(Vec<NewSegment>, Vec<Option<EmbedInput>>)>> {
    let raw = fs::read(path)?;
    if raw.iter().take(4096).any(|&b| b == 0) {
        return Ok(None);
    }
    let text = String::from_utf8_lossy(&raw).into_owned();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    let clean = if ext == "html" || ext == "htm" {
        strip_html(&text)
    } else {
        text
    };
    if clean.trim().is_empty() {
        return Ok(None);
    }
    let doc_title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("document")
        .to_string();
    let pieces = chunk_structured_text(&clean, &doc_title);
    let mut segments = Vec::with_capacity(pieces.len());
    let mut inputs = Vec::with_capacity(pieces.len());

    // Detect numeric-only data exports: index lexically via BM25F without wasting vector slots.
    let alpha_chars = clean.chars().filter(|c| c.is_alphabetic()).count();
    let mostly_numeric = clean.len() > 200 && alpha_chars * 10 < clean.len();

    for (idx, (breadcrumb, body)) in pieces.into_iter().enumerate() {
        let excerpt = make_excerpt(&body, 220);
        if mostly_numeric {
            inputs.push(None);
            segments.push(NewSegment {
                kind: "chunk".to_string(),
                modality: Modality::None,
                loc: Some((idx + 1) as f64),
                loc_end: None,
                title: breadcrumb,
                symbols: String::new(),
                excerpt,
                body,
                ocr_text: String::new(),
            });
        } else {
            inputs.push(Some(EmbedInput::Text {
                title: breadcrumb.clone(),
                text: body.clone(),
                is_code: false,
            }));
            segments.push(NewSegment {
                kind: "chunk".to_string(),
                modality: Modality::Text,
                loc: Some((idx + 1) as f64),
                loc_end: None,
                title: breadcrumb,
                symbols: String::new(),
                excerpt,
                body,
                ocr_text: String::new(),
            });
        }
    }
    Ok(Some((segments, inputs)))
}
