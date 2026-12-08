use crate::config::Modality;
use crate::extractors::EmbedInput;
use crate::extractors::text::make_excerpt;
use crate::storage::{NewSegment, SymbolDef};
use anyhow::Result;
use std::fs;
use std::path::Path;
use tree_sitter::{Language, Node, Parser};

const MAX_CODE_BYTES: usize = 2 * 1024 * 1024;
const TARGET_CHUNK_CHARS: usize = 1600;
const MAX_CHUNK_CHARS: usize = 3600;

/// Detect supported Tree-sitter grammar by file extension.
fn ts_language_for(ext: &str) -> Option<Language> {
    match ext {
        "rs" => Some(tree_sitter_rust::LANGUAGE.into()),
        "py" => Some(tree_sitter_python::LANGUAGE.into()),
        "js" | "jsx" | "mjs" => Some(tree_sitter_javascript::LANGUAGE.into()),
        "ts" => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
        "tsx" => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
        "go" => Some(tree_sitter_go::LANGUAGE.into()),
        "c" | "h" => Some(tree_sitter_c::LANGUAGE.into()),
        _ => None,
    }
}

fn is_declaration_kind(kind: &str) -> bool {
    matches!(
        kind,
        "function_item"
            | "struct_item"
            | "enum_item"
            | "trait_item"
            | "impl_item"
            | "mod_item"
            | "type_item"
            | "function_definition"
            | "class_definition"
            | "decorated_definition"
            | "function_declaration"
            | "class_declaration"
            | "method_definition"
            | "interface_declaration"
            | "type_alias_declaration"
            | "lexical_declaration"
            | "method_declaration"
            | "type_declaration"
            | "struct_specifier"
    )
}

fn extract_node_name(node: Node<'_>, src: &[u8]) -> Option<String> {
    if let Some(name_node) = node.child_by_field_name("name") {
        if let Ok(s) = name_node.utf8_text(src) {
            return Some(s.trim().to_string());
        }
    }
    if node.kind() == "impl_item" {
        if let Some(ty) = node.child_by_field_name("type") {
            if let Ok(s) = ty.utf8_text(src) {
                return Some(format!("impl {}", s.trim()));
            }
        }
    }
    if node.kind() == "decorated_definition" {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if matches!(child.kind(), "function_definition" | "class_definition") {
                return extract_node_name(child, src);
            }
        }
    }
    if node.kind() == "function_definition" {
        if let Some(decl) = node.child_by_field_name("declarator") {
            if let Some(inner) = decl.child_by_field_name("declarator") {
                if let Ok(s) = inner.utf8_text(src) {
                    return Some(s.trim().to_string());
                }
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct AstChunk {
    pub start_line: usize,
    pub end_line: usize,
    pub scope: String,
    pub body: String,
    pub symbols: Vec<SymbolDef>,
}

/// Tree-sitter AST chunker that preserves enclosing scope headers (`module :: class/impl :: fn`)
/// and extracts exact symbol definitions with 1-based line numbers.
pub fn chunk_code_ast(source: &str, ext: &str, repo_title: &str) -> Vec<AstChunk> {
    let Some(lang) = ts_language_for(ext) else {
        return chunk_code_fallback_lines(source, repo_title);
    };
    let mut parser = Parser::new();
    if parser.set_language(&lang).is_err() {
        return chunk_code_fallback_lines(source, repo_title);
    }
    let Some(tree) = parser.parse(source, None) else {
        return chunk_code_fallback_lines(source, repo_title);
    };

    let bytes = source.as_bytes();
    let mut chunks = Vec::new();
    collect_ast_chunks(tree.root_node(), bytes, repo_title, &mut Vec::new(), &mut chunks);

    if chunks.is_empty() {
        return chunk_code_fallback_lines(source, repo_title);
    }
    chunks
}

fn collect_ast_chunks(
    node: Node<'_>,
    src: &[u8],
    repo_title: &str,
    scope_stack: &mut Vec<String>,
    out: &mut Vec<AstChunk>,
) {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if !is_declaration_kind(child.kind()) {
            // Recurse into export wrappers / namespaces / modules.
            if matches!(
                child.kind(),
                "export_statement" | "program" | "source_file" | "translation_unit" | "declaration_list"
            ) {
                collect_ast_chunks(child, src, repo_title, scope_stack, out);
            }
            continue;
        }
        let Ok(raw_text) = child.utf8_text(src) else {
            continue;
        };
        let start_line = child.start_position().row + 1;
        let end_line = child.end_position().row + 1;
        let name = extract_node_name(child, src);

        // If a container (class / impl / mod) is larger than MAX_CHUNK_CHARS, descend into its methods
        // while pushing its name onto `scope_stack` so every method carries its enclosing type header!
        let is_container = matches!(
            child.kind(),
            "impl_item" | "class_definition" | "class_declaration" | "mod_item" | "trait_item"
        );
        if is_container && raw_text.len() > MAX_CHUNK_CHARS {
            let pushed = name.clone().unwrap_or_else(|| child.kind().to_string());
            scope_stack.push(pushed.clone());
            // Record container symbol itself in its header chunk.
            let header_line = raw_text.lines().next().unwrap_or("").to_string();
            if let Some(n) = name {
                out.push(AstChunk {
                    start_line,
                    end_line: start_line,
                    scope: format_scope(repo_title, scope_stack),
                    body: format!("// scope: {}\n{}", format_scope(repo_title, scope_stack), header_line),
                    symbols: vec![SymbolDef {
                        name: n,
                        kind: child.kind().to_string(),
                        scope: scope_stack.join("::"),
                        line: start_line,
                    }],
                });
            }
            // Descend into body children.
            let mut inner_cursor = child.walk();
            for gc in child.children(&mut inner_cursor) {
                collect_ast_chunks(gc, src, repo_title, scope_stack, out);
            }
            scope_stack.pop();
            continue;
        }

        let mut syms = Vec::new();
        if let Some(n) = name.clone() {
            syms.push(SymbolDef {
                name: n,
                kind: child.kind().to_string(),
                scope: scope_stack.join("::"),
                line: start_line,
            });
        }
        // Also collect nested method definitions inside medium-sized classes/impls.
        collect_nested_symbols(child, src, scope_stack, &mut syms);

        let scope_label = format_scope(repo_title, scope_stack);
        let body_text = if raw_text.len() > MAX_CHUNK_CHARS {
            let cut = raw_text
                .char_indices()
                .take_while(|&(idx, _)| idx < MAX_CHUNK_CHARS)
                .last()
                .map(|(i, c)| i + c.len_utf8())
                .unwrap_or(raw_text.len());
            &raw_text[..cut]
        } else {
            raw_text
        };
        let prefixed = format!("// scope: {}\n{}", scope_label, body_text.trim());
        out.push(AstChunk {
            start_line,
            end_line,
            scope: scope_label,
            body: prefixed,
            symbols: syms,
        });
    }
}

fn collect_nested_symbols(
    node: Node<'_>,
    src: &[u8],
    scope_stack: &[String],
    out: &mut Vec<SymbolDef>,
) {
    let parent_name = extract_node_name(node, src);
    let mut sub_scope = scope_stack.to_vec();
    if let Some(p) = parent_name {
        sub_scope.push(p);
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if is_declaration_kind(child.kind()) {
            if let Some(n) = extract_node_name(child, src) {
                let line = child.start_position().row + 1;
                if !out.iter().any(|s| s.name == n && s.line == line) {
                    out.push(SymbolDef {
                        name: n,
                        kind: child.kind().to_string(),
                        scope: sub_scope.join("::"),
                        line,
                    });
                }
            }
        }
        collect_nested_symbols(child, src, &sub_scope, out);
    }
}

fn format_scope(repo_title: &str, stack: &[String]) -> String {
    if stack.is_empty() {
        repo_title.to_string()
    } else {
        format!("{} :: {}", repo_title, stack.join(" :: "))
    }
}

/// Fallback line-based chunker for languages without a bundled grammar (also mirrors DigUp's baseline).
pub fn chunk_code_fallback_lines(source: &str, repo_title: &str) -> Vec<AstChunk> {
    let lines: Vec<&str> = source.lines().collect();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < lines.len() {
        let mut chars = 0usize;
        let mut end = start;
        while end < lines.len() && (end == start || chars + lines[end].len() + 1 <= TARGET_CHUNK_CHARS) {
            chars += lines[end].len() + 1;
            end += 1;
        }
        let body = lines[start..end].join("\n");
        if !body.trim().is_empty() {
            chunks.push(AstChunk {
                start_line: start + 1,
                end_line: end,
                scope: repo_title.to_string(),
                body: format!("// file: {}\n{}", repo_title, body.trim()),
                symbols: Vec::new(),
            });
        }
        if end >= lines.len() {
            break;
        }
        start = end.saturating_sub(2).max(start + 1);
    }
    chunks
}

pub fn repo_relative_title(path: &Path) -> String {
    let mut cur = path.parent();
    while let Some(dir) = cur {
        if dir.join(".git").exists()
            || dir.join("Cargo.toml").exists()
            || dir.join("Package.swift").exists()
            || dir.join("pyproject.toml").exists()
            || dir.join("package.json").exists()
        {
            if let Some(parent) = dir.parent() {
                if let Ok(rel) = path.strip_prefix(parent) {
                    return rel.to_string_lossy().to_string();
                }
            }
            break;
        }
        cur = dir.parent();
    }
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("code")
        .to_string()
}

pub fn extract_code(
    path: &Path,
) -> Result<Option<(Vec<NewSegment>, Vec<Option<EmbedInput>>, Vec<(usize, SymbolDef)>)>> {
    let bytes = fs::read(path)?;
    if bytes.len() > MAX_CODE_BYTES || bytes.iter().take(4096).any(|&b| b == 0) {
        return Ok(None);
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();

    let source = if ext == "ipynb" {
        extract_notebook_source(&bytes).unwrap_or_default()
    } else {
        String::from_utf8_lossy(&bytes).into_owned()
    };

    // Skip private keys, generated files, and minified JS/CSS bundles.
    if source.contains("PRIVATE KEY-----") {
        return Ok(None);
    }
    let head = &source[..source.len().min(1000)];
    if ["DO NOT EDIT", "@generated", "Code generated by", "Autogenerated by"]
        .iter()
        .any(|m| head.contains(m))
    {
        return Ok(None);
    }
    let line_count = source.lines().count().max(1);
    if source.len() / line_count > 300 && source.lines().any(|l| l.len() > 3000) {
        return Ok(None);
    }

    let title = repo_relative_title(path);
    let ast_chunks = chunk_code_ast(&source, if ext == "ipynb" { "py" } else { &ext }, &title);
    let mut segments = Vec::with_capacity(ast_chunks.len());
    let mut inputs = Vec::with_capacity(ast_chunks.len());
    let mut all_symbols = Vec::new();

    for (idx, ch) in ast_chunks.into_iter().enumerate() {
        let sym_names: String = ch
            .symbols
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        for sym in ch.symbols {
            all_symbols.push((idx, sym));
        }
        let excerpt = make_excerpt(&ch.body, 220);
        inputs.push(Some(EmbedInput::Text {
            title: ch.scope.clone(),
            text: ch.body.clone(),
            is_code: true,
        }));
        segments.push(NewSegment {
            kind: "code_ast".to_string(),
            modality: Modality::Code,
            loc: Some(ch.start_line as f64),
            loc_end: Some(ch.end_line as f64),
            title: ch.scope,
            symbols: sym_names,
            excerpt,
            body: ch.body,
            ocr_text: String::new(),
        });
    }
    Ok(Some((segments, inputs, all_symbols)))
}

fn extract_notebook_source(bytes: &[u8]) -> Option<String> {
    let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let cells = v.get("cells")?.as_array()?;
    let mut out = String::new();
    for cell in cells {
        if let Some(src) = cell.get("source") {
            if let Some(arr) = src.as_array() {
                for line in arr {
                    if let Some(s) = line.as_str() {
                        out.push_str(s);
                    }
                }
            } else if let Some(s) = src.as_str() {
                out.push_str(s);
            }
            out.push_str("\n\n");
        }
    }
    Some(out)
}
